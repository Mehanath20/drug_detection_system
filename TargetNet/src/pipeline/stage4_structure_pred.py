"""
Stage 4 — 3D Protein Structure Prediction
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Predicts 3D atomic coordinates from sequence (and optionally MSA) using:

  Primary:   ESMFold  — Meta AI protein language model (ESM-2 based)
             No MSA required; inference in ~30s on A100 GPU
             pLDDT per residue; global ptm confidence score

  Secondary: OpenFold — open-source AlphaFold2 reimplementation
             Requires A3M MSA; uses Evoformer + IPA structure module
             Matches AF2 accuracy; supports custom MSA depths

  Fallback:  Existing PDB template (downloaded in Stage 2)
             Used when GPU unavailable or > 1500 aa (exceeds ESMFold limit)

Evoformer Architecture (OpenFold / AlphaFold2):
  - 48 Evoformer blocks operating on:
      MSA representation:   N_seq × L × c_m  (N_seq up to 512, L = length)
      Pair representation:  L × L × c_z
  - Each block applies:
      Row-wise gated self-attention (MSA rows)
      Column-wise gated self-attention (MSA columns)
      MSA transition (row-wise MLP)
      Outer product mean → pair representation update
      Triangular multiplicative update (outgoing + incoming)
      Triangular self-attention (starting + ending node)
      Pair transition (MLP)

Structure Module (SE(3)-equivariant IPA):
  - Invariant Point Attention: attends to 3D frames + pair repr
  - 8 IPA layers with backbone frame update at each step
  - Side chain χ-angle prediction via torsion network
  - Full atomic coordinates from backbone frames + χ angles

Loss Functions:
  FAPE (Frame-Aligned Point Error):  main structural loss
  Distogram crossentropy:            predicted Cβ distances
  Masked MSA (BERT-style):           sequence prediction auxiliary task
  pLDDT (predicted LDDT):            confidence head auxiliary loss

Output per protein:
  - <uniprot_id>_pred.pdb  — full-atom PDB with B-factor = pLDDT
  - <uniprot_id>_plddt.json — per-residue pLDDT scores
  - <uniprot_id>_confidence.json — global ptm/iptm

References:
  - Jumper et al. (2021) — AlphaFold2. Nature.
  - Lin et al. (2023) — ESMFold. Science.
  - Ahdritz et al. (2024) — OpenFold. Nature Methods.
"""

import json
import subprocess
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from loguru import logger


class StructurePredictor:
    """
    Unified interface for ESMFold and OpenFold structure prediction.
    Auto-selects model based on sequence length and GPU availability.
    """

    # ESMFold max reliable sequence length (above this → OpenFold preferred)
    ESMFOLD_MAX_LEN = 1400

    def __init__(self, cfg: dict, output_dir: Path, device: str = "cuda:0"):
        self.cfg     = cfg
        self.out     = output_dir / "structures"
        self.out.mkdir(parents=True, exist_ok=True)
        self.device  = device
        self.model   = cfg.get("structure", {}).get("model", "esmfold")
        self.plddt_threshold = cfg.get("structure", {}).get("plddt_threshold", 70.0)
        self._esmfold_model  = None   # lazy load

    # ─── ESMFold Inference ────────────────────────────────────────────────────
    def _load_esmfold(self):
        """
        Lazy-load ESMFold model. Cached after first call.

        ESMFold architecture:
          1. ESM-2 (650M params) — protein language model encoder
             - 33 transformer layers, 20 attention heads
             - Input: tokenized amino acid sequence (33 tokens)
             - Output: per-residue representations (dim=1280)
          2. Folding trunk — converts LM embeddings → 3D structure
             - 48 Evoformer-like blocks (single-sequence mode, no MSA)
             - Structure module (IPA) identical to AlphaFold2
          3. Confidence heads — pLDDT, ptm, predicted TM-score

        Memory requirements:
          - 650M ESM-2:          ~5 GB VRAM
          - ESMFold full model:  ~15 GB VRAM
          - CPU inference: possible but ~10x slower
        """
        if self._esmfold_model is not None:
            return self._esmfold_model

        try:
            import esm
            logger.info("Loading ESMFold model (first run may download ~15 GB)...")
            model = esm.pretrained.esmfold_v1()
            model = model.eval()
            if "cuda" in self.device and torch.cuda.is_available():
                model = model.to(self.device)
                logger.info(f"ESMFold loaded on {self.device}")
            else:
                logger.warning("CUDA unavailable — ESMFold running on CPU (slow)")
            self._esmfold_model = model
            return model
        except ImportError:
            logger.error("ESM library not installed. Run: pip install fair-esm")
            return None
        except Exception as e:
            logger.error(f"ESMFold load failed: {e}")
            return None

    def predict_esmfold(self, uniprot_id: str, sequence: str) -> Optional[Path]:
        """
        Run ESMFold inference for a single protein sequence.

        Steps:
          1. Tokenize sequence with ESM alphabet (33 tokens)
          2. Forward pass through ESM-2 backbone (sequence → embeddings)
          3. Forward pass through folding trunk (embeddings → structure)
          4. Extract: atom37 coordinates, pLDDT per residue, ptm score
          5. Convert atom37 → PDB format, write with B-factor = pLDDT

        Args:
            uniprot_id: identifier for output file naming
            sequence:   amino acid sequence string (single-letter code)

        Returns:
            Path to predicted PDB file
        """
        out_pdb  = self.out / f"{uniprot_id}_esmfold.pdb"
        out_conf = self.out / f"{uniprot_id}_confidence.json"

        if out_pdb.exists():
            logger.info(f"ESMFold prediction already exists: {out_pdb.name}")
            return out_pdb

        model = self._load_esmfold()
        if model is None:
            return None

        logger.info(f"ESMFold inference: {uniprot_id} ({len(sequence)} aa)")

        try:
            with torch.no_grad():
                output = model.infer_pdb(sequence)

            # output is a PDB-format string
            out_pdb.write_text(output)

            # Extract pLDDT from B-factor column of ATOM records
            plddt_scores = []
            for line in output.splitlines():
                if line.startswith("ATOM"):
                    bfactor = float(line[60:66].strip())
                    plddt_scores.append(bfactor)

            if plddt_scores:
                # B-factor stores pLDDT per-atom; average per residue
                mean_plddt = sum(plddt_scores) / len(plddt_scores)
                conf = {
                    "mean_plddt":    round(mean_plddt, 2),
                    "min_plddt":     round(min(plddt_scores), 2),
                    "max_plddt":     round(max(plddt_scores), 2),
                    "n_atoms":       len(plddt_scores),
                    "method":        "ESMFold"
                }
                with open(out_conf, "w") as f:
                    json.dump(conf, f, indent=2)

                quality = "HIGH" if mean_plddt >= 90 else \
                          "GOOD" if mean_plddt >= 70 else "LOW"
                logger.success(
                    f"ESMFold done: {uniprot_id} | "
                    f"mean pLDDT={mean_plddt:.1f} [{quality}]"
                )

            return out_pdb

        except Exception as e:
            logger.error(f"ESMFold inference failed for {uniprot_id}: {e}")
            return None

    # ─── OpenFold Inference ───────────────────────────────────────────────────
    def predict_openfold(self, uniprot_id: str, fasta_path: Path,
                         a3m_path: Optional[Path] = None) -> Optional[Path]:
        """
        Run OpenFold inference via subprocess call.

        OpenFold requires:
          - Input FASTA file
          - A3M MSA file (optional but strongly recommended)
          - CUDA-capable GPU (minimum 24 GB VRAM for sequences > 700 aa)
          - OpenFold installed in a conda environment

        Command:
            python run_pretrained_openfold.py \\
                --fasta_paths <fasta> \\
                --use_precomputed_msas  \\
                --msa_dir <msa_dir> \\
                --output_dir <out_dir> \\
                --model_device cuda:0 \\
                --config_preset model_1_ptm \\
                --jax_param_path params/params_model_1_ptm.npz

        OpenFold uses AlphaFold2 weights (ported from JAX → PyTorch).
        Config presets control MSA depth and recycling iterations.

        Args:
            uniprot_id:  identifier
            fasta_path:  path to query FASTA
            a3m_path:    path to A3M MSA (None = single-sequence mode)

        Returns:
            Path to output PDB file
        """
        out_pdb = self.out / f"{uniprot_id}_openfold.pdb"
        if out_pdb.exists():
            return out_pdb

        logger.info(f"Running OpenFold for {uniprot_id}")
        openfold_script = Path("openfold/run_pretrained_openfold.py")

        if not openfold_script.exists():
            logger.warning("OpenFold not found. Install from: https://github.com/aqlaboratory/openfold")
            return None

        msa_dir = a3m_path.parent if a3m_path else None

        cmd = [
            "python", str(openfold_script),
            "--fasta_paths",        str(fasta_path),
            "--output_dir",         str(self.out),
            "--model_device",       self.device,
            "--config_preset",      "model_1_ptm",
            "--save_outputs",
        ]
        if msa_dir:
            cmd += ["--use_precomputed_msas", "--msa_dir", str(msa_dir)]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error(f"OpenFold failed: {result.stderr[-500:]}")
            return None

        logger.success(f"OpenFold prediction complete: {uniprot_id}")
        return out_pdb

    # ─── Mutation-Aware Structure Modeling (FoldX) ───────────────────────────
    def apply_mutations(self, pdb_path: Path, uniprot_id: str,
                        mutation: str) -> Optional[Path]:
        """
        Apply point mutations to an existing PDB structure using FoldX or PyRosetta.

        Mutation notation: "T315I" = Thr315→Ile substitution
        FoldX notation:    "TA315I" = chain A, Thr315→Ile

        FoldX protocol:
          1. RepairPDB — optimize existing side chains
          2. BuildModel — introduce mutation and repack surrounding residues
          3. Output: repaired mutant PDB + ΔΔG stability prediction

        Rosetta (alternative):
          rosetta_scripts -parser:protocol mutate_relax.xml
            -in:file:s <input.pdb>
            -parser:script_vars mutation="T315I"

        Args:
            pdb_path:    path to wildtype cleaned PDB
            uniprot_id:  identifier for output naming
            mutation:    mutation string (e.g. "T315I", "G12C")

        Returns:
            Path to mutant PDB structure
        """
        mut_pdb = self.out / f"{uniprot_id}_{mutation}_mutant.pdb"
        if mut_pdb.exists():
            return mut_pdb

        logger.info(f"Modeling mutation {mutation} on {uniprot_id}")

        # Try FoldX if available
        foldx = subprocess.run(["which", "foldx"], capture_output=True, text=True)
        if foldx.returncode == 0:
            # Create FoldX individual list file
            # FoldX mutation format: <wt><chain><resnr><mut>
            # E.g. for T315I chain A: TA315I;
            chain = "A"
            mut_code = f"{mutation[0]}{chain}{mutation[1:-1]}{mutation[-1]};"
            indiv_list = self.out / "individual_list.txt"
            indiv_list.write_text(mut_code + "\n")

            cmd = [
                "foldx",
                "--command=BuildModel",
                f"--pdb={pdb_path.name}",
                f"--pdb-dir={pdb_path.parent}",
                f"--output-dir={self.out}",
                f"--mutant-file={indiv_list}",
                "--numberOfRuns=1"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=self.out)
            if result.returncode == 0:
                foldx_out = self.out / f"{pdb_path.stem}_1.pdb"
                if foldx_out.exists():
                    foldx_out.rename(mut_pdb)
                    logger.success(f"FoldX mutant built: {mut_pdb.name}")
                    return mut_pdb

        # Fallback: simple backbone-only mutation using Biopython
        logger.warning("FoldX unavailable — using simplified residue substitution")
        return self._simple_mutation(pdb_path, mut_pdb, mutation)

    def _simple_mutation(self, src: Path, dst: Path, mutation: str) -> Path:
        """
        Simplified residue name substitution in PDB file.
        Does NOT repack side chains — for visual/annotation purposes only.
        For accurate ΔΔG, use FoldX or Rosetta.
        """
        aa3_map = {
            "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
            "E": "GLU", "Q": "GLN", "G": "GLY", "H": "HIS", "I": "ILE",
            "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
            "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL"
        }
        wt_aa  = aa3_map.get(mutation[0], mutation[0])
        mut_aa = aa3_map.get(mutation[-1], mutation[-1])
        res_nr = mutation[1:-1]

        lines = src.read_text().splitlines()
        new_lines = []
        for line in lines:
            if line.startswith("ATOM") and line[22:26].strip() == res_nr:
                line = line[:17] + mut_aa + line[20:]
            new_lines.append(line)

        dst.write_text("\n".join(new_lines))
        logger.info(f"Simple mutation applied: {mutation} → {dst.name}")
        return dst

    # ─── Batch Predict ────────────────────────────────────────────────────────
    def predict_all(self, protein_data: List[Dict],
                    msa_paths: Dict[str, str],
                    mutations: Dict[str, str] = None) -> Dict[str, str]:
        """
        Run structure prediction for all targets.

        Strategy:
          1. If cleaned PDB template exists → use it (fastest path)
          2. If sequence ≤ ESMFOLD_MAX_LEN and GPU → ESMFold
          3. Else → OpenFold (with MSA if available)
          4. If mutation specified → apply via FoldX/simple patch

        Returns:
            Dict mapping uniprot_id → path to predicted/cleaned PDB
        """
        mutations = mutations or {}
        structure_paths = {}

        for protein in protein_data:
            uid = protein.get("uniprot")
            seq = protein.get("sequence", "")
            gene = protein.get("gene", uid)

            logger.info(f"Structure prediction: {gene} ({uid})")

            # Path 1: existing clean PDB template
            if protein.get("pdb_path") and Path(protein["pdb_path"]).exists():
                pdb_path = Path(protein["pdb_path"])
                logger.info(f"  Using PDB template: {pdb_path.name}")

            # Path 2: ESMFold (fast, no MSA required)
            elif seq and len(seq) <= self.ESMFOLD_MAX_LEN:
                pdb_path = self.predict_esmfold(uid, seq)

            # Path 3: OpenFold (MSA-augmented)
            else:
                fasta_path = Path(protein.get("fasta_path", ""))
                a3m_path   = Path(msa_paths.get(uid, "")) \
                             if msa_paths.get(uid) else None
                pdb_path = self.predict_openfold(uid, fasta_path, a3m_path)

            if pdb_path is None:
                logger.error(f"Structure prediction failed for {gene}")
                continue

            # Apply mutation if specified
            gene_mutation = mutations.get(gene)
            if gene_mutation:
                pdb_path = self.apply_mutations(pdb_path, uid, gene_mutation)
                if pdb_path is None:
                    logger.warning(f"Mutation modeling failed for {gene}:{gene_mutation}")
                    pdb_path = Path(protein.get("pdb_path", ""))

            structure_paths[uid] = str(pdb_path)

        return structure_paths
