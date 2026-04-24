"""
Stage 8 — Ligand Preprocessing Pipeline
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Full ligand preparation pipeline for molecular docking:

1. SMILES Sanitization (RDKit):
   - Chem.MolFromSmiles() — parse and kekulize
   - Chem.SanitizeMol() — valence checking, aromaticity perception
   - Remove invalid / unparseable entries

2. 3D Conformation Generation (ETKDG):
   - AllChem.EmbedMolecule() with ETKDGv3 force field
   - ETKDG: Experimental Torsion Knowledge Distance Geometry
     Uses experimental torsion angle statistics from CSD/PDB to bias
     initial geometry → improved convergence and accuracy vs. random DG
   - AllChem.MMFFOptimizeMolecule() — MMFF94 force field minimization

3. Gasteiger Charge Assignment:
   - AllChem.ComputeGasteigerCharges() — iterative partial equalization
   - Required for AutoDock PDBQT format
   - Stored in atom.GetPropsAsDict()['_GasteigerCharge']

4. Tautomer Enumeration:
   - rdMolStandardize.TautomerEnumerator — generate canonical tautomers
   - Select most stable tautomer based on RDKit stability rules
   - Important: different tautomers dock differently

5. Stereoisomer Handling:
   - rdkit.Chem.EnumerateStereoisomers.EnumerateStereoisomers()
   - Enumerate undefined stereocenters (up to 4 centers max)
   - Dock each stereoisomer separately; best pose wins

6. File Format Conversion:
   SMILES → RDKit Mol → 3D SDF → MOL2 (Open Babel) → PDBQT (Meeko)

   PDB/PDBQT format notes:
     - PDBQT adds torsion tree (BRANCH / ENDBRANCH records)
     - Rotatable bonds defined by Meeko using SMARTS patterns
     - AutoDock assigns AD4 atom types from element + hybridization

File Format Reference:
  SDF:    MDL Structure Data File — V2000/V3000 MOL block + $$$$ separator
  MOL2:   Tripos SYBYL format — atom types + bond types + charges
  PDBQT:  PDB + partial charges + atom types + torsion tree

References:
  - Riniker & Landrum (2015) — ETKDG. JCIM.
  - Gasteiger & Marsili (1980) — Iterative partial charges.
  - Meeko: https://github.com/forlilab/Meeko
"""

import os
import re
import json
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
from loguru import logger

try:
    from rdkit import Chem
    from rdkit.Chem import (
        AllChem, Descriptors, rdMolDescriptors,
        rdDepictor
    )
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.EnumerateStereoisomers import (
        EnumerateStereoisomers, StereoEnumerationOptions
    )
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False
    logger.error("RDKit not available — ligand preprocessing will be limited")


class LigandPreprocessor:
    """
    Complete ligand preprocessing pipeline:
    SMILES → sanitize → tautomers → 3D embed → charges → PDBQT
    """

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg   = cfg
        self.out   = output_dir / "compounds"
        self.pdbqt = self.out / "pdbqt"
        self.sdf   = self.out / "sdf"
        self.out.mkdir(parents=True, exist_ok=True)
        self.pdbqt.mkdir(parents=True, exist_ok=True)
        self.sdf.mkdir(parents=True, exist_ok=True)
        self.lip     = cfg.get("lipinski", {})
        self._tauto  = rdMolStandardize.TautomerEnumerator() if RDKIT_OK else None

    # ─── SMILES Sanitization ──────────────────────────────────────────────────
    def sanitize_smiles(self, smiles: str) -> Optional[str]:
        """
        Sanitize and canonicalize a SMILES string using RDKit.

        Operations:
          1. Chem.MolFromSmiles()   — parse with valence checking
          2. Chem.SanitizeMol()     — kekulize, set aromaticity, ring info
          3. Chem.MolToSmiles()     — canonical SMILES (Morgan algorithm)

        RDKit sanitization flags:
          SANITIZE_FINDRADICALS  — detect radical electrons
          SANITIZE_SETAROMATICITY — assign aromatic bonds (RDKit aromaticity model)
          SANITIZE_SETCONJUGATION — identify conjugated systems
          SANITIZE_SETHYDS        — implicit/explicit H assignment
          SANITIZE_SYMMRINGS      — symmetric SSSR ring perception

        Returns canonical SMILES or None if invalid.
        """
        if not RDKIT_OK:
            return smiles
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            # Full sanitization
            Chem.SanitizeMol(mol)
            # Remove explicit Hs (implicit suffices for docking prep)
            mol = Chem.RemoveHs(mol)
            return Chem.MolToSmiles(mol)
        except Exception:
            return None

    # ─── Tautomer Enumeration ─────────────────────────────────────────────────
    def get_canonical_tautomer(self, mol) -> Any:
        """
        Return the canonical (most stable) tautomer of a molecule.

        RDKit TautomerEnumerator uses a set of SMARTS-based tautomeric
        transformation rules (IUPAC recommendations + empirical rules):
          - Keto-enol tautomerism:     O=CC → OC=C
          - Amide-imidic acid:         C(=O)N → C(O)=N
          - Pyridone-hydroxypyridine:  common in active site probes

        The canonical tautomer minimizes an internal scoring function
        based on bond order, hybridization preferences, and known
        aromaticity stability.

        Args:
            mol: RDKit Mol object
        Returns:
            RDKit Mol of canonical tautomer
        """
        if self._tauto is None:
            return mol
        try:
            canon = self._tauto.Canonicalize(mol)
            return canon
        except Exception:
            return mol

    # ─── Stereoisomer Handling ────────────────────────────────────────────────
    def enumerate_stereocenters(self, mol, max_isomers: int = 4) -> List[Any]:
        """
        Enumerate undefined stereocenters and return list of stereoisomer mols.

        Stereocenters identified by:
          - Chiral carbon: 4 different substituents (CIP R/S)
          - Axial chirality: atropisomers (biaryl, allenes)
          - Double bond E/Z: geometric isomerism

        StereoEnumerationOptions:
          unique=True: only unique stereoisomers (no duplicates from symmetry)
          maxIsomers:  cap to avoid combinatorial explosion
        """
        if not RDKIT_OK:
            return [mol]
        try:
            opts = StereoEnumerationOptions(unique=True, maxIsomers=max_isomers)
            isomers = list(EnumerateStereoisomers(mol, options=opts))
            return isomers if isomers else [mol]
        except Exception:
            return [mol]

    # ─── 3D Conformation Embedding ────────────────────────────────────────────
    def embed_3d(self, mol, method: str = "etkdg") -> Optional[Any]:
        """
        Generate 3D conformation using distance geometry.

        ETKDG (Experimental Torsion Knowledge Distance Geometry) — ETKDGv3:
          1. Distance bounds matrix construction
             - Covalent distance bounds from bond lengths
             - Non-bonded bounds from van der Waals radii
             - Chirality constraints from stereocenters
          2. Torsion angle biasing
             - Reads CSD/PDB torsion statistics library
             - Adds extra distance constraints to prefer low-strain torsions
          3. Distance geometry embedding
             - Randomly sample distance matrix satisfying all bounds
             - Project to 3D with metric matrix embedding (PCA)
          4. Minimization
             - MMFF94 force field gradient descent
             - Converges within 200 iterations for drug-sized molecules

        Args:
            mol:    RDKit Mol (2D, from SMILES)
            method: 'etkdg' (recommended) or 'rdkit' (random DG)

        Returns:
            RDKit Mol with 3D conformation added, or None on failure
        """
        if not RDKIT_OK:
            return None
        try:
            # Add explicit hydrogens for correct 3D geometry
            mol_3d = Chem.AddHs(mol)

            if method == "etkdg":
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.numThreads = 0   # use all available cores
            else:
                params = AllChem.EmbedParameters()
                params.randomSeed = 42

            result = AllChem.EmbedMolecule(mol_3d, params)
            if result == -1:
                # Try random embedding as fallback
                logger.debug("ETKDG failed — trying random DG embedding")
                result = AllChem.EmbedMolecule(mol_3d, AllChem.EmbedParameters())
                if result == -1:
                    return None

            # MMFF94 force field minimization
            try:
                mmff_result = AllChem.MMFFOptimizeMolecule(mol_3d, maxIters=500)
                if mmff_result == -1:
                    # MMFF failed — try UFF fallback
                    AllChem.UFFOptimizeMolecule(mol_3d, maxIters=500)
            except Exception:
                pass  # geometry is still usable even without minimization

            return mol_3d

        except Exception as e:
            logger.debug(f"3D embedding failed: {e}")
            return None

    # ─── Gasteiger Charges ────────────────────────────────────────────────────
    def assign_gasteiger_charges(self, mol) -> Any:
        """
        Compute and assign Gasteiger-Marsili partial charges.

        Algorithm (Gasteiger-Marsili, 1980):
          1. Assign initial electronegativity χ_i to each atom based on:
             χ_i = a + b·q + c·q²  (parameters tabulated per element × hybridization)
          2. Iterative charge transfer:
             Δq_ij = (χ_j - χ_i) / (χ_j + χ_i)  × damping_factor
          3. Update charges: q_i = q_i + Σ_j Δq_ij
          4. Repeat until convergence (typically 12 iterations)

        Charges are stored as atom properties: atom.GetDoubleProp('_GasteigerCharge')
        Required for AutoDock PDBQT format (columns 68-76).

        Limitation:
          Gasteiger charges are approximate. For higher accuracy,
          use AM1-BCC RESP charges (via Antechamber/AMBER) or
          DFT-derived RESP charges. However, Gasteiger is standard for Vina.
        """
        if not RDKIT_OK:
            return mol
        try:
            AllChem.ComputeGasteigerCharges(mol)
            return mol
        except Exception as e:
            logger.warning(f"Gasteiger charge assignment failed: {e}")
            return mol

    # ─── Save 3D SDF ─────────────────────────────────────────────────────────
    def save_sdf(self, mol, compound_id: str) -> Optional[Path]:
        """
        Write 3D molecule to SDF (Structure Data File) format.

        SDF V2000 format:
          Line 1:  molecule name
          Line 2:  program + date header
          Line 3:  comment
          Counts:  [natoms] [nbonds] ...  V2000
          Atom block: x y z element [mass_diff] [charge] [stereo] ...
          Bond block: atom1 atom2 bond_type [stereo]
          Properties: M  CHG, M  ISO, M  RAD etc.
          $$$$ delimiter (end of record)

        SDF properties section:
          > <field_name>
          value
          (blank line)
        """
        if mol is None:
            return None
        sdf_path = self.sdf / f"{compound_id}.sdf"
        writer   = Chem.SDWriter(str(sdf_path))
        writer.write(mol)
        writer.close()
        return sdf_path

    # ─── PDBQT Conversion (Meeko) ─────────────────────────────────────────────
    def convert_to_pdbqt(self, sdf_path: Path, compound_id: str) -> Optional[Path]:
        """
        Convert SDF to PDBQT format using Meeko (AutoDock-ready).

        Meeko PDBQT output:
          1. Reads SDF with Gasteiger charges
          2. Assigns AutoDock 4.2 atom types:
             C → C    (aliphatic C)
             Carom → A  (aromatic C)
             N → NA   (H-bond acceptor N)
             NH → HD  (H-bond donor N)
             O=C → OA (H-bond acceptor O, sp2)
             S → SA   (H-bond acceptor S)
          3. Identifies rotatable bonds (SMARTS: [!$([NH]!@C(=O))&!D1&!$(*#*)]-&!@[!$([NH]!@C(=O))&!D1&!$(*#*)])
          4. Writes BRANCH / ENDBRANCH torsion tree
          5. ROOT atom = atom with highest molecular depth centrality

        Alternative: Open Babel
            obabel <sdf_path> -O <pdbqt_path> --partialcharge gasteiger
                              -h --gen3d     # (if no 3D coords)

        Returns:
            Path to PDBQT file or None on failure
        """
        pdbqt_path = self.pdbqt / f"{compound_id}.pdbqt"
        if pdbqt_path.exists():
            return pdbqt_path

        # Method 1: Meeko (preferred)
        try:
            from meeko import MoleculePreparation, PDBQTWriterLegacy
            mol = Chem.MolFromMolFile(str(sdf_path), removeHs=False)
            if mol is None:
                raise ValueError("Could not parse SDF")
            prep = MoleculePreparation()
            mol_setups = prep.prepare(mol)
            if mol_setups:
                writer = PDBQTWriterLegacy()
                with open(pdbqt_path, "w") as f:
                    for setup in mol_setups:
                        f.write(writer.write_string(setup)[0])
                return pdbqt_path
        except Exception as e:
            logger.debug(f"Meeko PDBQT conversion failed: {e}")

        # Method 2: Open Babel fallback
        try:
            cmd = [
                "obabel",
                str(sdf_path),
                "-O", str(pdbqt_path),
                "--partialcharge", "gasteiger",
                "-h"
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if pdbqt_path.exists() and pdbqt_path.stat().st_size > 0:
                return pdbqt_path
        except Exception as e:
            logger.debug(f"Open Babel conversion failed: {e}")

        return None

    # ─── Compute Molecular Properties ─────────────────────────────────────────
    def compute_properties(self, mol) -> Dict[str, float]:
        """
        Compute drug-likeness descriptors for filtering and visualization:

        QED (Quantitative Estimate of Drug-likeness):
          Composite score combining 8 descriptors (Bickerton 2012):
          MW, logP, HBD, HBA, PSA, rotbonds, arom_rings, alerts
          Range: 0-1  |  >0.67 = drug-like  |  <0.34 = drug-unlikely

        SA Score (Synthetic Accessibility):
          Ertl & Schuffenhauer (2009) — fragment contribution scoring
          Range: 1-10  |  1-3 = easy synthesis  |  >6 = very difficult
          Based on frequency of molecular fragments in PubChem

        Fsp3 (Fraction of sp3 Carbons):
          Fsp3 = n(sp3 C) / n(total C)
          Higher = more 3D character → better selectivity, solubility
          Drug-likeness guideline: Fsp3 > 0.47 preferred
        """
        if not RDKIT_OK or mol is None:
            return {}
        try:
            from rdkit.Chem import QED
            from rdkit.Chem.Descriptors import (
                ExactMolWt, MolLogP, NumHDonors, NumHAcceptors
            )
            qed_score = QED.qed(mol)

            # SA score (if available)
            try:
                from rdkit.Contrib.SA_Score import sascorer
                sa = sascorer.calculateScore(mol)
            except Exception:
                sa = None

            # Fsp3
            n_sp3 = sum(1 for a in mol.GetAtoms()
                        if a.GetHybridization() == Chem.rdchem.HybridizationType.SP3
                        and a.GetAtomicNum() == 6)
            n_c   = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() == 6)
            fsp3  = round(n_sp3 / max(n_c, 1), 3)

            return {
                "mw":      round(ExactMolWt(mol), 2),
                "logp":    round(MolLogP(mol), 3),
                "hbd":     NumHDonors(mol),
                "hba":     NumHAcceptors(mol),
                "tpsa":    round(rdMolDescriptors.CalcTPSA(mol), 2),
                "rotbonds":rdMolDescriptors.CalcNumRotatableBonds(mol),
                "qed":     round(qed_score, 4),
                "sa_score":round(sa, 3) if sa else None,
                "fsp3":    fsp3,
                "n_rings": rdMolDescriptors.CalcNumRings(mol),
                "n_aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
            }
        except Exception as e:
            logger.debug(f"Property computation failed: {e}")
            return {}

    # ─── Process Single Compound ─────────────────────────────────────────────
    def prepare_compound(self, row: pd.Series) -> Optional[Dict]:
        """
        Full preparation pipeline for a single compound row.
        Returns enriched dictionary with properties and file paths.
        """
        smiles = row.get("smiles", "")
        cid    = row.get("compound_id", f"cpd_{row.name}")

        # 1. Sanitize SMILES
        canon_smiles = self.sanitize_smiles(smiles)
        if not canon_smiles:
            return None

        # 2. Create RDKit mol
        mol = Chem.MolFromSmiles(canon_smiles)
        if mol is None:
            return None

        # 3. Get canonical tautomer
        mol = self.get_canonical_tautomer(mol)

        # 4. Assign Gasteiger charges
        mol = self.assign_gasteiger_charges(mol)

        # 5. Compute 2D properties first (before 3D — faster)
        props = self.compute_properties(mol)

        # 6. Generate 3D conformation
        mol_3d = self.embed_3d(mol)
        if mol_3d is None:
            logger.debug(f"3D embedding failed: {cid}")
            return None

        # 7. Write SDF
        sdf_path = self.save_sdf(mol_3d, cid)

        # 8. Convert to PDBQT
        pdbqt_path = self.convert_to_pdbqt(sdf_path, cid) if sdf_path else None

        result = dict(row)
        result.update(props)
        result["canonical_smiles"] = canon_smiles
        result["sdf_path"]         = str(sdf_path) if sdf_path else None
        result["pdbqt_path"]       = str(pdbqt_path) if pdbqt_path else None

        return result

    # ─── Batch Preprocessing ─────────────────────────────────────────────────
    def prepare_all(self, compound_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        Process all compounds:
          1. Parallel preprocessing (joblib)
          2. Filter out failed 3D embeddings
          3. Return processed DataFrame + pdbqt path dict

        Returns:
            (processed_df, pdbqt_paths)
        """
        from joblib import Parallel, delayed

        logger.info(f"Preprocessing {len(compound_df)} compounds (3D embed + PDBQT)")

        results = Parallel(n_jobs=1, backend="sequential", verbose=0)(
            delayed(self.prepare_compound)(row)
            for _, row in compound_df.iterrows()
        )

        # Filter out failed — keep compounds with at least a valid 3D SDF
        # (pdbqt_path may be None when Vina is absent; simulated docking still works)
        valid = [r for r in results if r is not None and r.get("sdf_path")]
        if not valid:
            logger.error("All compounds failed preprocessing!")
            return pd.DataFrame(), {}

        processed_df = pd.DataFrame(valid)

        # Build pdbqt path dict
        pdbqt_paths = {
            row["compound_id"]: row.get("pdbqt_path")
            for _, row in processed_df.iterrows()
        }

        # Save
        out_path = self.out / "compounds_processed.parquet"
        processed_df.to_parquet(out_path, index=False)

        logger.success(
            f"Preprocessing complete: {len(processed_df)}/{len(compound_df)} passed | "
            f"PDBQT files: {len(pdbqt_paths)}"
        )
        return processed_df, pdbqt_paths
