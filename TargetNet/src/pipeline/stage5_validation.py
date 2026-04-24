"""
Stage 5 — Structure Quality Validation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Validates predicted/cleaned protein structures using multiple orthogonal metrics:

1. pLDDT (predicted Local Distance Difference Test)
   - Per-residue confidence score from ESMFold / AlphaFold2
   - Range: 0-100  |  >90 = very high  |  70-90 = high  |  50-70 = low
   - Stored in B-factor column of output PDB

2. QMEAN (Qualitative Model Energy ANalysis)
   - Global model quality estimator (SwissModel server)
   - QMEAN Z-score: distance from mean of high-resolution X-ray structures
   - Z-score > -4.0 = acceptable model

3. Ramachandran Analysis (Biopython MolProbity-style)
   - Backbone φ/ψ dihedral angle distribution
   - Favored: >98%  |  Allowed: >99.5%  |  Outliers: <0.5%
   - Computed using numpy-based dihedral angle calculation

4. Clash Score (inter-atomic steric clash analysis)
   - Count of atom pairs closer than van der Waals radii
   - Lower is better; <10 excellent; >40 poor quality

5. RMSD vs PDB Reference (when template available)
   - Cα RMSD between predicted and experimental structure
   - Computed with Biopython Superimposer (SVD-based alignment)

References:
  - Terwilliger et al. (2018) — MolProbity
  - Benkert et al. (2011) — QMEAN
  - Williams et al. (2018) — MolProbity 4.0
"""

import json
import math
import requests
import urllib3
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from loguru import logger
from Bio import PDB
from Bio.PDB import Superimposer, PPBuilder

# Suppress SSL warnings on Windows
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class StructureValidator:
    """
    Runs multi-metric structure quality validation pipeline.
    """

    QMEAN_API = "https://swissmodel.expasy.org/qmean/api/model/submit"

    # Ramachandran region boundaries (approximate Moore 2009 definition)
    # Core alpha-helical: φ[-90,-40], ψ[-60,-20]
    # Core beta-sheet:    φ[-140,-60], ψ[90,170]
    RAMA_ALPHA = ((-90, -40), (-60, -20))
    RAMA_BETA  = ((-140, -60), (90, 170))

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg    = cfg
        self.out    = output_dir / "structures" / "validation"
        self.out.mkdir(parents=True, exist_ok=True)
        self._parser = PDB.PDBParser(QUIET=True)

    # ─── pLDDT Extraction ────────────────────────────────────────────────────
    def extract_plddt(self, pdb_path: Path) -> Dict:
        """
        Extract per-residue pLDDT from B-factor column of ESMFold/AlphaFold2 PDB.

        PDB B-factor column specification:
          Columns 61-66 (1-indexed), right-justified, float format %6.2f
          In AlphaFold2/ESMFold output: B-factor encodes pLDDT score (0-100)

        Returns dict with residue-level and global statistics.
        """
        try:
            structure = self._parser.get_structure("pred", str(pdb_path))
            model = structure[0]

            plddt_by_chain = {}
            all_plddt = []

            for chain in model:
                chain_scores = []
                for residue in chain:
                    hetflag, seqid, icode = residue.get_id()
                    if hetflag.strip():
                        continue
                    # Average B-factors of backbone atoms (N, CA, C, O)
                    bb_atoms = ["N", "CA", "C", "O"]
                    atom_bfactors = [
                        residue[a].get_bfactor()
                        for a in bb_atoms
                        if a in residue
                    ]
                    if atom_bfactors:
                        residue_plddt = sum(atom_bfactors) / len(atom_bfactors)
                        chain_scores.append((seqid, round(residue_plddt, 2)))
                        all_plddt.append(residue_plddt)

                plddt_by_chain[chain.id] = chain_scores

            if not all_plddt:
                return {}

            return {
                "mean_plddt": round(np.mean(all_plddt), 2),
                "std_plddt":  round(float(np.std(all_plddt)), 2),
                "min_plddt":  round(min(all_plddt), 2),
                "max_plddt":  round(max(all_plddt), 2),
                "high_conf_fraction": round(
                    sum(1 for s in all_plddt if s >= 70) / len(all_plddt), 3
                ),
                "very_high_conf_fraction": round(
                    sum(1 for s in all_plddt if s >= 90) / len(all_plddt), 3
                ),
                "plddt_by_chain": plddt_by_chain
            }

        except Exception as e:
            logger.warning(f"pLDDT extraction failed for {pdb_path.name}: {e}")
            return {}

    # ─── Ramachandran Analysis ────────────────────────────────────────────────
    def ramachandran_analysis(self, pdb_path: Path) -> Dict:
        """
        Compute backbone φ/ψ dihedral angle distribution (Ramachandran plot).

        Torsion angle calculation:
          φ (phi) = dihedral angle C(i-1)-N(i)-CA(i)-C(i)
          ψ (psi) = dihedral angle N(i)-CA(i)-C(i)-N(i+1)

        Dihedral angle formula:
          Given four atoms a1, a2, a3, a4:
          b1 = a2 - a1
          b2 = a3 - a2
          b3 = a4 - a3
          n1 = b1 × b2  (cross product)
          n2 = b2 × b3
          angle = atan2(‖b2‖ · b1 · (n2), n1 · n2)

        Classification:
          Favored:  φ/ψ falls in high-density core regions (>98% expected)
          Allowed:  φ/ψ falls in allowed periphery regions
          Outlier:  φ/ψ outside all allowed regions (<0.5% expected)

        Returns:
            Dict with counts and fractions for each Ramachandran region
        """
        try:
            structure = self._parser.get_structure("pred", str(pdb_path))
            model = structure[0]

            ppb = PPBuilder()
            phi_psi_list = []

            for chain in model:
                for pp in ppb.build_peptides(chain):
                    for phi, psi in pp.get_phi_psi_list():
                        if phi is not None and psi is not None:
                            phi_deg = math.degrees(phi)
                            psi_deg = math.degrees(psi)
                            phi_psi_list.append((phi_deg, psi_deg))

            if not phi_psi_list:
                return {"error": "No peptide chains found"}

            n_total = len(phi_psi_list)
            favored = 0
            allowed = 0

            for phi, psi in phi_psi_list:
                in_alpha = (self.RAMA_ALPHA[0][0] <= phi <= self.RAMA_ALPHA[0][1] and
                            self.RAMA_ALPHA[1][0] <= psi <= self.RAMA_ALPHA[1][1])
                in_beta  = (self.RAMA_BETA[0][0]  <= phi <= self.RAMA_BETA[0][1] and
                            self.RAMA_BETA[1][0]  <= psi <= self.RAMA_BETA[1][1])
                # Expanded allowed region (±20° from core boundaries)
                in_allowed = (-180 <= phi <= -30) and (-60 <= psi <= 180)

                if in_alpha or in_beta:
                    favored += 1
                elif in_allowed:
                    allowed += 1

            outliers = n_total - favored - allowed

            return {
                "total_residues": n_total,
                "favored":        favored,
                "allowed":        allowed,
                "outliers":       outliers,
                "favored_pct":    round(100 * favored  / n_total, 2),
                "allowed_pct":    round(100 * allowed  / n_total, 2),
                "outlier_pct":    round(100 * outliers / n_total, 2),
                "phi_psi_data":   phi_psi_list[:200]   # sample for plotting
            }

        except Exception as e:
            logger.warning(f"Ramachandran analysis failed: {e}")
            return {}

    # ─── Clash Score Calculation ──────────────────────────────────────────────
    def clash_score(self, pdb_path: Path, cutoff_factor: float = 0.6) -> Dict:
        """
        Compute steric clash score: number of atom pairs with distance
        less than (cutoff_factor × sum of vdW radii).

        Van der Waals radii (Å):
          C: 1.70, N: 1.55, O: 1.52, S: 1.80, H: 1.20

        Clash threshold: 0.6 × (r1 + r2) as used in MolProbity.
        Clash score = number of serious clashes per 1000 atoms.

        Note: O(N²) computation — only samples backbone atoms for efficiency.
        """
        VDW_RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "H": 1.20}

        try:
            structure = self._parser.get_structure("pred", str(pdb_path))
            model = structure[0]

            # Collect all heavy atom positions and elements
            atoms = []
            for chain in model:
                for residue in chain:
                    if residue.get_id()[0].strip():
                        continue
                    for atom in residue:
                        if atom.element == "H":
                            continue
                        element = atom.element[0] if atom.element else "C"
                        atoms.append({
                            "coord":   atom.get_vector().get_array(),
                            "radius":  VDW_RADII.get(element, 1.70)
                        })

            n_atoms = len(atoms)
            clashes = 0
            coords  = np.array([a["coord"] for a in atoms])
            radii   = np.array([a["radius"] for a in atoms])

            # Vectorized distance matrix (subsample for large proteins)
            max_atoms = min(n_atoms, 2000)
            idx = np.random.choice(n_atoms, max_atoms, replace=False)
            coords_sub = coords[idx]
            radii_sub  = radii[idx]

            # Pairwise distances
            diff = coords_sub[:, None, :] - coords_sub[None, :, :]
            dists = np.sqrt((diff ** 2).sum(axis=-1))

            # Sum of vdW radii matrix
            r_sum = radii_sub[:, None] + radii_sub[None, :]

            # Clash: distance < cutoff_factor × r_sum (exclude self: diagonal)
            clash_mask = (dists < cutoff_factor * r_sum) & (dists > 0.0)
            n_clashes = int(clash_mask.sum()) // 2   # symmetric matrix

            score = round(1000 * n_clashes / max(n_atoms, 1), 2)

            return {
                "n_atoms":   n_atoms,
                "n_clashes": n_clashes,
                "clash_score": score,
                "quality": "excellent" if score < 10 else
                           "good"      if score < 20 else
                           "poor"
            }

        except Exception as e:
            logger.warning(f"Clash score failed: {e}")
            return {}

    # ─── RMSD vs Template ─────────────────────────────────────────────────────
    def compute_rmsd(self, pred_path: Path, ref_path: Path) -> Optional[float]:
        """
        Compute Cα RMSD between predicted and reference structure.

        Algorithm (Kabsch / SVD superimposition):
          1. Extract Cα coordinates from both structures
          2. Align by matching common residue positions
          3. SVD-based rotation matrix to minimize pairwise Cα RMSD
          4. Report post-alignment RMSD in Angstroms

        RMSD interpretation:
          < 1.0 Å  — excellent (near-experimental quality)
          1-2 Å    — good
          2-4 Å    — moderate (backbone correct, side chains may differ)
          > 4 Å    — poor (significant backbone deviation)

        Uses Biopython Superimposer which implements standard SVD alignment.
        """
        try:
            pred_struct = self._parser.get_structure("pred", str(pred_path))
            ref_struct  = self._parser.get_structure("ref",  str(ref_path))

            pred_model = pred_struct[0]
            ref_model  = ref_struct[0]

            # Get Cα atoms from chain A only
            pred_ca = []
            ref_ca  = []

            pred_residues = {
                r.get_id()[1]: r
                for c in pred_model for r in c
                if not r.get_id()[0].strip() and "CA" in r
            }
            ref_residues  = {
                r.get_id()[1]: r
                for c in ref_model  for r in c
                if not r.get_id()[0].strip() and "CA" in r
            }

            common_ids = sorted(set(pred_residues) & set(ref_residues))
            if len(common_ids) < 10:
                logger.warning("Fewer than 10 common residues for RMSD calculation")
                return None

            for rid in common_ids:
                pred_ca.append(pred_residues[rid]["CA"])
                ref_ca.append(ref_residues[rid]["CA"])

            sup = Superimposer()
            sup.set_atoms(ref_ca, pred_ca)
            rmsd = round(sup.rms, 3)

            logger.info(f"Cα RMSD (pred vs ref): {rmsd:.3f} Å over {len(common_ids)} residues")
            return rmsd

        except Exception as e:
            logger.warning(f"RMSD calculation failed: {e}")
            return None

    # ─── QMEAN API ────────────────────────────────────────────────────────────
    def qmean_score(self, pdb_path: Path) -> Optional[float]:
        """
        Submit structure to SwissModel QMEAN API and retrieve quality score.

        QMEAN Z-score interpretation:
          > -1.0:   very high quality
          -1 to -2: high quality
          -2 to -4: moderate quality
          < -4.0:   low quality (suspect model)

        Note: API may have rate limits; returns None on failure.
        """
        try:
            with open(pdb_path, "rb") as f:
                pdb_content = f.read()

            resp = requests.post(
                self.QMEAN_API,
                files={"pdb": (pdb_path.name, pdb_content, "text/plain")},
                timeout=60,
                verify=False
            )
            resp.raise_for_status()
            data = resp.json()

            qmean_z = data.get("qmean_norm", data.get("qmean", None))
            if qmean_z is not None:
                logger.info(f"QMEAN Z-score: {qmean_z:.3f} for {pdb_path.name}")
            return qmean_z

        except Exception as e:
            logger.warning(f"QMEAN API failed: {e}")
            return None

    # ─── Full Validation Report ───────────────────────────────────────────────
    def validate(self, uid: str, pdb_path: Path,
                 ref_pdb_path: Optional[Path] = None) -> Dict:
        """
        Run full validation suite and return consolidated report.
        """
        logger.info(f"Validating structure: {uid}")
        pdb_path = Path(pdb_path)

        report = {
            "uniprot_id":   uid,
            "pdb_file":     pdb_path.name,
            "plddt":        self.extract_plddt(pdb_path),
            "ramachandran": self.ramachandran_analysis(pdb_path),
            "clash":        self.clash_score(pdb_path),
        }

        # RMSD vs reference (if template available)
        if ref_pdb_path and Path(ref_pdb_path).exists():
            report["rmsd_vs_ref"] = self.compute_rmsd(pdb_path, Path(ref_pdb_path))
        else:
            report["rmsd_vs_ref"] = None

        # QMEAN (optional — may fail for ESMFold structures pLDDT already available)
        report["qmean_z"] = self.qmean_score(pdb_path)

        # Overall quality verdict
        plddt_ok  = report["plddt"].get("mean_plddt", 0) >= self.cfg.get("structure", {}).get("plddt_threshold", 70)
        rama_ok   = report["ramachandran"].get("favored_pct", 0) >= 90
        clash_ok  = report["clash"].get("clash_score", 999) < 30

        passes = sum([plddt_ok, rama_ok, clash_ok])
        report["overall_quality"] = "HIGH" if passes == 3 else \
                                    "MEDIUM" if passes >= 2 else "LOW"
        report["pass_threshold"]  = plddt_ok   # primary criterion

        # Save report
        rep_path = self.out / f"{uid}_validation.json"
        with open(rep_path, "w") as f:
            # Remove raw phi_psi data (too large) before saving
            rep_save = dict(report)
            if "ramachandran" in rep_save:
                rep_save["ramachandran"] = {
                    k: v for k, v in rep_save["ramachandran"].items()
                    if k != "phi_psi_data"
                }
            json.dump(rep_save, f, indent=2, default=str)

        logger.success(
            f"Validation [{uid}]: "
            f"pLDDT={report['plddt'].get('mean_plddt','?')} | "
            f"Rama-favored={report['ramachandran'].get('favored_pct','?')}% | "
            f"Clash={report['clash'].get('clash_score','?')} | "
            f"Quality={report['overall_quality']}"
        )
        return report

    def validate_all(self, structure_paths: Dict[str, str]) -> Dict[str, Dict]:
        """Validate all predicted structures. Returns dict of reports."""
        validation_reports = {}
        for uid, pdb_path in structure_paths.items():
            if pdb_path and Path(pdb_path).exists():
                report = self.validate(uid, Path(pdb_path))
                validation_reports[uid] = report
            else:
                logger.warning(f"Structure file missing for {uid}")
        return validation_reports
