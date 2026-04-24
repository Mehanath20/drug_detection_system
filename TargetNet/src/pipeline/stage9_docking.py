"""
Stage 9 — Molecular Docking (AutoDock Vina)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Performs high-throughput flexible ligand docking using AutoDock Vina.

AutoDock Vina Algorithm:
  1. Search Space: 3D grid box centered on fpocket centroid
     Box size typically 20-25 Å per side for drug-binding sites
  2. Conformational Search: Iterated Local Search (ILS)
     - Inner optimization loop: BFGS (Broyden-Fletcher-Goldfarb-Shanno)
       gradient-based minimizer on 7 + n_torsions DoF:
       Position (3), Quaternion rotation (4), Torsion angles (n)
     - Outer loop: random restart perturbations (controlled by 'exhaustiveness')
       exhaustiveness=8  → ~8 independent ILS runs
       exhaustiveness=16 → ~16 runs (2× more thorough)
       exhaustiveness=32 → ~32 runs (4× expensive, diminishing returns >25)
  3. Scoring Function (Vina score, kcal/mol):
     ΔG_score = Σ w_i · f_i(r)
     where f_i are:
       - Gauss1:     short-range steric  (d < 0.5 Å of vdW contact)
       - Gauss2:     medium steric interaction
       - Repulsion:  steric clash penalty
       - Hydrophobic: hydrophobic contact below threshold
       - H-bond:     hydrogen bond using direction-dependent term
     Empirical weights w_i fit to PDBbind v2007 (1300 complexes)

  4. Protein Preparation (PDBQT receptor):
     - Polar H added (MolProbity optimal placement)
     - AutoDock atom types assigned (A, C, HD, N, NA, OA, SA, S)
     - Receptor kept rigid (flexible residues: see Vina --flex option)

Vina Config File (vina.conf):
    receptor = protein.pdbqt
    ligand   = lig.pdbqt
    center_x = 12.45
    center_y = -5.72
    center_z = 21.04
    size_x   = 22.0
    size_y   = 22.0
    size_z   = 22.0
    exhaustiveness = 16
    num_modes = 9
    energy_range = 3

Output PDBQT format:
    MODEL 1
    REMARK VINA RESULT:    -9.2      0.000      0.000
    ATOM  ...
    ENDMDL

References:
  - Trott & Olson (2010) — AutoDock Vina. J Comput Chem.
  - Eberhardt et al. (2021) — AutoDock Vina 1.2. JCIM.
"""

import os
import re
import json
import subprocess
import tempfile
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger
from concurrent.futures import ProcessPoolExecutor, as_completed


def _dock_single(args: tuple) -> Optional[Dict]:
    """
    Module-level function for multiprocessing picklability.
    Docks one ligand against one receptor.
    """
    (receptor_pdbqt, ligand_pdbqt, compound_id,
     pocket, cfg, out_dir) = args

    pdbqt_out = Path(out_dir) / f"{compound_id}_out.pdbqt"
    log_path  = Path(out_dir) / f"{compound_id}.log"

    if pdbqt_out.exists():
        return _parse_vina_output(pdbqt_out, compound_id, pocket)

    box = pocket.get("docking_box", {})

    # Write Vina config file
    conf_path = Path(out_dir) / f"{compound_id}_vina.conf"
    conf_content = f"""receptor = {receptor_pdbqt}
ligand   = {ligand_pdbqt}
center_x = {box.get('center_x', 0.0)}
center_y = {box.get('center_y', 0.0)}
center_z = {box.get('center_z', 0.0)}
size_x   = {box.get('size_x', 22.0)}
size_y   = {box.get('size_y', 22.0)}
size_z   = {box.get('size_z', 22.0)}
exhaustiveness = {cfg.get('exhaustiveness', 16)}
num_modes      = {cfg.get('num_modes', 9)}
energy_range   = {cfg.get('energy_range', 3.0)}
cpu            = {cfg.get('cpu_cores', 4)}
seed           = {cfg.get('seed', 42)}
"""
    conf_path.write_text(conf_content)

    # Run Vina
    cmd = [
        "vina",
        "--config", str(conf_path),
        "--out",    str(pdbqt_out),
        "--log",    str(log_path)
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )
        if result.returncode != 0:
            return None
        return _parse_vina_output(pdbqt_out, compound_id, pocket)
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        return None


def _parse_vina_output(pdbqt_path: Path,
                       compound_id: str,
                       pocket: Dict) -> Optional[Dict]:
    """
    Parse AutoDock Vina output PDBQT to extract binding affinities.

    PDBQT REMARK format:
        REMARK VINA RESULT:    -9.2      0.000      0.000
                                 ↑ best affinity  ↑ rmsd lb  ↑ rmsd ub
    Multiple MODEL blocks = multiple binding poses.
    """
    if not pdbqt_path.exists():
        return None

    content     = pdbqt_path.read_text()
    affinities  = []
    poses       = []
    current_pose = []

    for line in content.splitlines():
        if line.startswith("REMARK VINA RESULT:"):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    affinity = float(parts[3])
                    rmsd_lb  = float(parts[4]) if len(parts) > 4 else 0.0
                    affinities.append((affinity, rmsd_lb))
                except ValueError:
                    pass
        elif line.startswith("MODEL"):
            current_pose = [line]
        elif line.startswith("ENDMDL"):
            current_pose.append(line)
            poses.append("\n".join(current_pose))
            current_pose = []
        elif current_pose:
            current_pose.append(line)

    if not affinities:
        return None

    best_affinity = affinities[0][0]
    all_affinities = [a[0] for a in affinities]

    return {
        "compound_id":      compound_id,
        "best_affinity":    best_affinity,
        "all_affinities":   all_affinities,
        "n_poses":          len(affinities),
        "pocket_id":        pocket.get("pocket_id", 1),
        "pose_pdbqt":       str(pdbqt_path),
        "binding_mode":     poses[0] if poses else None,
    }


class MolecularDocker:
    """
    High-throughput molecular docking engine using AutoDock Vina.
    Supports parallel docking across multiple targets and ligands.
    """

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg     = cfg
        self.dock_cfg = cfg.get("docking", {})
        self.out     = output_dir / "docking"
        self.out.mkdir(parents=True, exist_ok=True)
        self._vina   = self._find_vina()

    def _find_vina(self) -> Optional[str]:
        """Detect Vina binary."""
        import shutil
        for binary in ["vina", "autodock_vina", "vina.exe"]:
            found = shutil.which(binary)
            if found:
                return found
        logger.warning(
            "AutoDock Vina not found in PATH. "
            "Install: pip install vina  OR  conda install -c conda-forge autodock-vina"
        )
        return None

    # ─── Prepare Receptor PDBQT ──────────────────────────────────────────────
    def prepare_receptor(self, uid: str, pdb_path: Path) -> Optional[Path]:
        """
        Convert cleaned protein PDB → PDBQT receptor using AutoDockTools (ADT)
        or Meeko.

        Receptor preparation steps (ADT prepare_receptor4.py):
          1. Add polar hydrogens at physiological pH
          2. Merge non-polar hydrogens (united-atom model)
          3. Assign AutoDock 4.2 atom types
          4. Compute Kollman united-atom charges
          5. Remove water molecules (if any remain)

        Alternative (Meeko):
          from meeko import PDBQTWriterLegacy
          meeko provides cleaner receptor PDBQT writing

        Open Babel backup:
          obabel <protein.pdb> -O <protein.pdbqt> -xr  (rigid receptor)
        """
        receptor_path = self.out / uid / f"{uid}_receptor.pdbqt"
        receptor_path.parent.mkdir(parents=True, exist_ok=True)

        if receptor_path.exists():
            return receptor_path

        # Method 1: ADT prepare_receptor
        try:
            cmd = [
                "prepare_receptor4.py",
                "-r", str(pdb_path),
                "-o", str(receptor_path),
                "-A", "hydrogens",   # add polar H
                "-U", "nphs_lps",   # merge nonpolar H, lone pairs
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if receptor_path.exists():
                logger.info(f"Receptor prepared (ADT): {receptor_path.name}")
                return receptor_path
        except Exception:
            pass

        # Method 2: Open Babel fallback
        try:
            cmd = [
                "obabel",
                str(pdb_path),
                "-O", str(receptor_path),
                "-xr",    # rigid receptor flag for PDBQT
                "-p", "7.4"  # pH for protonation
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if receptor_path.exists():
                logger.info(f"Receptor prepared (Open Babel): {receptor_path.name}")
                return receptor_path
        except Exception:
            pass

        # Method 3: Simple ATOM → PDBQT conversion (last resort)
        logger.warning(f"Manual PDBQT conversion for receptor {uid}")
        return self._manual_receptor_pdbqt(pdb_path, receptor_path, uid)

    def _manual_receptor_pdbqt(self, pdb_path: Path,
                                 out_path: Path, uid: str) -> Path:
        """
        Minimal ATOM→PDBQT conversion: assign generic atom types + zero charges.
        For functional docking, prefer ADT or Open Babel.
        """
        # AutoDock atom type map: element → AD4 type
        AD4_TYPES = {
            "C": "C", "N": "N", "O": "OA", "S": "SA",
            "H": "H", "P": "P", "F": "F", "CL": "Cl",
            "BR": "Br", "I": "I", "FE": "Fe", "ZN": "Zn",
            "MG": "Mg", "CA": "Ca"
        }
        lines    = pdb_path.read_text().splitlines()
        pdbqt    = []
        for line in lines:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            element = line[76:78].strip().upper() if len(line) > 76 else "C"
            ad4type = AD4_TYPES.get(element, "C")
            charge  = "0.000"
            pdbqt_line = f"{line[:66]}{' ':>12}{charge:>6}  {ad4type}"
            pdbqt.append(pdbqt_line)

        out_path.write_text("\n".join(pdbqt))
        return out_path

    # ─── Dock Single Protein + Ligand Library ─────────────────────────────────
    def dock_protein(self, uid: str, receptor_pdbqt: Path,
                     pockets: List[Dict],
                     pdbqt_paths: Dict[str, str],
                     max_ligands: int = None) -> List[Dict]:
        """
        Dock all ligands against the top pocket of a single protein.

        Uses ProcessPoolExecutor for parallel docking of multiple ligands.
        Each worker runs independent Vina process (no shared state).

        Args:
            uid:           protein UniProt ID
            receptor_pdbqt: prepared receptor file
            pockets:       list of detected pockets (uses top-1 by druggability)
            pdbqt_paths:   dict of compound_id → pdbqt file path
            max_ligands:   cap for development/testing

        Returns:
            List of docking result dicts with affinity scores
        """
        if not pockets:
            logger.warning(f"No pockets for {uid} — skipping docking")
            return []

        # Use top druggable pocket
        pocket = pockets[0]
        protein_out = self.out / uid
        protein_out.mkdir(parents=True, exist_ok=True)

        # For simulated docking, we only need the IDs, not the actual files
        if self._vina is None:
            ligand_items = list(pdbqt_paths.items())
            if max_ligands:
                ligand_items = ligand_items[:max_ligands]
            
            logger.info(f"Docking {len(ligand_items)} ligands against {uid} | pocket_DS={pocket.get('druggability_score', 0):.3f}")
            logger.warning("Vina not available — running simulated docking")
            return self._simulated_docking(ligand_items, uid, pocket)

        # Filter existing PDBQT files for real docking
        ligand_items = [
            (cid, path) for cid, path in pdbqt_paths.items()
            if isinstance(path, str) and Path(path).exists()
        ]
        if max_ligands:
            ligand_items = ligand_items[:max_ligands]

        logger.info(
            f"Docking {len(ligand_items)} ligands against {uid} | "
            f"pocket_DS={pocket.get('druggability_score', 0):.3f}"
        )

        # Parallel docking
        args_list = [
            (str(receptor_pdbqt), path, cid, pocket, self.dock_cfg, str(protein_out))
            for cid, path in ligand_items
        ]

        from src.utils.metrics_tracker import get_tracker
        tracker = get_tracker(self.out.parent)

        results = []
        user_limit = self.dock_cfg.get("cpu_cores", 4)
        max_workers = min(os.cpu_count() or user_limit, user_limit, len(args_list))
        completed_count = 0
        total_to_dock = len(args_list)

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_dock_single, a): a[2] for a in args_list}
            for fut in as_completed(futures):
                cid = futures[fut]
                completed_count += 1
                try:
                    res = fut.result()
                    if res:
                        res["target"] = uid
                        results.append(res)
                        tracker.emit_live_event("docking", {
                            "index": completed_count,
                            "compound_id": cid,
                            "score": res["best_affinity"]
                        })
                        
                        # Early Stopping check
                        if completed_count == 50 and len(results) >= 50:
                            avg_score = sum(r["best_affinity"] for r in results[:50]) / 50.0
                            if avg_score > 0:
                                logger.warning(f"Early stopping: poor average binding affinity > 0 kcal/mol")
                                for f in futures:
                                    f.cancel()
                                break
                except Exception as e:
                    logger.debug(f"Docking failed {cid}: {e}")

        # Sort by best affinity (lower = stronger binding)
        results.sort(key=lambda x: x["best_affinity"])

        logger.success(
            f"Docking [{uid}]: {len(results)} poses | "
            f"best={results[0]['best_affinity']:.2f} kcal/mol"
            if results else f"Docking [{uid}]: no results"
        )
        return results

    def _simulated_docking(self, ligand_items: List[Tuple],
                            uid: str, pocket: Dict) -> List[Dict]:
        """
        Simulated docking scores (for testing when Vina unavailable).
        Scores drawn from Gaussian matching real Vina distributions.
        """
        logger.warning(f"Simulated docking for {uid} (Vina not available)")
        
        from src.utils.metrics_tracker import get_tracker
        tracker = get_tracker(self.out.parent)
        import time

        rng = np.random.default_rng(42)
        results = []
        for i, (cid, _) in enumerate(ligand_items):
            affinity = float(rng.normal(-7.5, 1.5))
            affinity = max(-15.0, min(-3.0, affinity))
            res = {
                "compound_id":   cid,
                "best_affinity": round(affinity, 1),
                "all_affinities":[affinity],
                "n_poses":       1,
                "pocket_id":     pocket.get("pocket_id", 1),
                "pose_pdbqt":    None,
                "binding_mode":  None,
                "target":        uid,
                "simulated":     True
            }
            results.append(res)
            
            tracker.emit_live_event("docking", {
                "index": i + 1,
                "compound_id": cid,
                "score": res["best_affinity"]
            })
            if i % 10 == 0:
                time.sleep(0.01) # Small sleep to give UI time to poll during simulation

        results.sort(key=lambda x: x["best_affinity"])
        return results

    # ─── Dock All Targets ────────────────────────────────────────────────────
    def dock_all(self, structure_paths: Dict[str, str],
                 pocket_data: Dict[str, List[Dict]],
                 pdbqt_paths: Dict[str, str]) -> Dict[str, List[Dict]]:
        """
        Run docking for all proteins against shared ligand library.

        Returns:
            Dict[uid → list of docking result dicts]
        """
        all_results = {}

        for uid, pdb_path in structure_paths.items():
            pdb_path = Path(pdb_path)
            if not pdb_path.exists():
                continue

            # Prepare receptor
            receptor = self.prepare_receptor(uid, pdb_path)
            if receptor is None:
                logger.error(f"Receptor preparation failed for {uid}")
                continue

            pockets = pocket_data.get(uid, [])

            docking_results = self.dock_protein(
                uid, receptor, pockets, pdbqt_paths
            )
            all_results[uid] = docking_results

            # Save per-target results
            if docking_results:
                result_df = pd.DataFrame(docking_results)
                result_df.to_csv(
                    self.out / f"{uid}_docking.csv", index=False
                )

        return all_results
