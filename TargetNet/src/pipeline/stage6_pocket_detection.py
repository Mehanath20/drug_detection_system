"""
Stage 6 — Binding Pocket Detection
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Detects and characterizes druggable binding pockets in protein structures
using fpocket (fast Voronoi-based pocket detection).

Algorithm (fpocket):
  1. α-sphere computation via Voronoi tessellation
     - Places probe spheres at positions tangent to 4 protein atoms
     - α-sphere: largest sphere fitting in cavity with 0 atom clashes
  2. Clustering of α-spheres into pockets
     - Single-linkage clustering with distance cutoff
     - Minimum cluster size filter (>= 35 α-spheres by default)
  3. Pocket scoring via 22 descriptors:
     - Druggability score (DS): trained SVM on known drug-binding pockets
     - Volume: total pocket volume (Å³)
     - Hydrophobicity score
     - Polarity score (fraction polar α-spheres)
     - Drug score: composite measure for lead-likeness

Druggability Classification:
  DS > 0.5  → highly druggable
  DS > 0.3  → potentially druggable
  DS < 0.3  → likely undruggable (consider allosteric pockets)

PDB2PDBQT (Pocket → Grid):
  After pocket detection, the centroid coordinates are used to define
  the AutoDock Vina search box center. Box size = max pocket extent + padding.

Output per protein:
  - <uid>_out/                    fpocket output directory
  - <uid>_pockets.json            ranked pocket properties
  - <uid>_pocket1.pdb             α-sphere cloud for top pocket

References:
  - Le Guilloux et al. (2009) — fpocket. BMC Bioinformatics.
  - Schmidtke & Barril (2010) — Druggability prediction
"""

import json
import shutil
import subprocess
import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from loguru import logger


class PocketDetector:
    """
    Detects and ranks binding pockets using fpocket.
    Falls back to geometric center of known binding residues if fpocket unavailable.
    """

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg     = cfg
        self.out     = output_dir / "structures" / "pockets"
        self.out.mkdir(parents=True, exist_ok=True)
        self.padding = cfg.get("docking", {}).get("box_padding", 5.0)
        self._fpocket = self._find_fpocket()

    def _find_fpocket(self) -> Optional[str]:
        """Detect fpocket binary in PATH (cross-platform)."""
        for binary in ["fpocket", "fpocket3"]:
            found = shutil.which(binary)
            if found:
                logger.info(f"fpocket binary: {found}")
                return found

        # Windows explicit path check
        win_paths = [
            r"C:\fpocket\fpocket.exe",
            r"C:\Program Files\fpocket\fpocket.exe"
        ]
        for wp in win_paths:
            if Path(wp).exists():
                return wp

        logger.warning(
            "fpocket not found in PATH. "
            "Install from: https://github.com/Discngine/fpocket  "
            "Falling back to manual pocket center estimation."
        )
        return None

    # ─── Run fpocket ──────────────────────────────────────────────────────────
    def run_fpocket(self, pdb_path: Path) -> Optional[Path]:
        """
        Run fpocket on a cleaned protein PDB file.

        Command:
            fpocket -f <protein.pdb> -o <output_dir>
                   --min_alpha_size 3.0   # min α-sphere radius
                   --max_alpha_size 6.0   # max α-sphere radius
                   --min_spheres_per_pocket 35
                   --druggability_model    # activate DS scoring

        Output directory structure:
            <stem>_out/
              pockets/pocket1_atm.pdb   ← atoms lining pocket 1
              pockets/pocket1_vert.pdb  ← α-sphere cloud
              <stem>_pocket.pqr         ← all pockets PQR
              <stem>_info.txt           ← tabulated pocket properties

        Returns:
            Path to fpocket output directory
        """
        out_dir = self.out / f"{pdb_path.stem}_out"
        info_file = out_dir / f"{pdb_path.stem}_info.txt"

        if info_file.exists():
            logger.debug(f"fpocket already run for {pdb_path.stem}")
            return out_dir

        cmd = [
            self._fpocket,
            "-f", str(pdb_path),
            "-o", str(out_dir)
        ]
        logger.info(f"Running fpocket: {pdb_path.name}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            logger.error(f"fpocket failed: {result.stderr[:300]}")
            return None

        logger.success(f"fpocket complete: {out_dir.name}")
        return out_dir

    # ─── Parse fpocket Output ─────────────────────────────────────────────────
    def parse_fpocket_output(self, out_dir: Path, pdb_stem: str) -> List[Dict]:
        """
        Parse fpocket _info.txt for pocket properties.

        _info.txt format (whitespace-delimited, pocket-by-pocket):
            Pocket 1 :
              Score :                  0.752
              Druggability Score :     0.812
              Number of V. Vertices :  142
              Mean local hydrophobic density : 5.23
              Mean alpha sphere radius :       3.81
              Mean alp. sph. solvent acc. :    0.43
              Apolar alpha sphere proportion : 0.61
              Hydrophobicity score :           28.3
              Polarity score:                  9
              Volume score :                   3.21
              Real volume :                    423.6
              Charge score :                   3
              Flex:                            0.0264
              Proportion of polar atoms:       0.38
              Alpha sphere density :           3.14
              Cent. of mass x:                 12.451
              Cent. of mass y:                 -5.723
              Cent. of mass z:                 21.044
        """
        info_file = out_dir / f"{pdb_stem}_info.txt"
        if not info_file.exists():
            logger.warning(f"fpocket info file not found: {info_file}")
            return []

        content = info_file.read_text()
        pockets = []
        current_pocket = {}
        pocket_idx = 0

        for line in content.splitlines():
            line = line.strip()
            if line.startswith("Pocket ") and line.endswith(":"):
                if current_pocket:
                    pockets.append(current_pocket)
                pocket_idx += 1
                current_pocket = {"pocket_id": pocket_idx}

            elif ":" in line:
                key, _, val = line.partition(":")
                key = key.strip().lower().replace(" ", "_").replace(".", "")
                val = val.strip()
                try:
                    current_pocket[key] = float(val)
                except ValueError:
                    current_pocket[key] = val

        if current_pocket:
            pockets.append(current_pocket)

        # Standardize key names
        standardized = []
        for p in pockets:
            sp = {
                "pocket_id":          p.get("pocket_id", 0),
                "score":              p.get("score", 0.0),
                "druggability_score": p.get("druggability_score", 0.0),
                "volume":             p.get("real_volume", 0.0),
                "n_alpha_spheres":    int(p.get("number_of_v_vertices", 0)),
                "hydrophobicity":     p.get("hydrophobicity_score", 0.0),
                "polarity":           p.get("polarity_score:", 0.0),
                "center_x":           p.get("cent_of_mass_x", 0.0),
                "center_y":           p.get("cent_of_mass_y", 0.0),
                "center_z":           p.get("cent_of_mass_z", 0.0),
            }
            standardized.append(sp)

        # Sort by druggability score descending
        standardized.sort(key=lambda x: x["druggability_score"], reverse=True)
        return standardized

    # ─── Compute Docking Box ─────────────────────────────────────────────────
    def compute_docking_box(self, pocket: Dict,
                            pdb_path: Path) -> Dict[str, float]:
        """
        Compute AutoDock Vina search box parameters from pocket centroid.

        Box definition:
          center_x/y/z: pocket centroid coordinates (Angstroms)
          size_x/y/z:   box edge lengths

        Box size estimation:
          Volume = size_x × size_y × size_z
          Approximate cubic box: edge = cbrt(volume) + 2 × padding

        For asymmetric pockets, collect all α-sphere coordinates from
        the pocket PDB file and compute extent (max - min) per axis.
        """
        cx = pocket["center_x"]
        cy = pocket["center_y"]
        cz = pocket["center_z"]

        # Estimate box size from pocket volume
        volume = max(pocket["volume"], 100.0)   # minimum 100 Å³
        edge   = (volume ** (1/3)) + 2 * self.padding

        # Cap at 30 Å (Vina limit for tractable search space)
        size = min(edge, 30.0)

        return {
            "center_x": round(cx, 3),
            "center_y": round(cy, 3),
            "center_z": round(cz, 3),
            "size_x":   round(size, 1),
            "size_y":   round(size, 1),
            "size_z":   round(size, 1),
        }

    # ─── Fallback: Known Binding Site Centroid ────────────────────────────────
    def _fallback_pocket_center(self, pdb_path: Path) -> Dict:
        """
        When fpocket is unavailable, estimate pocket center from PDB REMARK
        records or active/binding site SITE records.

        SITE record format (PDB):
            SITE     1 AC1  3 HIS A  57  ASP A 102  SER A 195

        Falls back to protein geometric center as last resort.
        """
        logger.info(f"Fallback pocket detection for {pdb_path.name}")
        content = pdb_path.read_text()

        # Try to extract SITE record residues
        site_residues = set()
        for line in content.splitlines():
            if line.startswith("SITE"):
                # Parse residue numbers: cols 18-26, 28-36, 38-46
                for start in [18, 28, 38, 48]:
                    if len(line) > start + 8:
                        res_nr = line[start+5:start+9].strip()
                        if res_nr.isdigit():
                            site_residues.add(int(res_nr))

        # Collect CA coordinates of site residues (or all if none found)
        ca_coords = []
        for line in content.splitlines():
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "CA":
                continue
            res_nr = line[22:26].strip()
            if site_residues and (not res_nr.isdigit() or int(res_nr) not in site_residues):
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                ca_coords.append((x, y, z))
            except ValueError:
                continue

        if not ca_coords:
            return {}

        cx = sum(c[0] for c in ca_coords) / len(ca_coords)
        cy = sum(c[1] for c in ca_coords) / len(ca_coords)
        cz = sum(c[2] for c in ca_coords) / len(ca_coords)

        return {
            "pocket_id": 1,
            "druggability_score": 0.5,
            "volume": 400.0,
            "center_x": round(cx, 3),
            "center_y": round(cy, 3),
            "center_z": round(cz, 3),
            "n_alpha_spheres": 0,
            "method": "fallback_centroid"
        }

    # ─── Detect Pockets for Single Protein ───────────────────────────────────
    def detect(self, uid: str, pdb_path: Path) -> List[Dict]:
        """
        Run pocket detection for a single protein.
        Returns list of pocket dictionaries, sorted by druggability score.
        """
        pdb_path = Path(pdb_path)

        if self._fpocket:
            out_dir = self.run_fpocket(pdb_path)
            if out_dir and out_dir.exists():
                pockets = self.parse_fpocket_output(out_dir, pdb_path.stem)
                if pockets:
                    # Add docking box geometry
                    for p in pockets:
                        p["docking_box"] = self.compute_docking_box(p, pdb_path)

                    # Save pocket data
                    pocket_file = self.out / f"{uid}_pockets.json"
                    with open(pocket_file, "w") as f:
                        json.dump(pockets, f, indent=2)

                    logger.success(
                        f"Pockets detected [{uid}]: {len(pockets)} total | "
                        f"top DS={pockets[0]['druggability_score']:.3f} | "
                        f"vol={pockets[0]['volume']:.0f} Å³"
                    )
                    return pockets

        # Fallback
        fallback = self._fallback_pocket_center(pdb_path)
        if fallback:
            fallback["docking_box"] = self.compute_docking_box(fallback, pdb_path)
            return [fallback]

        return []

    def detect_all(self, structure_paths: Dict[str, str]) -> Dict[str, List[Dict]]:
        """Detect pockets for all proteins. Returns dict uid → pockets."""
        pocket_data = {}
        for uid, pdb_path in structure_paths.items():
            if pdb_path and Path(pdb_path).exists():
                pocket_data[uid] = self.detect(uid, Path(pdb_path))
            else:
                logger.warning(f"No structure for {uid} — skipping pocket detection")
                pocket_data[uid] = []
        return pocket_data
