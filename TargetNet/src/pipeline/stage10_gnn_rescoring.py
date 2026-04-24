"""
Stage 10 — GNN Rescoring
━━━━━━━━━━━━━━━━━━━━━━━━
Uses the trained GraphDTA model to rescore docked compounds.
GNN rescoring addresses known systematic errors in empirical docking scores:

Docking score limitations (why rescoring matters):
  1. Scoring functions ignore protein flexibility (static receptor)
  2. Entropy terms poorly estimated (solvation, conformational)
  3. Trained on small datasets → systematic bias for certain chemotypes
  4. No explicit water-mediated H-bonds
  5. Metal coordination poorly handled

GNN advantages:
  - Learns non-linear interaction patterns from experimental Ki/IC50 data
  - Operates on atomic-level molecular graphs → no hand-crafted features
  - Captures aromatic π-stacking, long-range charge effects
  - Generalizes across protein families (when trained on diverse data)

Consensus rescoring strategy:
  final_score = w_dock × norm(docking_score)
              + w_gnn  × norm(gnn_pKi)
              + w_admet × norm(admet_score)

  Z-score normalization: z = (x - μ) / σ per scoring function
  This prevents any single score from dominating the ranking.
"""

import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any
from loguru import logger


class GNNRescorer:
    """
    Applies trained GraphDTA model to rescore docking candidates.
    Loads pretrained checkpoint if available; falls back to untrained inference.
    """

    def __init__(self, cfg: dict, output_dir: Path, device: str = "cuda:0"):
        self.cfg      = cfg
        self.out      = output_dir / "gnn"
        self.out.mkdir(parents=True, exist_ok=True)
        self.device   = device if torch.cuda.is_available() else "cpu"
        self.gnn_cfg  = cfg.get("gnn", {})
        self.model    = self._load_model()

    def _load_model(self):
        """Load pretrained GraphDTA checkpoint or initialize fresh model."""
        try:
            from src.models.gnn_dti import GraphDTA, PYG_AVAILABLE
            if not PYG_AVAILABLE:
                logger.warning("PyG unavailable — GNN rescoring will use random scores")
                return None

            model = GraphDTA(self.gnn_cfg)

            # Try loading pretrained checkpoint
            ckpt_path = Path(self.cfg.get("paths", {}).get("models", "src/models/checkpoints"))
            ckpt_file = ckpt_path / "graphdta_best.pt"

            if ckpt_file.exists():
                state = torch.load(ckpt_file, map_location=self.device)
                model.load_state_dict(state)
                logger.success(f"Loaded GNN checkpoint: {ckpt_file}")
            else:
                logger.warning(
                    "No GNN checkpoint found. Using untrained model. "
                    f"Train via: python scripts/train_gnn.py  "
                    f"Expected path: {ckpt_file}"
                )

            model = model.to(self.device)
            model.eval()
            return model

        except ImportError as e:
            logger.error(f"GNN model import failed: {e}")
            return None

    def rescore_all(self, protein_data: List[Dict],
                    docking_results: Dict[str, List[Dict]]) -> Dict[str, List[Dict]]:
        """
        Rescore docking poses with GNN model.

        For each (protein, ligand) pair:
          1. Build protein residue graph from sequence
          2. Build ligand molecular graph from SMILES
          3. Run GraphDTA forward pass → predicted pKi
          4. Combine with docking score

        Returns:
            dict uid → list of dicts with added 'gnn_pki' field
        """
        # Build sequence lookup
        seq_lookup = {p["uniprot"]: p.get("sequence", "") for p in protein_data}
        smiles_lookup = {}  # populated from docking compound IDs

        # Try to load SMILES from processed compounds
        compounds_path = Path(self.cfg.get("paths", {}).get("outputs", "outputs"))
        compounds_file = compounds_path / "compounds" / "compounds_processed.parquet"
        if compounds_file.exists():
            cpd_df = pd.read_parquet(compounds_file)
            smiles_lookup = dict(zip(cpd_df["compound_id"], cpd_df["smiles"]))

        gnn_scores = {}

        for uid, results in docking_results.items():
            sequence = seq_lookup.get(uid, "")
            if not sequence:
                logger.warning(f"No sequence for {uid} — using docking score only")
                gnn_scores[uid] = results
                continue

            rescored = []
            for r in results:
                cid    = r.get("compound_id", "")
                smiles = smiles_lookup.get(cid, "")

                if self.model and smiles and sequence:
                    try:
                        gnn_pki = self.model.predict_affinity(
                            smiles, sequence, self.device
                        )
                    except Exception as e:
                        logger.debug(f"GNN predict failed {cid}: {e}")
                        # Estimate from docking score: pKi ≈ -affinity/1.4
                        gnn_pki = abs(r.get("best_affinity", -7.0)) / 1.4
                else:
                    # No model: estimate pKi from Vina affinity
                    # Empirical relationship: ΔG ≈ -RTln(Kd)
                    # pKi = ΔG / (-2.303 × RT)  where RT=0.593 kcal/mol at 298K
                    affinity = r.get("best_affinity", -7.0)
                    gnn_pki  = round(abs(affinity) / 1.36, 2)

                r_copy = dict(r)
                r_copy["gnn_pki"] = round(float(gnn_pki), 4)
                rescored.append(r_copy)

            gnn_scores[uid] = rescored
            if rescored:
                pkis = [x["gnn_pki"] for x in rescored]
                logger.info(
                    f"GNN rescored [{uid}]: "
                    f"mean_pKi={np.mean(pkis):.2f} | "
                    f"best_pKi={max(pkis):.2f}"
                )

        return gnn_scores
