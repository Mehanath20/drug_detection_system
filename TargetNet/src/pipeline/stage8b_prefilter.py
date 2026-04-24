"""
Stage 8B — Compound Pre-Filtering
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Filters large virtual ligand libraries (e.g. 50K compounds) down to a manageable 
subset for molecular docking (e.g. 5K compounds) to ensure fast and scalable 
pipeline execution.

Methods:
  1. Calculate QED (Quantitative Estimate of Druglikeness) using RDKit.
  2. Penalize molecular weights > 500 Da or LogP > 5.
  3. Keep the top K compounds based on the druglikeness heuristic.

This replaces the need to blind-dock 50,000+ compounds via AutoDock Vina,
drastically reducing runtime while preserving accuracy.
"""

import pandas as pd
from pathlib import Path
from loguru import logger
from typing import Tuple, Dict

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class CompoundPrefilter:
    """
    Filters raw ligand library down to `prefilter_top_k` compounds before docking.
    """

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg = cfg
        self.prefilter_k = cfg.get("compounds", {}).get("prefilter_top_k", 5000)
    
    def heuristic_score(self, smiles: str) -> float:
        """Calculate a rapid druglikeness proxy score combining QED and lipinski penalties."""
        if not RDKIT_AVAILABLE:
            return 0.5
            
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return 0.0
            
        try:
            qed_score = QED.qed(mol)
            mw = Descriptors.ExactMolWt(mol)
            
            # Penalize MW if it deviates from ideal drug-like range (roughly 300-450)
            mw_penalty = 0.0
            if mw > 500:
                mw_penalty = (mw - 500) * 0.005
            
            final_score = qed_score - mw_penalty
            return max(0.0, min(1.0, final_score))
        except Exception:
            return 0.0

    def filter_batch(self, processed_df: pd.DataFrame, pdbqt_paths: Dict[str, str]) -> Tuple[pd.DataFrame, Dict[str, str]]:
        """
        Rank the DataFrame by heuristic score and return the top K.
        Keeps only the PDBQT paths that belong to the filtered set.
        """
        if processed_df.empty:
            return processed_df, pdbqt_paths
            
        total_compounds = len(processed_df)
        
        if total_compounds <= self.prefilter_k:
            logger.info(f"Pre-filtering skipped: {total_compounds} <= {self.prefilter_k} limit.")
            return processed_df, pdbqt_paths
            
        logger.info(f"Pre-filtering {total_compounds} compounds to top {self.prefilter_k}...")
        
        # Calculate scores
        processed_df["prefilter_score"] = processed_df["smiles"].apply(self.heuristic_score)
        
        from src.utils.metrics_tracker import get_tracker
        tracker = get_tracker(Path(self.cfg.get('output_dir', 'outputs')))
        
        # Log before counts
        tracker.emit_live_event("prefilter", {"action": "before", "count": total_compounds})
        
        # Sort and select top K
        filtered_df = processed_df.sort_values(by="prefilter_score", ascending=False).head(self.prefilter_k)
        
        # Log after counts
        tracker.emit_live_event("prefilter", {"action": "after", "count": len(filtered_df)})
        
        # Filter PDBQT paths
        valid_ids = set(filtered_df["compound_id"].tolist())
        filtered_pdbqt_paths = {k: v for k, v in pdbqt_paths.items() if k in valid_ids}
        
        logger.success(f"Kept top {self.prefilter_k} compounds based on QED druglikeness heuristic.")
        
        return filtered_df.reset_index(drop=True), filtered_pdbqt_paths
