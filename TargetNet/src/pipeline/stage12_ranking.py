"""
Stage 12 — Multi-Score Ranking + Visualization
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Combines all scoring modalities into a unified ranking using:

1. Z-score Normalization per score type (prevents scale dominance):
   z = (x - μ) / σ

2. Weighted Linear Combination (configurable in config.yaml):
   final_score = w1 × z_dock + w2 × z_gnn + w3 × z_admet + w4 × z_sim

3. Pareto Front Optimization (multi-objective):
   Identifies compounds that are non-dominated in:
   (docking_score, gnn_pki, admet_score) space
   These form the "efficient frontier" of drug candidates

4. TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution):
   - Normalize decision matrix
   - Identify ideal positive solution A+ (best on all criteria)
   - Identify ideal negative solution A- (worst on all criteria)
   - Compute separation distances:
     S_i+ = sqrt(Σ w_j² (v_ij - v_j+)²)
     S_i- = sqrt(Σ w_j² (v_ij - v_j-)²)
   - Relative closeness: C_i = S_i- / (S_i+ + S_i-)
   - Sort by C_i descending (1.0 = matches ideal, 0.0 = worst)

Output:
  - Final ranked DataFrame with all scores
  - Pareto front compounds flagged
  - CSV, JSON, HTML report

References:
  - Hwang & Yoon (1981) — TOPSIS. Lecture Notes in Economics.
  - Srinivas & Deb (1994) — NSGA (Pareto front). IEEE Transactions.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger


class MultiScoreRanker:
    """
    Integrates docking, GNN, and ADMET scores into a final ranked list.
    """

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg     = cfg
        self.out     = output_dir / "reports"
        self.out.mkdir(parents=True, exist_ok=True)
        self.weights = cfg.get("ranking", {
            "docking_weight":    0.35,
            "gnn_weight":        0.30,
            "admet_weight":      0.20,
            "similarity_weight": 0.15
        })

    # ─── Z-Score Normalization ────────────────────────────────────────────────
    def zscore_normalize(self, values: np.ndarray,
                          higher_better: bool = True) -> np.ndarray:
        """
        Z-score normalize array; optionally invert for 'lower is better' metrics.
        NaN values are replaced with the mean (0 after normalization).
        """
        if len(values) == 0:
            return values
        values = np.array(values, dtype=float)
        nan_mask = np.isnan(values)
        if nan_mask.all():
            return np.zeros_like(values)

        values[nan_mask] = np.nanmean(values)
        mu  = np.mean(values)
        std = np.std(values)
        if std == 0:
            return np.zeros_like(values)

        z = (values - mu) / std
        return z if higher_better else -z

    # ─── Pareto Front Detection ────────────────────────────────────────────────
    def pareto_front(self, df: pd.DataFrame,
                      objectives: List[str],
                      higher_better: List[bool]) -> pd.Series:
        """
        Identify Pareto-optimal (non-dominated) compounds.

        Dominance definition:
          Solution A dominates B if:
            - A is at least as good as B on ALL objectives, AND
            - A is strictly better than B on AT LEAST ONE objective

        Algorithm: O(N²) pairwise comparison (N typically < 1000 here)

        Args:
            df:           DataFrame with objective score columns
            objectives:   list of column names
            higher_better: bool list (True = higher score = better)

        Returns:
            Boolean Series (True = Pareto-optimal)
        """
        n = len(df)
        if n == 0:
            return pd.Series([], dtype=bool)

        # Normalize objectives: convert all to "higher is better"
        matrix = np.zeros((n, len(objectives)))
        for j, (col, hb) in enumerate(zip(objectives, higher_better)):
            vals = df[col].fillna(df[col].median()).values.astype(float)
            matrix[:, j] = vals if hb else -vals

        is_pareto = np.ones(n, dtype=bool)
        for i in range(n):
            if not is_pareto[i]:
                continue
            for j in range(n):
                if i == j or not is_pareto[j]:
                    continue
                # Check if j dominates i
                if np.all(matrix[j] >= matrix[i]) and np.any(matrix[j] > matrix[i]):
                    is_pareto[i] = False
                    break

        return pd.Series(is_pareto, index=df.index)

    # ─── TOPSIS Ranking ───────────────────────────────────────────────────────
    def topsis_rank(self, df: pd.DataFrame,
                     criteria: List[str],
                     weights: List[float],
                     higher_better: List[bool]) -> np.ndarray:
        """
        TOPSIS multi-criteria decision analysis.

        Steps:
          1. Build normalized decision matrix:
             r_ij = x_ij / sqrt(Σ_k x_kj²)
          2. Weighted normalized matrix:
             v_ij = w_j × r_ij
          3. Ideal solutions:
             A+_j = max(v_ij) if higher_better, else min(v_ij)
             A-_j = min(v_ij) if higher_better, else max(v_ij)
          4. Euclidean separation distances:
             S_i+ = sqrt(Σ_j (v_ij - A+_j)²)
             S_i- = sqrt(Σ_j (v_ij - A-_j)²)
          5. Relative closeness:
             C_i = S_i- / (S_i+ + S_i-)
          6. Rank by C_i descending

        Returns:
            TOPSIS closeness scores array [n_compounds]
        """
        if df.empty or not criteria:
            return np.array([])

        data = df[criteria].fillna(0).values.astype(float)
        n, m = data.shape

        # Ensure weights sum to 1
        w = np.array(weights)
        w = w / w.sum()

        # Step 1: Normalized decision matrix
        col_norms = np.sqrt((data ** 2).sum(axis=0))
        col_norms[col_norms == 0] = 1.0
        r = data / col_norms

        # Step 2: Weighted normalized matrix
        v = r * w

        # Step 3: Ideal/anti-ideal solutions
        A_pos = np.where(higher_better, v.max(axis=0), v.min(axis=0))
        A_neg = np.where(higher_better, v.min(axis=0), v.max(axis=0))

        # Step 4: Separation distances
        S_pos = np.sqrt(((v - A_pos) ** 2).sum(axis=1))
        S_neg = np.sqrt(((v - A_neg) ** 2).sum(axis=1))

        # Step 5: Relative closeness
        denom = S_pos + S_neg
        denom[denom == 0] = 1e-9
        C = S_neg / denom

        return C

    # ─── Main Ranking Function ────────────────────────────────────────────────
    def rank(self, docking_results: Dict[str, List[Dict]],
             gnn_scores: Dict[str, List[Dict]],
             admet_df: pd.DataFrame,
             compound_df: pd.DataFrame,
             top_k: int = 10) -> pd.DataFrame:
        """
        Integrate all scoring modalities and return ranked compound list.

        Scoring pipeline:
          1. Flatten docking results → one row per (compound, target) pair
          2. Merge with GNN pKi scores
          3. Merge with ADMET properties
          4. Merge with molecular properties (QED, SA, Fsp3)
          5. Z-score normalize each score dimension
          6. Weight and sum → weighted_final_score
          7. Apply TOPSIS for multi-criteria closeness score
          8. Flag Pareto-optimal compounds
          9. Return top-K by TOPSIS closeness

        Returns:
            Ranked DataFrame with all scores and metadata
        """
        # ─── Step 1: Flatten docking results ─────────────────────────────────
        dock_rows = []
        for uid, results in docking_results.items():
            gnn_list = gnn_scores.get(uid, results)
            # Build lookup: compound_id → gnn_pki for this target
            gnn_lookup = {r.get("compound_id"): r.get("gnn_pki", 5.0)
                          for r in gnn_list}
            for r in results:
                cid = r.get("compound_id", "")
                dock_rows.append({
                    "compound_id":   cid,
                    "target":        uid,
                    "docking_score": r.get("best_affinity", 0.0),
                    "n_poses":       r.get("n_poses", 0),
                    "pocket_id":     r.get("pocket_id", 1),
                    "gnn_pki":       gnn_lookup.get(cid, 5.0),
                    "pose_pdbqt":    r.get("pose_pdbqt", "")
                })

        if not dock_rows:
            logger.error("No docking results to rank!")
            return pd.DataFrame()

        dock_df = pd.DataFrame(dock_rows)

        # ─── Step 2: Aggregate per compound (best across targets) ─────────────
        agg = dock_df.groupby("compound_id").agg(
            docking_score=("docking_score", "min"),   # most negative = best
            gnn_pki=      ("gnn_pki",       "max"),   # highest pKi = best
            n_targets=    ("target",         "nunique"),
            targets=      ("target",         lambda x: "|".join(x.unique())),
            pose_pdbqt=   ("pose_pdbqt",    "first")
        ).reset_index()

        # ─── Step 3: Merge ADMET ──────────────────────────────────────────────
        if not admet_df.empty and "compound_id" in admet_df.columns:
            agg_admet = admet_df[["compound_id","admet_score","admet_pass",
                                   "herg_pic50","ames_prob","caco2_logp",
                                   "logs_esol"]].drop_duplicates("compound_id")
            merged = pd.merge(agg, agg_admet, on="compound_id", how="left")
        else:
            merged = agg.copy()
            merged["admet_score"] = 0.5
            merged["admet_pass"]  = True

        # ─── Step 4: Merge molecular properties ──────────────────────────────
        if not compound_df.empty:
            prop_cols = ["compound_id","smiles","qed","sa_score","fsp3",
                         "mw","logp","hbd","hba","tpsa","source"]
            prop_cols = [c for c in prop_cols if c in compound_df.columns]
            props = compound_df[prop_cols].drop_duplicates("compound_id")
            merged = pd.merge(merged, props, on="compound_id", how="left")

        # Filter ADMET failures
        if "admet_pass" in merged.columns:
            before = len(merged)
            merged = merged[merged["admet_pass"].fillna(True)]
            logger.info(f"ADMET filter: {before} → {len(merged)} compounds")

        if merged.empty:
            logger.error("No compounds passed ADMET filters!")
            return pd.DataFrame()

        # ─── Step 5: Z-score normalization ───────────────────────────────────
        # Docking: lower = stronger binding → negate for z-score (higher zscore = better)
        merged["z_dock"]  = self.zscore_normalize(
            merged["docking_score"].values, higher_better=False
        )
        merged["z_gnn"]   = self.zscore_normalize(
            merged["gnn_pki"].fillna(5.0).values, higher_better=True
        )
        merged["z_admet"] = self.zscore_normalize(
            merged["admet_score"].fillna(0.5).values, higher_better=True
        )
        # Multi-target score: compounds active on more targets score higher
        merged["z_multi"] = self.zscore_normalize(
            merged.get("n_targets", pd.Series([1]*len(merged))).values,
            higher_better=True
        )

        # ─── Step 6: Weighted linear combination ──────────────────────────────
        w_dock  = self.weights.get("docking_weight", 0.35)
        w_gnn   = self.weights.get("gnn_weight",     0.30)
        w_admet = self.weights.get("admet_weight",   0.20)
        w_multi = self.weights.get("similarity_weight", 0.15)

        merged["weighted_score"] = (
            w_dock  * merged["z_dock"]  +
            w_gnn   * merged["z_gnn"]   +
            w_admet * merged["z_admet"] +
            w_multi * merged["z_multi"]
        ).round(4)

        # ─── Step 7: TOPSIS ranking ───────────────────────────────────────────
        topsis_c = self.topsis_rank(
            merged,
            criteria      = ["docking_score", "gnn_pki", "admet_score"],
            weights        = [w_dock, w_gnn, w_admet],
            higher_better  = [False, True, True]
        )
        merged["topsis_score"] = topsis_c.round(4)

        # ─── Step 8: Pareto front ─────────────────────────────────────────────
        pareto_cols = ["docking_score", "gnn_pki", "admet_score"]
        pareto_hb   = [False, True, True]
        available_pareto = [c for c in pareto_cols if c in merged.columns]
        if len(available_pareto) >= 2:
            merged["pareto_optimal"] = self.pareto_front(
                merged, available_pareto,
                [pareto_hb[pareto_cols.index(c)] for c in available_pareto]
            )
        else:
            merged["pareto_optimal"] = False

        # ─── Step 9: Final sort + top-K ──────────────────────────────────────
        merged = merged.sort_values("topsis_score", ascending=False)
        top_k_df = merged.head(top_k).copy()

        # Add rank column
        top_k_df.insert(0, "rank", range(1, len(top_k_df) + 1))

        # Round numeric columns
        numeric_cols = ["docking_score", "gnn_pki", "admet_score",
                        "topsis_score", "weighted_score", "qed", "sa_score"]
        for col in numeric_cols:
            if col in top_k_df.columns:
                top_k_df[col] = pd.to_numeric(top_k_df[col], errors="coerce").round(4)

        # Save outputs
        top_k_df.to_csv(self.out / "final_ranking.csv", index=False)
        top_k_df.to_json(self.out / "final_ranking.json",
                         orient="records", indent=2)

        logger.success(
            f"Final ranking complete — Top {top_k} candidates:\n"
            f"  Best docking: {top_k_df['docking_score'].min():.2f} kcal/mol\n"
            f"  Best GNN pKi: {top_k_df['gnn_pki'].max():.2f}\n"
            f"  Pareto-optimal: {top_k_df['pareto_optimal'].sum()}"
        )

        return top_k_df
