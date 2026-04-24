"""
Advanced Feature 1 — Multi-Target Drug Design (Polypharmacology)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Identifies compounds with activity across multiple disease-relevant targets
(polypharmacology) as opposed to single-target selectivity.

Rationale:
  Many diseases (cancer, neurodegeneration) arise from dysregulated networks
  rather than a single protein. Multi-target drugs:
    - Overcome single-target resistance mechanisms
    - Produce synergistic therapeutic effects
    - Reduce pill burden (vs. combination therapy)
  Examples: imatinib (BCR-ABL + PDGFR + c-Kit), lapatinib (EGFR + HER2)

Methodology:
  1. Dock all compounds against all disease pathway targets
  2. For each compound, count targets with affinity < cutoff (e.g., -7.0 kcal/mol)
  3. Compute polypharmacology score: weighted count × mean affinity
  4. Identify compounds active on ≥ 2 targets (multi-target hits)
  5. Cross-reference with selectivity maps (spider plots per compound)

Advanced Feature 2 — PPI Network Analysis (STRING Integration)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Queries STRING database to build protein-protein interaction network
for the disease pathway. Identifies hub proteins (high betweenness centrality)
as priority targets.

NetworkX betweenness centrality:
  BC(v) = Σ_{s≠v≠t} σ_st(v) / σ_st
  where σ_st = number of shortest paths from s to t
        σ_st(v) = those paths passing through v

Hub proteins = target the most critical network nodes.
"""

import json
import requests
import networkx as nx
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger


class MultiTargetAnalyzer:
    """
    Multi-target drug design: polypharmacology scoring + PPI network analysis.
    """

    STRING_API    = "https://string-db.org/api"
    STRING_VERSION = "12.0"

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg     = cfg
        self.out     = output_dir / "multi_target"
        self.out.mkdir(parents=True, exist_ok=True)
        self.ppi_cfg = cfg.get("ppi", {})

    # ─── Polypharmacology Scoring ─────────────────────────────────────────────
    def polypharmacology_score(self,
                                docking_results: Dict[str, List[Dict]],
                                affinity_cutoff: float = -7.0) -> pd.DataFrame:
        """
        Compute polypharmacology (multi-target activity) scores.

        For each compound:
          - Count targets with best_affinity < affinity_cutoff
          - Compute mean affinity across active targets
          - Compute polypharmacology score (PP score):
              PP = n_active_targets × |mean_active_affinity|

        Compounds with PP > threshold are multi-target hits.

        Args:
            docking_results: dict uid → list of docking result dicts
            affinity_cutoff: kcal/mol threshold for "active" (-7.0 ~ IC50 1-10 µM)

        Returns:
            DataFrame: compound_id, n_active_targets, targets_list,
                       mean_affinity, pp_score, best_target
        """
        # Build compound → {target: best_affinity} map
        compound_target_map: Dict[str, Dict[str, float]] = {}

        for uid, results in docking_results.items():
            for r in results:
                cid      = r.get("compound_id", "")
                affinity = r.get("best_affinity", 0.0)
                compound_target_map.setdefault(cid, {})[uid] = affinity

        records = []
        for cid, target_affinities in compound_target_map.items():
            # Active targets: affinity below cutoff
            active = {t: a for t, a in target_affinities.items()
                      if a <= affinity_cutoff}

            if not active:
                continue

            mean_aff = np.mean(list(active.values()))
            pp_score = len(active) * abs(mean_aff)

            records.append({
                "compound_id":     cid,
                "n_active_targets": len(active),
                "active_targets":   "|".join(active.keys()),
                "all_targets":      "|".join(target_affinities.keys()),
                "mean_affinity":    round(float(mean_aff), 3),
                "best_affinity":    round(min(active.values()), 3),
                "pp_score":         round(float(pp_score), 3),
                "best_target":      min(active, key=active.get)
            })

        df = pd.DataFrame(records)
        if not df.empty:
            df = df.sort_values("pp_score", ascending=False)

        # Save
        df.to_csv(self.out / "polypharmacology_scores.csv", index=False)
        logger.success(
            f"Polypharmacology: {len(df)} multi-target compounds | "
            f"max PP={df['pp_score'].max():.2f} | "
            f"max targets hit={df['n_active_targets'].max()}"
            if not df.empty else "No multi-target compounds found"
        )
        return df

    # ─── STRING PPI Network ────────────────────────────────────────────────────
    def build_ppi_network(self, genes: List[str],
                           species: int = 9606) -> nx.Graph:
        """
        Build PPI network from STRING database for given gene list.

        STRING API:
          GET /api/json/network?
            identifiers=<genes>&
            species=9606&
            required_score=700&
            network_type=functional

        Confidence score (0-1000):
          Evidence channels combined via Bayesian:
            Co-expression, Text-mining, Database, Experimental,
            Gene Fusion, Neighborhood, Co-occurrence
          Score 700 = high confidence
          Score 900 = very high confidence

        Returns NetworkX undirected weighted graph.
        """
        cache_path = self.out / f"ppi_network_{species}.json"
        if cache_path.exists():
            with open(cache_path) as f:
                data = json.load(f)
            return self._json_to_graph(data)

        logger.info(f"Querying STRING for {len(genes)} genes")
        genes_str = "%0d".join(genes)

        # Step 1: Resolve identifiers
        res_url = f"{self.STRING_API}/json/get_string_ids"
        try:
            resp = requests.get(res_url, params={
                "identifiers": "\r".join(genes),
                "species":     species,
                "limit":       1
            }, timeout=15)
            resp.raise_for_status()

            # Step 2: Get network
            net_url = f"{self.STRING_API}/json/network"
            net_resp = requests.get(net_url, params={
                "identifiers":    "\r".join(genes),
                "species":        species,
                "required_score": self.ppi_cfg.get("confidence_threshold", 700),
                "network_type":   "functional"
            }, timeout=30)
            net_resp.raise_for_status()
            interactions = net_resp.json()

            with open(cache_path, "w") as f:
                json.dump(interactions, f)

            return self._json_to_graph(interactions)

        except Exception as e:
            logger.warning(f"STRING API failed: {e} — returning empty graph")
            return nx.Graph()

    def _json_to_graph(self, interactions: list) -> nx.Graph:
        """Build NetworkX graph from STRING JSON interactions."""
        G = nx.Graph()
        for link in interactions:
            a = link.get("preferredName_A", link.get("stringId_A", ""))
            b = link.get("preferredName_B", link.get("stringId_B", ""))
            score = link.get("score", 0) / 1000.0
            if a and b:
                G.add_edge(a, b, weight=score)
        return G

    # ─── Hub Protein Identification ───────────────────────────────────────────
    def identify_hub_proteins(self, G: nx.Graph, top_k: int = 10) -> pd.DataFrame:
        """
        Identify hub proteins in the PPI network using centrality metrics.

        Centrality measures:
          Degree centrality:
            C_D(v) = deg(v) / (n-1)
            Simple count of direct interactions

          Betweenness centrality:
            C_B(v) = Σ_{s≠v≠t} σ_st(v) / σ_st
            How often a node lies on the shortest path between other nodes
            Hub: high betweenness = information bottleneck = therapeutic target

          Closeness centrality:
            C_C(v) = (n-1) / Σ_j d(v,j)
            Inverse average distance to all other nodes

          Eigenvector centrality:
            C_E(v) ∝ Σ_{u ∈ N(v)} C_E(u)
            = importance weighted by neighbor importance (like PageRank)

        Drug discovery insight:
          High betweenness proteins are critical network hubs.
          Inhibiting hubs disrupts multiple disease pathways simultaneously.
          Risk: hub proteins may also be essential for normal physiology → toxicity
        """
        if G.number_of_nodes() == 0:
            return pd.DataFrame()

        degree_cent       = nx.degree_centrality(G)
        betweenness_cent  = nx.betweenness_centrality(G, weight="weight")
        closeness_cent    = nx.closeness_centrality(G)
        try:
            eigenvector_cent = nx.eigenvector_centrality(G, max_iter=1000, weight="weight")
        except Exception:
            eigenvector_cent = {n: 0.0 for n in G.nodes()}

        nodes = list(G.nodes())
        rows  = []
        for node in nodes:
            rows.append({
                "gene":               node,
                "degree":             G.degree(node),
                "degree_centrality":  round(degree_cent.get(node, 0), 4),
                "betweenness":        round(betweenness_cent.get(node, 0), 4),
                "closeness":          round(closeness_cent.get(node, 0), 4),
                "eigenvector":        round(eigenvector_cent.get(node, 0), 4),
                "neighbors":          "|".join(sorted(G.neighbors(node)))
            })

        df = pd.DataFrame(rows)
        # Hub score: weighted average of all centralities
        df["hub_score"] = (
            0.35 * df["betweenness"] +
            0.25 * df["degree_centrality"] +
            0.25 * df["eigenvector"] +
            0.15 * df["closeness"]
        ).round(4)

        df = df.sort_values("hub_score", ascending=False)

        hub_path = self.out / "hub_proteins.csv"
        df.to_csv(hub_path, index=False)

        logger.success(
            f"PPI hub analysis: top hub = {df.iloc[0]['gene']} "
            f"(betweenness={df.iloc[0]['betweenness']:.4f})"
            if not df.empty else "No hubs found"
        )
        return df.head(top_k)

    # ─── Selectivity Map Generation ───────────────────────────────────────────
    def selectivity_radar_data(self,
                                compound_id: str,
                                docking_results: Dict[str, List[Dict]]) -> Dict:
        """
        Build spider/radar chart data for a compound's selectivity profile.

        Returns:
            Dict with target names and normalized affinity values (0-1 scale)
            for use in Plotly radar chart visualization.
        """
        target_affinities = {}
        for uid, results in docking_results.items():
            for r in results:
                if r.get("compound_id") == compound_id:
                    target_affinities[uid] = r.get("best_affinity", 0.0)
                    break

        if not target_affinities:
            return {}

        # Normalize to 0-1 (more negative = higher activity = closer to 1)
        affinities = list(target_affinities.values())
        min_a = min(affinities)
        max_a = max(affinities)
        span  = max(max_a - min_a, 0.01)

        normalized = {
            t: round((max_a - a) / span, 3)
            for t, a in target_affinities.items()
        }

        return {
            "compound_id":  compound_id,
            "targets":      list(normalized.keys()),
            "activity":     list(normalized.values()),
            "raw_affinity": target_affinities
        }
