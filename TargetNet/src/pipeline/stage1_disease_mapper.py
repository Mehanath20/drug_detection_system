"""
Stage 1 — Disease → Multi-Target Mapping
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Maps a user-supplied disease name to a prioritized list of target proteins
using a multi-layer lookup strategy:

Priority 1: Local curated ontology (data/disease_ontology/disease_target_map.json)
Priority 2: OpenTargets GraphQL API (evidence-based target scoring)
Priority 3: DisGeNET REST API (gene-disease association database)

Each target is annotated with: UniProt accession, gene symbol, PDB template,
known activating mutations, STRING network ID, and disease pathway context.

Key References:
  - Buniello et al. (2019) — GWAS Catalog
  - Piñero et al. (2020) — DisGeNET v7.0
  - Ochoa et al. (2021) — OpenTargets Platform
"""

import json
import re
import requests
from pathlib import Path
from difflib import SequenceMatcher
from loguru import logger
from typing import List, Dict, Any


class DiseaseMapper:
    """
    Maps disease names to ranked target proteins using ontology + API fallback.
    """

    OPENTARGETS_GRAPHQL = "https://api.platform.opentargets.org/api/v4/graphql"
    DISGENET_BASE       = "https://www.disgenet.org/api"
    ONTOLOGY_PATH       = Path(__file__).resolve().parents[2] / "data" / "disease_ontology" / "disease_target_map.json"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ontology = self._load_ontology()

    # ─── Ontology Loading ─────────────────────────────────────────────────────
    def _load_ontology(self) -> dict:
        """Load and parse the curated disease-target JSON ontology."""
        with open(self.ONTOLOGY_PATH, encoding='utf-8') as f:
            content = f.read()

        # JSON has a leading comment string — strip if present
        if content.startswith('"""'):
            content = content.split('"""', 2)[-1].strip()

        return json.loads(content)

    # ─── Fuzzy Disease Name Matching ─────────────────────────────────────────
    def _fuzzy_match(self, disease: str) -> str | None:
        """
        Fuzzy-match the input disease name against ontology keys.
        Returns the best-matching key if similarity > 0.6, else None.
        """
        disease_lower = disease.lower().strip()

        # Direct match first (O(1))
        if disease_lower in self.ontology:
            return disease_lower

        # Substring containment
        for key in self.ontology:
            if disease_lower in key or key in disease_lower:
                return key

        # Levenshtein-based ratio matching
        best_key, best_score = None, 0.0
        for key in self.ontology:
            score = SequenceMatcher(None, disease_lower, key).ratio()
            if score > best_score:
                best_score, best_key = score, key

        if best_score >= 0.60:
            logger.info(f"Fuzzy match: '{disease}' → '{best_key}' (score={best_score:.2f})")
            return best_key

        logger.warning(f"No local ontology match for '{disease}' — falling back to OpenTargets API")
        return None

    # ─── Local Ontology Lookup ────────────────────────────────────────────────
    def _lookup_local(self, disease: str) -> List[Dict[str, Any]]:
        """Return target list from local curated ontology."""
        key = self._fuzzy_match(disease)
        if key:
            entry = self.ontology[key]
            targets = entry["targets"]
            logger.info(f"Local ontology: {len(targets)} targets | pathway: {entry['pathway']}")
            for t in targets:
                t["source"] = "local_ontology"
                t["pathway"] = entry["pathway"]
            return targets
        return []

    # ─── OpenTargets GraphQL Fallback ─────────────────────────────────────────
    def _query_opentargets(self, disease: str) -> List[Dict[str, Any]]:
        """
        Query OpenTargets GraphQL API for top-scored targets associated with disease.

        The API returns scored associations based on:
          - Genetic evidence (GWAS, rare variants)
          - Somatic mutations (COSMIC, TCGA)
          - Drug evidence (clinical trials)
          - Literature co-mention score
        """
        query = """
        query DiseaseTargets($dname: String!, $size: Int!) {
          search(queryString: $dname, entityNames: ["disease"]) {
            hits {
              id
              name
              object {
                ... on Disease {
                  id
                  name
                  associatedTargets(page: {index: 0, size: $size}) {
                    rows {
                      score
                      target {
                        id
                        approvedSymbol
                        approvedName
                        biotype
                      }
                    }
                  }
                }
              }
            }
          }
        }
        """
        variables = {"dname": disease, "size": 10}
        try:
            response = requests.post(
                self.OPENTARGETS_GRAPHQL,
                json={"query": query, "variables": variables},
                timeout=15
            )
            response.raise_for_status()
            data = response.json()

            targets = []
            hits = data.get("data", {}).get("search", {}).get("hits", [])
            if not hits:
                return []

            disease_obj = hits[0].get("object", {})
            rows = disease_obj.get("associatedTargets", {}).get("rows", [])

            for row in rows:
                target_info = row.get("target", {})
                targets.append({
                    "gene":        target_info.get("approvedSymbol", "UNKNOWN"),
                    "uniprot":     None,   # requires secondary lookup
                    "pdb":         None,
                    "mutation":    None,
                    "string_id":   None,
                    "description": target_info.get("approvedName", ""),
                    "ot_score":    row.get("score", 0.0),
                    "source":      "opentargets"
                })
            logger.info(f"OpenTargets returned {len(targets)} targets for '{disease}'")
            return targets

        except requests.RequestException as e:
            logger.warning(f"OpenTargets API failed: {e}")
            return []

    # ─── DisGeNET API Fallback ────────────────────────────────────────────────
    def _query_disgenet(self, disease: str) -> List[Dict[str, Any]]:
        """
        Query DisGeNET REST API as a fallback if OpenTargets yields no results.
        Note: The free DisGeNET API is unstable/rate-limited, hence low priority.
        """
        logger.info(f"Querying DisGeNET fallback for '{disease}'...")
        # First, search disease concepts to get UMLS CUI (Concept Unique Identifier)
        search_url = f"{self.DISGENET_BASE}/gda/disease/{disease}"
        try:
            # We bypass full DisGeNET authentication for the unauthenticated endpoints,
            # which might have tight limits. This is a best-effort fallback.
            params = {"format": "json"}
            resp = requests.get(search_url, params=params, timeout=10)
            if resp.status_code != 200:
                logger.warning(f"DisGeNET skipped (HTTP {resp.status_code})")
                return []
            
            data = resp.json()
            targets = []
            
            # Usually returns a list of dictionaries with gene symbols and scores
            for row in data[:10]:
                gene_symbol = row.get("gene_symbol")
                if gene_symbol:
                    targets.append({
                        "gene":        gene_symbol,
                        "uniprot":     None,
                        "pdb":         None,
                        "mutation":    None,
                        "string_id":   None,
                        "description": row.get("disease_name", disease),
                        "ot_score":    row.get("score", 0.0),
                        "source":      "disgenet"
                    })
            logger.info(f"DisGeNET returned {len(targets)} targets")
            return targets
        except Exception as e:
            logger.warning(f"DisGeNET API failed: {e}")
            return []

    # ─── UniProt Accession Enrichment ─────────────────────────────────────────
    def _enrich_with_uniprot(self, targets: List[Dict]) -> List[Dict]:
        """
        For targets missing UniProt accession, query UniProt search API
        using gene symbol + Homo sapiens taxonomy to resolve the accession.
        """
        UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
        enriched = []
        for t in targets:
            if t.get("uniprot"):
                enriched.append(t)
                continue
            gene = t.get("gene", "")
            params = {
                "query":  f"gene_exact:{gene} AND organism_id:9606 AND reviewed:true",
                "fields": "accession,gene_names,protein_name,sequence",
                "format": "json",
                "size":   1
            }
            try:
                resp = requests.get(UNIPROT_SEARCH, params=params, timeout=10)
                resp.raise_for_status()
                results = resp.json().get("results", [])
                if results:
                    t["uniprot"] = results[0]["primaryAccession"]
            except Exception as e:
                logger.debug(f"UniProt enrichment failed for {gene}: {e}")
            enriched.append(t)
        return enriched

    # ─── Target Prioritization (Hub Score) ───────────────────────────────────
    def _prioritize_targets(self, targets: List[Dict]) -> List[Dict]:
        """
        Score and rank targets using a heuristic prioritization model:

        Priority heuristics:
          - Known activating mutation          → +2.0 (directly actionable)
          - Known PDB structure available       → +1.5 (skip prediction step)
          - OpenTargets evidence score × 3      → up to +3.0
          - Kinase / protease (druggable class) → +1.0
          - "tumor suppressor" label            → -0.5 (harder to drug)

        Targets are returned sorted by descending priority score.
        """
        druggable_keywords = ["kinase", "protease", "receptor", "transferase",
                              "reductase", "phosphatase", "polymerase"]

        for t in targets:
            score = 0.0
            if t.get("mutation"):                          score += 2.0
            if t.get("pdb"):                               score += 1.5
            score += float(t.get("ot_score", 0.0)) * 3.0
            desc = (t.get("description") or "").lower()
            if any(kw in desc for kw in druggable_keywords): score += 1.0
            if "tumor suppressor" in desc:                 score -= 0.5
            t["priority_score"] = round(score, 3)

        targets.sort(key=lambda x: x["priority_score"], reverse=True)
        return targets

    # ─── Public API ───────────────────────────────────────────────────────────
    def map_disease(self, disease: str) -> List[Dict[str, Any]]:
        """
        Main public method: map disease name → ranked target list.

        Returns:
            List of target dictionaries, each with keys:
            gene, uniprot, pdb, mutation, string_id, description,
            pathway, source, priority_score
        """
        logger.info(f"Mapping disease: '{disease}'")

        # Layer 1: local curated ontology (fast cache)
        targets = self._lookup_local(disease)

        # Layer 2: OpenTargets API fallback
        if not targets:
            targets = self._query_opentargets(disease)
            targets = self._enrich_with_uniprot(targets)
            
        # Layer 3: DisGeNET Optional Fallback (if OpenTargets is empty or fails)
        if not targets:
            targets = self._query_disgenet(disease)
            targets = self._enrich_with_uniprot(targets)

        if not targets:
            raise ValueError(
                f"No targets found for disease '{disease}'. "
                "Check spelling or add entry to data/disease_ontology/disease_target_map.json"
            )

        # Layer 3: prioritization scoring
        targets = self._prioritize_targets(targets)

        # Summary log
        logger.info(f"Target ranking for '{disease}':")
        for i, t in enumerate(targets, 1):
            mut = f" [{t['mutation']}]" if t.get("mutation") else ""
            logger.info(f"  {i:2d}. {t['gene']}{mut} | UniProt={t.get('uniprot','?')} | "
                        f"score={t['priority_score']:.2f} | src={t.get('source','?')}")

        return targets
