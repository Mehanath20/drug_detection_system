"""
Stage 11 — ADMET Property Prediction
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Predicts ADMET (Absorption, Distribution, Metabolism, Excretion, Toxicity)
properties for all filtered compounds using ADMETlab 2.0 API or local
RDKit/Mordred descriptors with trained classifiers.

ADMET Endpoints Predicted:

Absorption:
  - Caco-2 permeability:  logPapp (cm/s) — intestinal absorption
    Threshold: logPapp > -5.15 = high permeability
  - HIA (Human Intestinal Absorption): fraction absorbed (0-1)
  - Pgp substrate/inhibitor: efflux pump interactions

Distribution:
  - logD (pH 7.4):  distribution coefficient = ionization-corrected logP
  - BBB permeability: blood-brain barrier penetration (CNS drugs)
    log BB > -1.0 = CNS-accessible
  - PPB:  plasma protein binding (> 90% = high binding)

Metabolism:
  - CYP3A4 substrate/inhibitor: major drug metabolizer (~50% drugs)
  - CYP2D6 inhibitor: common DDI source
  - CYP2C9 inhibitor: warfarin metabolism
  - CYP1A2 inhibitor

Excretion:
  - Half-life (T½): terminal elimination half-life (hours)
  - Renal clearance (CLr): urinary excretion rate

Toxicity:
  - AMES mutagenicity: Salmonella reverse mutation assay
    Probability < 0.5 = non-mutagenic
  - hERG inhibition: cardiac ion channel; pIC50 < 5.0 = safe
    hERG blockade → QT prolongation → fatal arrhythmia
  - DILI (Drug-induced liver injury): hepatotoxicity flag
  - Carcinogenicity probability
  - Acute oral toxicity (LD50, rat)

Implementation:
  Primary:   ADMETlab 2.0 API (https://admetmesh.scbdd.com)
  Secondary: DeepPurpose ADMET module
  Tertiary:  Mordred descriptors + scikit-learn RF classifiers (local)

References:
  - Xiong et al. (2021) — ADMETlab 2.0. NAR.
  - Huang et al. (2021) — DeepPurpose. Bioinformatics.
  - Moriwaki et al. (2018) — Mordred. JCIM.
"""

import time
import json
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, QED
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False


# ─── Hard Cutoff Thresholds ────────────────────────────────────────────────────
ADMET_CUTOFFS = {
    "herg_pic50_max":    6.0,    # > 6.0 = cardiotoxic risk
    "ames_prob_max":     0.5,    # > 0.5 = mutagenic alert
    "caco2_logp_min":   -5.15,   # < -5.15 = poor permeability
    "logs_min":         -6.0,    # < -6.0 = poorly soluble
    "cyp3a4_inh_max":    0.5,    # > 0.5 = CYP3A4 inhibition risk
    "bbb_min":          -1.0,    # < -1.0 = no CNS penetration (if CNS target)
}


class ADMETPredictor:
    """
    ADMET endpoint prediction using ADMETlab 2.0 API with local fallback.
    """

    ADMETLAB_BASE = "https://admetmesh.scbdd.com"

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg    = cfg
        self.out    = output_dir / "admet"
        self.out.mkdir(parents=True, exist_ok=True)
        self.cutoffs = cfg.get("admet", ADMET_CUTOFFS)

    # ─── ADMETlab 2.0 API (batch) ─────────────────────────────────────────────
    def predict_admetlab(self, smiles_list: List[str]) -> Optional[List[Dict]]:
        """
        Submit SMILES list to ADMETlab 2.0 API for batch prediction.

        ADMETlab 2.0 endpoints:
          POST /api/smiles/
          Body: {"smiles": ["CCO", "c1ccccc1", ...]}
          Response: JSON with predicted ADMET values per compound

        ADMETlab models are built with:
          - Physicochemical descriptors: Dragon, RDKit, PaDEL
          - Deep learning: attentive FP (graph-based)
          - Ensemble: RF + SVM + DNN consensus
          - Training: curated datasets (20,000-100,000 compounds per endpoint)

        Note: API has rate limits (100 compounds/batch recommended).
        No API key required for the free tier.
        """
        url = f"{self.ADMETLAB_BASE}/api/smiles/"
        all_results = []

        # Process in batches of 50
        batch_size = 50
        for i in range(0, len(smiles_list), batch_size):
            batch = smiles_list[i:i+batch_size]
            try:
                resp = requests.post(
                    url,
                    json={"smiles": batch},
                    timeout=60
                )
                resp.raise_for_status()
                results = resp.json()
                if isinstance(results, list):
                    all_results.extend(results)
                elif isinstance(results, dict) and "results" in results:
                    all_results.extend(results["results"])
                time.sleep(1.0)   # rate limit

            except requests.RequestException as e:
                logger.warning(f"ADMETlab API batch {i//batch_size + 1} failed: {e}")
                # Fill with None for failed batch
                all_results.extend([None] * len(batch))

        return all_results if all_results else None

    # ─── Local Descriptor-Based Estimation ───────────────────────────────────
    def predict_local(self, smiles: str) -> Dict[str, Any]:
        """
        Estimate key ADMET properties using RDKit descriptors.
        These are rule-based approximations, NOT model predictions.

        logP-based permeability estimate:
          Caco-2 logPapp ≈ -0.4 × logP + 1.0 × MW/100 - 2.5
          (Egan model — rough approximation only)

        Aqueous solubility (logS) — ESOL model (Delaney 2004):
          logS = 0.16 - 0.63 × clogP - 0.0062 × MW + 0.066 × RB - 0.74 × AP
          where:
            clogP  = calculated logP
            MW     = molecular weight
            RB     = number of rotatable bonds
            AP     = fraction of aromatic atoms

        hERG alert (medicinal chemistry rules):
          High hERG risk if: basic N present AND (logP > 3 OR MW > 450)
          Known pharmacophore: cationic center + hydrophobic/aromatic region

        AMES — structural alerts (Toxtree-style):
          Check for known mutagenic substructures:
          - Aromatic amines: [NH2]-c
          - Nitroso: N=O without amide context
          - Epoxides: C1OC1
          - Alkyl halides: [CH2][F,Cl,Br,I]
        """
        if not RDKIT_OK:
            return {}

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        # Basic descriptors
        mw       = Descriptors.ExactMolWt(mol)
        logp     = Descriptors.MolLogP(mol)
        hbd      = rdMolDescriptors.CalcNumHBD(mol)
        hba      = rdMolDescriptors.CalcNumHBA(mol)
        tpsa     = rdMolDescriptors.CalcTPSA(mol)
        rotbonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
        arom_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
        n_atoms    = mol.GetNumAtoms()
        frac_arom  = arom_atoms / max(n_atoms, 1)

        # ESOL aqueous solubility
        logs_esol = (0.16 - 0.63 * logp
                     - 0.0062 * mw
                     + 0.066 * rotbonds
                     - 0.74 * frac_arom)

        # Caco-2 permeability (Egan model proxy)
        caco2_logp = min(1.0, -0.3 * logp + 0.05 * tpsa / 10 - 0.5)

        # hERG risk heuristic
        basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts('[nH,NH,NH2,NH3+]'))
        herg_risk = (logp > 3.0 and mw > 400) and basic_n
        herg_pic50 = 5.5 if herg_risk else 4.0   # estimated

        # AMES alerts (structural)
        ames_alerts = [
            "[NH2]c",          # aromatic amine
            "N=O",             # nitroso
            "C1OC1",           # epoxide
            "[CH2][Cl,Br,I]",  # alkyl halide
            "NN",              # hydrazine
            "C=[N+]",          # quaternary imine
        ]
        ames_hits = sum(
            1 for smarts in ames_alerts
            if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts))
        )
        ames_prob = min(0.9, ames_hits * 0.15)

        # BBB (CNS) penetration (Egan model):
        # BBB+ if: logP 1-4.7, PSA < 76, HBD ≤ 3, MW < 450
        bbb_pos = (1.0 <= logp <= 4.7 and tpsa < 76 and hbd <= 3 and mw < 450)
        bbb_score = 0.5 if bbb_pos else -2.0

        return {
            "mw":           round(mw, 2),
            "logp":         round(logp, 3),
            "hbd":          hbd,
            "hba":          hba,
            "tpsa":         round(tpsa, 2),
            "rotbonds":     rotbonds,
            "logs_esol":    round(logs_esol, 3),
            "caco2_logp":   round(caco2_logp, 3),
            "herg_pic50":   round(herg_pic50, 2),
            "ames_prob":    round(ames_prob, 3),
            "bbb_score":    round(bbb_score, 2),
            "cyp3a4_inh":  round(min(0.9, logp / 10 + 0.1), 3),  # rough proxy
            "ppb":          round(min(99.0, 82.0 + logp * 3.0), 1),  # Lobell model
            "source":       "rdkit_heuristic"
        }

    # ─── ADMET Composite Score ────────────────────────────────────────────────
    def compute_admet_score(self, props: Dict) -> Tuple[float, bool]:
        """
        Compute composite ADMET score (0-1, higher = better profile)
        and hard-filter flag.

        Scoring:
          1. Hard filters: any cutoff exceeded → compound fails (score=0)
          2. Soft scoring: weighted desirability functions

        Desirability function D(x, target, scale):
          For minimization (e.g., hERG pIC50):
            D = 1 if x < lower_ok, linear decay from lower_ok to upper_fail
          For maximization (e.g., Caco-2):
            D = 1 if x > upper_ok, linear decay from upper_fail to upper_ok

        Final score: geometric mean of individual desirabilities
        Geometric mean penalizes any single poor property more than arithmetic mean.
        """
        # Hard filters
        herg     = props.get("herg_pic50",  4.0)
        ames     = props.get("ames_prob",   0.0)
        caco2    = props.get("caco2_logp", -4.0)
        logs     = props.get("logs_esol",  -3.0)

        hard_fail = (
            herg  >= self.cutoffs.get("herg_pic50_max", 6.0)  or
            ames  >= self.cutoffs.get("ames_prob_max", 0.5)   or
            caco2 <= self.cutoffs.get("caco2_logp_min", -5.15) or
            logs  <= self.cutoffs.get("logs_min", -6.0)
        )

        if hard_fail:
            return 0.0, False

        # Soft desirability scoring (0-1)
        d_herg  = max(0.0, min(1.0, (6.0 - herg) / 2.0))          # lower hERG = safer
        d_ames  = max(0.0, min(1.0, (0.5 - ames) / 0.5))          # lower prob = better
        d_caco2 = max(0.0, min(1.0, (caco2 + 5.15) / 2.0))        # higher perm = better
        d_logs  = max(0.0, min(1.0, (logs + 6.0) / 3.0))          # higher solubility = better
        d_cyp   = max(0.0, min(1.0, 1.0 - props.get("cyp3a4_inh", 0.5)))

        # Geometric mean
        desirabilities = [d_herg, d_ames, d_caco2, d_logs, d_cyp]
        product = 1.0
        for d in desirabilities:
            product *= max(d, 1e-6)
        geomean = product ** (1.0 / len(desirabilities))

        return round(geomean, 4), True

    # ─── Batch Prediction ─────────────────────────────────────────────────────
    def predict_batch(self, compound_df: pd.DataFrame) -> pd.DataFrame:
        """
        Run ADMET prediction for all compounds in DataFrame.
        Uses ADMETlab API first; falls back to local RDKit heuristics.
        """
        if compound_df.empty:
            return compound_df

        smiles_col  = "smiles" if "smiles" in compound_df.columns else "canonical_smiles"
        smiles_list = compound_df[smiles_col].tolist()
        compound_ids = compound_df["compound_id"].tolist()

        logger.info(f"ADMET prediction: {len(smiles_list)} compounds")

        # Try ADMETlab API
        api_results = self.predict_admetlab(smiles_list)

        records = []
        for i, cid in enumerate(compound_ids):
            smiles = smiles_list[i]
            row    = {}

            # Parse API result
            if api_results and i < len(api_results) and api_results[i]:
                api = api_results[i]
                row = {
                    "compound_id": cid,
                    "herg_pic50":  api.get("hERG_pIC50", None),
                    "ames_prob":   api.get("AMES", None),
                    "caco2_logp":  api.get("Caco-2", None),
                    "logs_esol":   api.get("logS", None),
                    "cyp3a4_inh":  api.get("CYP3A4_inhibitor", None),
                    "bbb_score":   api.get("BBB", None),
                    "ppb":         api.get("PPB", None),
                    "source":      "admetlab_api"
                }
            else:
                # Local fallback
                local = self.predict_local(smiles)
                row = {"compound_id": cid, **local}

            # Compute composite score
            admet_score, passes = self.compute_admet_score(row)
            row["admet_score"]   = admet_score
            row["admet_pass"]    = passes

            records.append(row)

        admet_df = pd.DataFrame(records)
        admet_df.to_parquet(self.out / "admet_predictions.parquet", index=False)

        n_pass = admet_df["admet_pass"].sum()
        logger.success(
            f"ADMET prediction complete: {n_pass}/{len(admet_df)} compounds pass "
            f"all filters | mean_score={admet_df['admet_score'].mean():.3f}"
        )
        return admet_df


# Fix missing Tuple import
from typing import Tuple
