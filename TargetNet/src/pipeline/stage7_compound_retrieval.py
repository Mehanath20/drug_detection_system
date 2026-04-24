"""
Stage 7 — Compound Library Retrieval
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Retrieves compound libraries from multiple chemical databases:

1. ZINC20 (primary) — ~1.4 billion commercially available molecules
   - Subsets: drug-like, in-stock, lead-like, fragment-like, biogenic
   - REST API: tranches → SMILES in chunks
   - Filtering: Lipinski + Veber applied server-side

2. PubChem (secondary) — NIH chemical database
   - PUG-REST API for assay-based bioactive compound retrieval
   - Target-specific assay lookup via protein gene/UniProt

3. DrugBank (tertiary) — Approved drugs + experimental
   - XML download (DrugBank full database, requires registration)
   - Parser extracts SMILES, InChI, targets, approval status

4. ChEMBL (quaternary) — Bioactivity database
   - REST API for compounds tested against target of interest
   - Filters: pChEMBL value > 5.0 (IC50 < 10 µM)

Lipinski Rule of Five (applied programmatically):
  MW ≤ 500 Da
  logP ≤ 5
  HBD ≤ 5  (H-bond donors)
  HBA ≤ 10 (H-bond acceptors)
  Rotatable bonds ≤ 10 (Veber)
  TPSA ≤ 140 Å² (Veber)

References:
  - Irwin et al. (2020) — ZINC20. JCIM.
  - Kim et al. (2023) — PubChem 2023. NAR.
  - Wishart et al. (2022) — DrugBank 6.0. NAR.
  - Gaulton et al. (2017) — ChEMBL. NAR.
"""

import re
import json
import time
import requests
import urllib3
import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional, Any
from loguru import logger

# Suppress SSL warnings on Windows
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False


class CompoundRetrieval:
    """
    Retrieves and Lipinski-filters compound libraries for all pipeline targets.
    """

    ZINC20_BASE   = "https://zinc20.docking.org"
    PUBCHEM_BASE  = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    CHEMBL_BASE   = "https://www.ebi.ac.uk/chembl/api/data"
    DRUGBANK_XML  = "https://go.drugbank.com/releases/latest/downloads/all-structures"

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg     = cfg
        self.out     = output_dir / "compounds"
        self.out.mkdir(parents=True, exist_ok=True)
        self.lip_cfg = cfg.get("lipinski", {})
        self.max_compounds = cfg.get("compounds", {}).get("max_per_target", 5000)

    # ─── Lipinski + Veber Filter ─────────────────────────────────────────────
    def passes_filters(self, smiles: str) -> bool:
        """
        Apply Lipinski Rule of Five + Veber's rules using RDKit descriptors.

        Descriptor computation:
          MW:        Descriptors.ExactMolWt(mol)
          logP:      Descriptors.MolLogP(mol)        — Wildman-Crippen method
          HBD:       rdMolDescriptors.CalcNumHBD(mol) — SMARTS-based
          HBA:       rdMolDescriptors.CalcNumHBA(mol) — SMARTS-based
          RotBonds:  rdMolDescriptors.CalcNumRotatableBonds(mol)
          TPSA:      rdMolDescriptors.CalcTPSA(mol)   — topological PSA

        Three violations rule: Lipinski allows up to 1 violation (natural
        products often violate 1 rule). We enforce strict Ro5 here.
        """
        if not RDKIT_AVAILABLE:
            return True   # permissive if RDKit unavailable

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        try:
            mw       = Descriptors.ExactMolWt(mol)
            logp     = Descriptors.MolLogP(mol)
            hbd      = rdMolDescriptors.CalcNumHBD(mol)
            hba      = rdMolDescriptors.CalcNumHBA(mol)
            rotbonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
            tpsa     = rdMolDescriptors.CalcTPSA(mol)

            return (
                mw       <= self.lip_cfg.get("mw_max",       500.0) and
                logp     <= self.lip_cfg.get("logp_max",     5.0)   and
                hbd      <= self.lip_cfg.get("hbd_max",      5)     and
                hba      <= self.lip_cfg.get("hba_max",      10)    and
                rotbonds <= self.lip_cfg.get("rotbonds_max", 10)    and
                tpsa     <= self.lip_cfg.get("tpsa_max",     140.0)
            )
        except Exception:
            return False

    # ─── ZINC20 Retrieval ─────────────────────────────────────────────────────
    def fetch_zinc20(self, subset: str = "drug-like",
                     max_compounds: int = 2000) -> pd.DataFrame:
        """
        Retrieve drug-like compounds from ZINC20 using tranche-based API.

        ZINC20 Tranche System:
          Compounds are organized by logP (A-J = -1 to +5) and MW (A-K = 200-800 Da)
          Drug-like subset: MW 200-500, logP -1 to 5 → tranches BA-EE
          URL pattern: https://zinc20.docking.org/tranches/<tranche>.smi

        Drug-like tranche codes (MW 200-500, logP -1 to 5):
          Rows (MW):  A(<200) B(200-250) C(250-300) D(300-350) E(350-400)
                      F(400-450) G(450-500)
          Cols (logP): A(-1 to 0) B(0-1) C(1-2) D(2-3) E(3-4) F(4-5)

        Returns DataFrame with columns: zinc_id, smiles
        """
        cache_path = self.out / f"zinc20_{subset}_{max_compounds}.parquet"
        if cache_path.exists():
            logger.info(f"Loading cached ZINC20 compounds: {cache_path.name}")
            return pd.read_parquet(cache_path)

        logger.info(f"Fetching ZINC20 [{subset}] subset — target: {max_compounds} compounds")

        # Drug-like tranches (MW 200-500 Da, logP -1 to 5)
        tranches = [
            f"{row}{col}"
            for row in ["B", "C", "D", "E", "F", "G"]
            for col in ["A", "B", "C", "D", "E", "F"]
        ]

        records = []
        for tranche in tranches:
            if len(records) >= max_compounds:
                break

            url = f"{self.ZINC20_BASE}/tranches/{tranche}.smi?count={min(500, max_compounds - len(records))}"
            try:
                resp = requests.get(url, timeout=20, verify=False)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()

                for line in resp.text.strip().splitlines():
                    parts = line.split()
                    if len(parts) >= 2:
                        smiles  = parts[0]
                        zinc_id = parts[1] if len(parts) > 1 else f"ZINC{len(records)}"
                        if self.passes_filters(smiles):
                            records.append({
                                "compound_id": zinc_id,
                                "smiles":      smiles,
                                "source":      "ZINC20",
                                "subset":      subset
                            })
                    if len(records) >= max_compounds:
                        break

            except requests.RequestException as e:
                logger.debug(f"ZINC20 tranche {tranche} failed: {e}")
            time.sleep(0.2)

        df = pd.DataFrame(records)
        if not df.empty:
            df.to_parquet(cache_path, index=False)
        logger.success(f"ZINC20: {len(df)} drug-like compounds retrieved")
        return df

    # ─── PubChem Bioassay Retrieval ───────────────────────────────────────────
    def fetch_pubchem_by_target(self, gene_symbol: str,
                                max_compounds: int = 500) -> pd.DataFrame:
        """
        Retrieve bioactive compounds from PubChem linked to a target gene.

        PUG-REST Workflow:
          Step 1: Search bioassay by target gene name
            GET /pug/assay/target/genesymbol/<GENE>/aids/JSON
          Step 2: Get active CIDs from each assay
            GET /pug/assay/aid/<AID>/cids/JSON?cids_type=active
          Step 3: Get SMILES for CID list
            POST /pug/compound/cid/property/CanonicalSMILES/JSON

        Returns DataFrame with: cid, smiles, source
        """
        records = []
        cache_path = self.out / f"pubchem_{gene_symbol}_{max_compounds}.parquet"
        if cache_path.exists():
            return pd.read_parquet(cache_path)

        logger.info(f"Fetching PubChem bioactives for target: {gene_symbol}")

        try:
            # Step 1: Get assay IDs for gene target
            url = f"{self.PUBCHEM_BASE}/assay/target/genesymbol/{gene_symbol}/aids/JSON"
            resp = requests.get(url, timeout=15, verify=False)
            resp.raise_for_status()
            aids = resp.json().get("IdentifierList", {}).get("AID", [])[:10]

            logger.info(f"  Found {len(aids)} PubChem assays for {gene_symbol}")

            active_cids = set()
            for aid in aids[:5]:   # limit to 5 assays
                url2 = f"{self.PUBCHEM_BASE}/assay/aid/{aid}/cids/JSON?cids_type=active"
                try:
                    r2 = requests.get(url2, timeout=10, verify=False)
                    r2.raise_for_status()
                    cids = r2.json().get("IdentifierList", {}).get("CID", [])
                    active_cids.update(cids[:100])
                    time.sleep(0.3)
                except Exception:
                    continue

            # Step 2: Get SMILES for active CIDs (batch POST)
            cid_list = list(active_cids)[:max_compounds]
            if cid_list:
                batch_size = 100
                for i in range(0, len(cid_list), batch_size):
                    batch = cid_list[i:i+batch_size]
                    url3 = f"{self.PUBCHEM_BASE}/compound/cid/property/CanonicalSMILES/JSON"
                    resp3 = requests.post(
                        url3,
                        data={"cid": ",".join(str(c) for c in batch)},
                        timeout=15,
                        verify=False
                    )
                    resp3.raise_for_status()
                    props = resp3.json().get("PropertyTable", {}).get("Properties", [])
                    for p in props:
                        smiles = p.get("CanonicalSMILES", "")
                        if smiles and self.passes_filters(smiles):
                            records.append({
                                "compound_id": f"CID{p['CID']}",
                                "smiles":      smiles,
                                "source":      "PubChem",
                                "gene":        gene_symbol
                            })
                    time.sleep(0.5)

        except requests.RequestException as e:
            logger.warning(f"PubChem fetch failed for {gene_symbol}: {e}")

        df = pd.DataFrame(records)
        if not df.empty:
            df.to_parquet(cache_path, index=False)
        logger.success(f"PubChem: {len(df)} bioactives for {gene_symbol}")
        return df

    # ─── ChEMBL Target-Based Retrieval ────────────────────────────────────────
    def fetch_chembl_by_target(self, gene_symbol: str,
                               min_pchembl: float = 5.0,
                               max_compounds: int = 500) -> pd.DataFrame:
        """
        Retrieve ChEMBL compounds with measured bioactivity against a target.

        ChEMBL pChEMBL value:
          pChEMBL = -log10(activity_in_molar)
          > 5.0 = active (IC50 < 10 µM)
          > 6.0 = potent (IC50 < 1 µM)
          > 7.0 = highly potent (IC50 < 100 nM)

        API Steps:
          1. Resolve gene symbol → ChEMBL target ID
          2. Query activities by target with pChEMBL filter
          3. Return molecule SMILES and binding affinity labels
        """
        cache_path = self.out / f"chembl_{gene_symbol}.parquet"
        if cache_path.exists():
            return pd.read_parquet(cache_path)

        records = []
        logger.info(f"Fetching ChEMBL actives for: {gene_symbol}")

        try:
            # Resolve target
            t_url  = f"{self.CHEMBL_BASE}/target.json?target_synonym__icontains={gene_symbol}&organism=Homo+sapiens&limit=5"
            t_resp = requests.get(t_url, timeout=10, verify=False)
            t_resp.raise_for_status()
            targets_data = t_resp.json().get("targets", [])
            if not targets_data:
                return pd.DataFrame()

            chembl_tid = targets_data[0]["target_chembl_id"]
            logger.info(f"  ChEMBL target: {chembl_tid}")

            # Query activities
            act_url = (
                f"{self.CHEMBL_BASE}/activity.json"
                f"?target_chembl_id={chembl_tid}"
                f"&pchembl_value__gte={min_pchembl}"
                f"&assay_type=B"   # binding assays only
                f"&limit={max_compounds}"
                f"&offset=0"
            )
            act_resp = requests.get(act_url, timeout=20, verify=False)
            act_resp.raise_for_status()
            activities = act_resp.json().get("activities", [])

            for act in activities:
                smiles = act.get("canonical_smiles", "")
                if smiles and self.passes_filters(smiles):
                    records.append({
                        "compound_id":    act.get("molecule_chembl_id", ""),
                        "smiles":         smiles,
                        "pchembl_value":  act.get("pchembl_value", None),
                        "standard_type":  act.get("standard_type", ""),
                        "source":         "ChEMBL",
                        "gene":           gene_symbol
                    })

        except Exception as e:
            logger.warning(f"ChEMBL fetch failed for {gene_symbol}: {e}")

        df = pd.DataFrame(records)
        if not df.empty:
            df.to_parquet(cache_path, index=False)
        logger.success(f"ChEMBL: {len(df)} bioactives (pChEMBL≥{min_pchembl}) for {gene_symbol}")
        return df

    # ─── DrugBank Approved Drugs ─────────────────────────────────────────────
    def load_drugbank_smiles(self, xml_path: Optional[Path] = None) -> pd.DataFrame:
        """
        Parse DrugBank XML export for approved drug SMILES.

        DrugBank XML structure (relevant elements):
          <drug type="small molecule" created="..." updated="...">
            <drugbank-id primary="true">DB00001</drugbank-id>
            <name>Lepirudin</name>
            <calculated-properties>
              <property>
                <kind>SMILES</kind>
                <value>CC...</value>
              </property>
              <property>
                <kind>logP</kind>
                <value>-2.1</value>
              </property>
            </calculated-properties>
            <groups><group>approved</group></groups>
            <targets>...</targets>
          </drug>

        Note: Full DrugBank XML requires free registration at drugbank.ca
        """
        if xml_path is None or not xml_path.exists():
            logger.warning("DrugBank XML not available. Using sample approved drugs.")
            return self._sample_approved_drugs()

        try:
            import xmltodict
            with open(xml_path, encoding="utf-8") as f:
                data = xmltodict.parse(f.read())

            drugs    = data["drugbank"]["drug"]
            if not isinstance(drugs, list):
                drugs = [drugs]

            records = []
            for drug in drugs:
                groups = drug.get("groups", {}).get("group", [])
                if isinstance(groups, str):
                    groups = [groups]
                if "approved" not in groups:
                    continue

                # Extract SMILES from calculated-properties
                calc_props = drug.get("calculated-properties", {}).get("property", [])
                if isinstance(calc_props, dict):
                    calc_props = [calc_props]
                smiles = None
                for prop in calc_props:
                    if prop.get("kind") == "SMILES":
                        smiles = prop.get("value")
                        break

                if smiles and self.passes_filters(smiles):
                    records.append({
                        "compound_id": drug.get("drugbank-id", {}).get("#text", ""),
                        "smiles":      smiles,
                        "name":        drug.get("name", ""),
                        "source":      "DrugBank_approved"
                    })

            logger.success(f"DrugBank: {len(records)} approved small molecules")
            return pd.DataFrame(records)

        except Exception as e:
            logger.warning(f"DrugBank XML parse failed: {e}")
            return self._sample_approved_drugs()

    def _sample_approved_drugs(self) -> pd.DataFrame:
        """Return a curated set of approved oncology/antiviral drugs as reference."""
        drugs = [
            # Kinase inhibitors (oncology)
            {"compound_id": "DB00619", "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1", "name": "Imatinib",   "source": "DrugBank_approved"},
            {"compound_id": "DB01254", "smiles": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1", "name": "Erlotinib",  "source": "DrugBank_approved"},
            {"compound_id": "DB08911", "smiles": "C=CC(=O)Nc1cccc(Nc2ncnc3ccc(OC4CCOC4)cc23)c1", "name": "Osimertinib","source": "DrugBank_approved"},
            {"compound_id": "DB06626", "smiles": "FC(F)(F)c1cc(NC2=NC(=O)/C(=C/c3cc(Cl)cc(Cl)c3)S2)ccc1Cl", "name": "Sorafenib",  "source": "DrugBank_approved"},
            # SARS-CoV-2
            {"compound_id": "DB15685", "smiles": "CC(C)(C)OC(=O)N[C@@H](CC1=CC=NC=C1)[C@@H](O)CC(=O)N[C@@H]1C[C@H]1C(=O)NS(=O)(=O)C1CC1", "name": "Nirmatrelvir", "source": "DrugBank_approved"},
            {"compound_id": "DB14568", "smiles": "OC[C@H]1O[C@@](CO)(n2cc(F)c(=O)[nH]c2=O)[C@@H](O)[C@H]1O", "name": "Remdesivir",  "source": "DrugBank_approved"},
            # HIV
            {"compound_id": "DB00224", "smiles": "CC(=O)NS(=O)(=O)c1ccc(N)cc1", "name": "Indinavir",   "source": "DrugBank_approved"},
        ]
        return pd.DataFrame(drugs)

    # ─── Batch Retrieve All Targets ───────────────────────────────────────────
    def retrieve(self, targets: List[Dict]) -> pd.DataFrame:
        """
        Retrieve compound libraries across all sources for all targets.
        Merges, deduplicates (by canonical SMILES), and returns combined DataFrame.
        """
        all_dfs = []

        # ZINC20 drug-like baseline
        zinc_subset = self.cfg.get("compounds", {}).get("zinc_subset", "drug-like")
        zinc_df = self.fetch_zinc20(zinc_subset, max_compounds=min(2000, self.max_compounds))
        if not zinc_df.empty:
            all_dfs.append(zinc_df)

        # Per-target ChEMBL + PubChem retrievals
        for t in targets:
            gene = t.get("gene", "")
            if not gene or gene in ("Mpro", "RdRp", "HIV-1 RT", "HIV-1 PR"):
                # Non-human targets — PubChem only
                gene_df = self.fetch_pubchem_by_target(gene, max_compounds=200)
            else:
                chembl_df = self.fetch_chembl_by_target(gene, max_compounds=500)
                pc_df     = self.fetch_pubchem_by_target(gene, max_compounds=200)
                gene_df   = pd.concat([chembl_df, pc_df], ignore_index=True)

            if not gene_df.empty:
                all_dfs.append(gene_df)

        # Approved drug overlay
        approved_df = self.load_drugbank_smiles()
        if not approved_df.empty:
            all_dfs.append(approved_df)

        if not all_dfs:
            logger.error("No compounds retrieved from any source!")
            return pd.DataFrame()

        combined = pd.concat(all_dfs, ignore_index=True)

        # Deduplicate by canonical SMILES
        if RDKIT_AVAILABLE and not combined.empty:
            def canonicalize(smi):
                try:
                    mol = Chem.MolFromSmiles(smi)
                    return Chem.MolToSmiles(mol) if mol else None
                except Exception:
                    return None

            combined["canonical_smiles"] = combined["smiles"].apply(canonicalize)
            combined = combined.dropna(subset=["canonical_smiles"])
            combined = combined.drop_duplicates(subset=["canonical_smiles"])
            combined["smiles"] = combined["canonical_smiles"]
            
        from src.utils.metrics_tracker import get_tracker
        tracker = get_tracker(self.out.parent)
        
        if not combined.empty and "source" in combined.columns:
            source_counts = combined["source"].value_counts().to_dict()
            tracker.log_metric("retrieval_sources", source_counts)

        # Save
        out_path = self.out / "compound_library.parquet"
        combined.to_parquet(out_path, index=False)

        logger.success(
            f"Compound library: {len(combined)} unique drug-like molecules "
            f"from {len(all_dfs)} sources"
        )
        return combined
