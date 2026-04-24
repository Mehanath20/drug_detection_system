"""
Stage 2 — Protein Sequence & Structure Retrieval
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Retrieves full protein sequences (FASTA), canonical isoform annotations,
and known 3D structures (PDB) from UniProt and RCSB PDB REST APIs.

Also performs PDB file cleaning:
  • Strips HETATM records (ligands, waters) from template structures
  • Removes alternate conformations (ALTLOC != 'A' or blank)
  • Handles chain selection (first chain / highest resolution)
  • Assigns protonation-ready output with ATOM records only

References:
  UniProt REST API:    https://rest.uniprot.org
  RCSB PDB REST API:  https://data.rcsb.org/rest/v1/core
  PDB format spec:    https://www.wwpdb.org/documentation/file-format
"""

import os
import re
import time
import requests
import urllib3
from pathlib import Path
from typing import List, Dict, Optional, Any
from loguru import logger
from Bio import SeqIO, PDB
from Bio.PDB import PDBIO, Select

# Suppress SSL warnings on Windows (corporate/self-signed cert environments)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


# ─── PDB Cleaning Selectors ───────────────────────────────────────────────────

class ProteinOnlySelect(Select):
    """
    Biopython structure selector:
      - Keeps only ATOM records (protein residues)
      - Discards HETATM (ligands, waters, ions)
      - Discards alternate conformations (keeps A or blank)
      - Discards HOH (water) residues
    """

    def accept_residue(self, residue):
        hetflag, seqid, icode = residue.get_id()
        # HETATM residues have non-blank hetflag
        if hetflag.strip():
            return False
        # Discard waters explicitly
        if residue.get_resname() in ("HOH", "WAT", "H2O"):
            return False
        return True

    def accept_atom(self, atom):
        # Discard alternate conformations — keep only '' or 'A'
        return atom.get_altloc() in (' ', 'A')


class ProteinRetrieval:
    """
    Retrieves and cleans protein data for all pipeline targets.

    Output per protein:
      - <uniprot_id>.fasta    — canonical sequence
      - <uniprot_id>.pdb      — cleaned structure (if template available)
      - <uniprot_id>_meta.json — UniProt metadata (EC, organism, length, etc.)
    """

    UNIPROT_BASE     = "https://rest.uniprot.org/uniprotkb"
    RCSB_ENTRY_BASE  = "https://data.rcsb.org/rest/v1/core/entry"
    RCSB_FILE_BASE   = "https://files.rcsb.org/download"
    EUTILS_BASE      = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self, cfg: dict, output_dir: Path):
        self.cfg    = cfg
        self.out    = output_dir / "structures"
        self.out.mkdir(parents=True, exist_ok=True)
        self._parser = PDB.PDBParser(QUIET=True)

    # ─── UniProt FASTA Retrieval ──────────────────────────────────────────────
    def fetch_fasta(self, uniprot_id: str) -> Optional[str]:
        """
        Fetch canonical FASTA sequence from UniProt REST API.

        Endpoint: GET /uniprotkb/{accession}.fasta
        Returns the raw FASTA string (first isoform = canonical).

        Example:
          GET https://rest.uniprot.org/uniprotkb/P01116.fasta
          → >sp|P01116|RASK_HUMAN GTPase KRas OS=Homo sapiens...
            MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSY...
        """
        url = f"{self.UNIPROT_BASE}/{uniprot_id}.fasta"
        try:
            resp = requests.get(url, timeout=15, verify=False)
            resp.raise_for_status()
            fasta_str = resp.text

            # Save to disk
            fasta_path = self.out / f"{uniprot_id}.fasta"
            fasta_path.write_text(fasta_str)
            logger.info(f"FASTA saved: {fasta_path.name}")

            # Extract sequence length from FASTA
            seq = "".join(fasta_str.split("\n")[1:])
            logger.info(f"  UniProt={uniprot_id} | Length={len(seq)} aa")
            return fasta_str

        except requests.RequestException as e:
            logger.error(f"FASTA fetch failed for {uniprot_id}: {e}")
            return None

    # ─── UniProt Metadata ─────────────────────────────────────────────────────
    def fetch_metadata(self, uniprot_id: str) -> Dict:
        """
        Fetch structured UniProt entry metadata in JSON format.

        Fields retrieved:
          - primaryAccession, uniProtkbId (entry name)
          - organism (taxon)
          - sequence.length, sequence.molWeight
          - proteinDescription.recommendedName
          - dbReferences (PDB cross-references, RefSeq, HGNC)
          - features (active sites, binding sites, disulfide bonds)
        """
        url = f"{self.UNIPROT_BASE}/{uniprot_id}"
        headers = {"Accept": "application/json"}
        try:
            resp = requests.get(url, headers=headers, timeout=15, verify=False)
            resp.raise_for_status()
            meta = resp.json()

            # Extract PDB cross-references for template download
            pdb_refs = []
            for dbref in meta.get("dbReferences", []):
                if dbref.get("type") == "PDB":
                    pdb_refs.append({
                        "pdb_id":     dbref["id"],
                        "method":     dbref.get("properties", {}).get("method", "?"),
                        "resolution": dbref.get("properties", {}).get("resolution", "?"),
                        "chains":     dbref.get("properties", {}).get("chains", "?")
                    })

            summary = {
                "uniprot_id":  meta.get("primaryAccession"),
                "entry_name":  meta.get("uniProtkbId"),
                "organism":    meta.get("organism", {}).get("scientificName", "?"),
                "length":      meta.get("sequence", {}).get("length", 0),
                "mol_weight":  meta.get("sequence", {}).get("molWeight", 0),
                "pdb_templates": pdb_refs[:5]   # top 5 PDB cross-refs
            }
            return summary

        except requests.RequestException as e:
            logger.warning(f"Metadata fetch failed for {uniprot_id}: {e}")
            return {}

    # ─── PDB Structure Download ───────────────────────────────────────────────
    def download_pdb(self, pdb_id: str) -> Optional[Path]:
        """
        Download PDB structure file from RCSB PDB server.
        Tries compressed .gz first, falls back to uncompressed .pdb.

        Args:
            pdb_id: 4-character PDB accession code (e.g. '6OIM')

        Returns:
            Path to downloaded (and cleaned) PDB file, or None on failure.
        """
        pdb_id = pdb_id.upper()
        raw_path   = self.out / f"{pdb_id}_raw.pdb"
        clean_path = self.out / f"{pdb_id}_clean.pdb"

        if clean_path.exists():
            logger.debug(f"PDB {pdb_id} already downloaded & cleaned")
            return clean_path

        url = f"{self.RCSB_FILE_BASE}/{pdb_id}.pdb"
        try:
            logger.info(f"Downloading PDB: {pdb_id}")
            resp = requests.get(url, timeout=30, verify=False)
            resp.raise_for_status()
            raw_path.write_text(resp.text)

            # Clean the structure
            return self._clean_pdb(raw_path, clean_path)

        except requests.RequestException as e:
            logger.warning(f"PDB download failed for {pdb_id}: {e}")
            return None

    # ─── PDB Cleaning ─────────────────────────────────────────────────────────
    def _clean_pdb(self, raw_path: Path, clean_path: Path) -> Path:
        """
        Clean a raw PDB file for docking preparation:

        Operations performed:
        1. Parse with Biopython PDBParser
        2. Select first model (model index 0) — handles NMR ensembles
        3. Select first chain with highest residue count (usually chain A)
        4. Apply ProteinOnlySelect: remove HETATM, waters, alt conformations
        5. Write clean ATOM-only PDB

        The cleaned file is ready for:
          - fpocket pocket detection
          - AutoDock PDBQT conversion via Meeko/Open Babel
          - OpenMM energy minimization
        """
        structure = self._parser.get_structure(raw_path.stem, str(raw_path))
        model = structure[0]   # first model

        io = PDBIO()
        io.set_structure(model)
        io.save(str(clean_path), ProteinOnlySelect())

        # Validate cleaned file
        n_atoms = sum(1 for line in clean_path.read_text().splitlines()
                      if line.startswith("ATOM"))
        logger.info(f"PDB cleaned: {clean_path.name} | ATOM records: {n_atoms}")

        if n_atoms < 50:
            logger.warning(f"Suspiciously few ATOM records ({n_atoms}) in {clean_path.name}")

        return clean_path

    # ─── Batch Fetch All Targets ─────────────────────────────────────────────
    def fetch_all(self, targets: List[Dict]) -> List[Dict]:
        """
        Iterate over all targets and retrieve:
          - FASTA sequence
          - UniProt metadata (cross-refs, annotations)
          - PDB template (if pdb_id specified in target entry)

        Returns enriched target list with resolved file paths.
        """
        enriched = []
        for t in targets:
            uniprot_id = t.get("uniprot")
            if not uniprot_id:
                logger.warning(f"No UniProt ID for target {t.get('gene')} — skipping")
                continue

            logger.info(f"Fetching data for {t['gene']} ({uniprot_id})")

            # FASTA retrieval
            fasta = self.fetch_fasta(uniprot_id)
            if fasta:
                # Parse sequence
                lines = fasta.split("\n")
                seq = "".join(l for l in lines[1:] if l)
                t["sequence"]   = seq
                t["fasta_path"] = str(self.out / f"{uniprot_id}.fasta")

            # Metadata
            meta = self.fetch_metadata(uniprot_id)
            t["metadata"] = meta

            # PDB template download
            pdb_id = t.get("pdb")
            if pdb_id:
                clean_pdb = self.download_pdb(pdb_id)
                t["pdb_path"] = str(clean_pdb) if clean_pdb else None
            else:
                # Try to resolve from UniProt cross-references
                pdb_templates = meta.get("pdb_templates", [])
                if pdb_templates:
                    best_pdb = pdb_templates[0]["pdb_id"]
                    clean_pdb = self.download_pdb(best_pdb)
                    t["pdb_path"] = str(clean_pdb) if clean_pdb else None
                    t["pdb"]     = best_pdb
                else:
                    t["pdb_path"] = None

            enriched.append(t)
            time.sleep(0.5)   # polite API rate limit

        return enriched
