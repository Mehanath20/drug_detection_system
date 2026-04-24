"""
TargetNet — Main Pipeline Entry Point
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CLI driver that executes the complete 12-stage drug discovery pipeline.

Usage:
    python main.py --disease "lung cancer" --mode full
    python main.py --disease "covid-19"   --mode docking_only
    python main.py --disease "leukemia"   --mode screen --top_k 20

Author : TargetNet Research Group
License: MIT
"""

import sys
import os
import time

# Force UTF-8 output on Windows to prevent UnicodeEncodeError
# with box-drawing characters used in loguru/banner output
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import argparse
import json
import yaml
from pathlib import Path
from loguru import logger

# ─── Project root resolution ─────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# ─── Pipeline stages ──────────────────────────────────────────────────────────
from src.pipeline.stage1_disease_mapper    import DiseaseMapper
from src.pipeline.stage2_protein_retrieval import ProteinRetrieval
from src.pipeline.stage3_msa_generator     import MSAGenerator
from src.pipeline.stage4_structure_pred    import StructurePredictor
from src.pipeline.stage5_validation        import StructureValidator
from src.pipeline.stage6_pocket_detection  import PocketDetector
from src.pipeline.stage7_compound_retrieval import CompoundRetrieval
from src.pipeline.stage8_ligand_prep       import LigandPreprocessor
from src.pipeline.stage9_docking           import MolecularDocker
from src.pipeline.stage10_gnn_rescoring    import GNNRescorer
from src.pipeline.stage11_admet            import ADMETPredictor
from src.pipeline.stage12_ranking          import MultiScoreRanker
from src.utils.logger                      import setup_logger
from src.utils.visualization               import PipelineVisualizer
from src.utils.metrics_tracker             import get_tracker


def load_config(config_path: str = "config.yaml") -> dict:
    """Load global YAML configuration."""
    with open(ROOT / config_path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="TargetNet: AI-Driven Drug Discovery Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --disease "lung cancer"
  python main.py --disease "covid-19" --mode docking_only --top_k 10
  python main.py --disease "leukemia" --mutations "ABL1:T315I" --top_k 20
        """
    )
    parser.add_argument("--disease",    type=str, required=False, default=None,
                        help="Disease name (e.g. 'lung cancer', 'covid-19')")
    parser.add_argument("--protein",    type=str, default=None,
                        help="Target protein Name or Gene (e.g. 'EGFR', 'Mpro') to bypass disease mapping")
    parser.add_argument("--max_compounds", type=int, default=None,
                        help="Override maximum compounds to retrieve")
    parser.add_argument("--mode",       type=str, default="full",
                        choices=["full", "docking_only", "screen", "generative"],
                        help="Pipeline execution mode")
    parser.add_argument("--mutations",  type=str, default=None,
                        help="Mutations to model (e.g. 'EGFR:T790M,ABL1:T315I')")
    parser.add_argument("--top_k",      type=int, default=10,
                        help="Number of final candidates to return")
    parser.add_argument("--no_generative", action="store_true",
                        help="Skip generative design stage")
    parser.add_argument("--config",     type=str, default="config.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--gpu",        type=str, default="cuda:0",
                        help="GPU device for deep learning stages")
    parser.add_argument("--dashboard",  action="store_true",
                        help="Launch Streamlit dashboard after pipeline completes")
    return parser.parse_args()


def print_banner():
    """ASCII art banner for TargetNet."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════╗
║                                                                          ║
║   ████████╗ █████╗ ██████╗  ██████╗ ███████╗████████╗███╗   ██╗███████╗ ║
║      ██╔══╝██╔══██╗██╔══██╗██╔════╝ ██╔════╝╚══██╔══╝████╗  ██║██╔════╝ ║
║      ██║   ███████║██████╔╝██║  ███╗█████╗     ██║   ██╔██╗ ██║█████╗   ║
║      ██║   ██╔══██║██╔══██╗██║   ██║██╔══╝     ██║   ██║╚██╗██║██╔══╝   ║
║      ██║   ██║  ██║██║  ██║╚██████╔╝███████╗   ██║   ██║ ╚████║███████╗ ║
║      ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝   ╚═╝   ╚═╝  ╚═══╝╚══════╝ ║
║                                                                          ║
║        AI-Driven Drug Discovery Platform  |  v1.0.0                     ║
║        Protein → Pocket → Docking → GNN → Generative → Ranking          ║
╚══════════════════════════════════════════════════════════════════════════╝
    """
    try:
        print(banner)
    except UnicodeEncodeError:
        print(banner.encode('utf-8', errors='ignore').decode('ascii', errors='ignore'))


def run_pipeline(args, cfg: dict):
    """
    Execute the TargetNet 12-stage drug discovery pipeline.

    Pipeline Stages:
    ────────────────
    1.  Disease → Target mapping (disease ontology)
    2.  Protein sequence retrieval (UniProt REST API)
    3.  Multiple Sequence Alignment (MMseqs2 / ColabFold)
    4.  3D Structure Prediction (ESMFold / OpenFold)
    5.  Structure Quality Validation (QMEAN / Ramachandran)
    6.  Binding Pocket Detection (fpocket)
    7.  Compound Library Retrieval (ZINC20 / PubChem / DrugBank)
    8.  Ligand Preprocessing (RDKit + Open Babel)
    9.  Molecular Docking (AutoDock Vina)
    10. GNN Rescoring (GraphDTA-style DTI model)
    11. ADMET Property Prediction (ADMETlab 2.0 / DeepPurpose)
    12. Multi-Score Ranking + Visualization
    """
    start_time = time.time()
    results = {}

    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    status_file = output_dir / "pipeline_status.json"

    tracker = get_tracker(output_dir)

    def update_status(stage: str, progress: int, details: str = ""):
        tracker.update_stage(stage, progress, details)

    update_status("Initialization", 5, "Starting pipeline")

    # Handle dynamic configuration overrides
    if args.max_compounds:
        if "compounds" not in cfg:
            cfg["compounds"] = {}
        cfg["compounds"]["max_per_target"] = args.max_compounds

    # ─── STAGE 1: Disease / Target Mapping ──────────────────────────────────
    if args.protein:
        logger.info("═" * 60)
        logger.info(f"STAGE 1 | Target Input Bypassed (Evaluating Protein: {args.protein})")
        logger.info("═" * 60)
        targets = [{
            "gene": args.protein,
            "uniprot": None,
            "pdb": None,
            "mutation": None,
            "source": "user_input",
            "priority_score": 10.0
        }]
    elif args.disease:
        logger.info("═" * 60)
        logger.info("STAGE 1 | Disease → Multi-Target Mapping")
        logger.info("═" * 60)
        mapper = DiseaseMapper(cfg)
        targets = mapper.map_disease(args.disease)
        logger.success(f"Identified {len(targets)} targets for '{args.disease}'")
    else:
        raise ValueError("Must provide either --disease or --protein")
    
    results["targets"] = targets

    # Handle mutation-aware modeling
    mutations = {}
    if args.mutations:
        for mut in args.mutations.split(","):
            if ":" in mut:
                gene, variant = mut.strip().split(":")
                mutations[gene.strip()] = variant.strip()
            else:
                gene = targets[0]["gene"] if targets and targets[0].get("gene") else "unknown"
                mutations[gene] = mut.strip()

    # ─── STAGE 2: Protein Sequence Retrieval ────────────────────────────────
    update_status("Protein Sequence Retrieval", 20, "Fetching from UniProt")
    logger.info("═" * 60)
    logger.info("STAGE 2 | Protein Sequence Retrieval (UniProt REST API)")
    logger.info("═" * 60)
    retriever = ProteinRetrieval(cfg, output_dir)
    protein_data = retriever.fetch_all(targets)
    results["protein_data"] = protein_data
    logger.success(f"Retrieved {len(protein_data)} protein sequences")

    # ─── STAGE 3: MSA Generation ─────────────────────────────────────────────
    update_status("Multiple Sequence Alignment", 30, "Running MMseqs2")
    logger.info("═" * 60)
    logger.info("STAGE 3 | Multiple Sequence Alignment (MMseqs2)")
    logger.info("═" * 60)
    msa_gen = MSAGenerator(cfg, output_dir)
    msa_paths = msa_gen.generate_all(protein_data)
    results["msa_paths"] = msa_paths
    logger.success(f"MSA completed for {len(msa_paths)} proteins")

    # ─── STAGE 4: Structure Prediction ─────────────────────────────────────
    update_status("Structure Prediction", 40, "ESMFold / OpenFold")
    logger.info("═" * 60)
    logger.info("STAGE 4 | 3D Structure Prediction (ESMFold / OpenFold)")
    logger.info("═" * 60)
    predictor = StructurePredictor(cfg, output_dir, device=args.gpu)
    structure_paths = predictor.predict_all(protein_data, msa_paths, mutations)
    results["structure_paths"] = structure_paths
    logger.success(f"Structures predicted for {len(structure_paths)} proteins")

    # ─── STAGE 5: Structure Validation ─────────────────────────────────────
    update_status("Structure Validation", 45, "QMEAN & Ramachandran")
    logger.info("═" * 60)
    logger.info("STAGE 5 | Structure Quality Validation (QMEAN + Ramachandran)")
    logger.info("═" * 60)
    validator = StructureValidator(cfg, output_dir)
    validation_report = validator.validate_all(structure_paths)
    results["validation"] = validation_report
    logger.success("Structure validation complete")

    # ─── STAGE 6: Pocket Detection ─────────────────────────────────────────
    update_status("Pocket Detection", 50, "Running fpocket")
    logger.info("═" * 60)
    logger.info("STAGE 6 | Binding Pocket Detection (fpocket)")
    logger.info("═" * 60)
    pocket_detector = PocketDetector(cfg, output_dir)
    pocket_data = pocket_detector.detect_all(structure_paths)
    results["pockets"] = pocket_data
    logger.success(f"Pocket detection complete — {sum(len(v) for v in pocket_data.values())} pockets found")

    # ─── STAGE 7: Compound Retrieval ─────────────────────────────────────────
    update_status("Compound Retrieval", 60, "Fetching from ChEMBL/ZINC (up to 50K)")
    logger.info("═" * 60)
    logger.info("STAGE 7 | Compound Library Retrieval (ZINC20 / PubChem)")
    logger.info("═" * 60)
    compound_retriever = CompoundRetrieval(cfg, output_dir)
    compound_df = compound_retriever.retrieve(targets)
    results["compounds_raw"] = compound_df
    logger.success(f"Retrieved {len(compound_df)} raw compounds")

    # ─── STAGE 8: Ligand Preprocessing ──────────────────────────────────────
    update_status("Ligand Preprocessing", 65, "RDKit standardizing")
    logger.info("═" * 60)
    logger.info("STAGE 8 | Ligand Preprocessing + ADMET Pre-Filter (RDKit)")
    logger.info("═" * 60)
    ligand_prep = LigandPreprocessor(cfg, output_dir)
    processed_df, pdbqt_paths = ligand_prep.prepare_all(compound_df)
    logger.success(f"{len(processed_df)} compounds passed preprocessing filters")

    # ─── STAGE 8B: ML / Similarity Pre-Filtering ────────────────────────────
    update_status("Compound Pre-Filtering", 70, "ML & Drug-likeness reduction (50K -> 5K)")
    logger.info("═" * 60)
    logger.info("STAGE 8B | ML / Similarity Pre-Filtering (e.g. 50K → 5K)")
    logger.info("═" * 60)
    try:
        from src.pipeline.stage8b_prefilter import CompoundPrefilter
        prefilter = CompoundPrefilter(cfg, output_dir)
        processed_df, pdbqt_paths = prefilter.filter_batch(processed_df, pdbqt_paths)
        logger.success(f"Pre-filtering complete: {len(processed_df)} advanced to docking")
    except ImportError:
        logger.warning("Stage 8B pre-filtering skipped (module not found). Using all processed compounds.")

    results["compounds_processed"] = processed_df
    results["pdbqt_paths"] = pdbqt_paths

    # ─── STAGE 9: Molecular Docking ─────────────────────────────────────────
    update_status("Molecular Docking", 80, "Parallel AutoDock Vina")
    logger.info("═" * 60)
    logger.info("STAGE 9 | Molecular Docking (AutoDock Vina)")
    logger.info("═" * 60)
    docker = MolecularDocker(cfg, output_dir)
    docking_results = docker.dock_all(structure_paths, pocket_data, pdbqt_paths)
    results["docking"] = docking_results
    total_poses = sum(len(v) for v in docking_results.values())
    logger.success(f"Docking complete — {total_poses} poses generated")

    # ─── STAGE 10: GNN Rescoring ─────────────────────────────────────────────
    update_status("GNN Rescoring", 85, "GraphDTA Prediction")
    logger.info("═" * 60)
    logger.info("STAGE 10 | GNN Rescoring (GraphDTA DTI Model)")
    logger.info("═" * 60)
    gnn = GNNRescorer(cfg, output_dir, device=args.gpu)
    gnn_scores = gnn.rescore_all(protein_data, docking_results)
    results["gnn_scores"] = gnn_scores
    logger.success("GNN rescoring complete")

    # ─── STAGE 11: ADMET Prediction ─────────────────────────────────────────
    update_status("ADMET Prediction", 90, "Toxicity & Pharmacokinetics")
    logger.info("═" * 60)
    logger.info("STAGE 11 | ADMET Property Prediction")
    logger.info("═" * 60)
    admet = ADMETPredictor(cfg, output_dir)
    admet_df = admet.predict_batch(processed_df)
    results["admet"] = admet_df
    logger.success(f"ADMET predictions complete for {len(admet_df)} compounds")

    # ─── STAGE 12: Multi-Score Ranking ──────────────────────────────────────
    update_status("Multi-Score Ranking", 95, "Pareto Optimization & Final Scoring")
    logger.info("═" * 60)
    logger.info("STAGE 12 | Multi-Score Ranking + Visualization")
    logger.info("═" * 60)
    ranker = MultiScoreRanker(cfg, output_dir)
    final_df = ranker.rank(
        docking_results, gnn_scores, admet_df,
        processed_df, top_k=args.top_k
    )
    results["final_ranking"] = final_df
    logger.success(f"Final ranking complete — Top {args.top_k} candidates identified")

    # ─── STAGE 13: Explainability (XAI) ──────────────────────────────────────
    if cfg.get("explainability", {}).get("enabled", True):
        update_status("Explainability (XAI)", 98, "Generating reasoning for top candidates")
        logger.info("═" * 60)
        logger.info("STAGE 13 | Explainability (XAI) Generation")
        logger.info("═" * 60)
        try:
            from src.advanced.xai_explainer import XAIExplainer
            explainer = XAIExplainer(getattr(gnn, 'model', None), cfg, output_dir, device=args.gpu)
            explanations = explainer.explain_top_compounds(final_df, protein_data, structure_paths, top_k=args.top_k)
            results["explanations"] = explanations
            logger.success(f"Generated XAI explanations for top {len(explanations)} compounds")
        except Exception as e:
            logger.warning(f"XAI generation failed: {e}")

    # ─── Save Results ────────────────────────────────────────────────────────
    query_name = args.protein if args.protein else args.disease
    final_output_path = output_dir / "reports" / f"targetnet_{query_name.replace(' ','_')}.csv"
    final_output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(final_output_path, index=False)

    elapsed = time.time() - start_time
    logger.success(f"Pipeline complete in {elapsed/60:.1f} minutes")
    logger.info(f"Results saved to: {final_output_path}")

    # ─── Generate PyMOL visualization script ─────────────────────────────────
    viz = PipelineVisualizer(cfg, output_dir)
    viz.generate_pymol_script(final_df, structure_paths, pocket_data)
    viz.generate_html_report(final_df, results, query_name)

    update_status("Complete", 100, f"Saved report to {final_output_path.name}")
    tracker.stop_monitoring()
    return results, final_df


def main():
    print_banner()
    args = parse_args()
    cfg  = load_config(args.config)

    # Setup logging
    setup_logger(cfg)
    query_name = args.protein if args.protein else args.disease
    logger.info(f"TargetNet pipeline starting for target/disease: '{query_name}'")
    logger.info(f"Mode: {args.mode} | GPU: {args.gpu} | Top-K: {args.top_k}")

    try:
        results, final_df = run_pipeline(args, cfg)

        # ─── Print top candidates to console ────────────────────────────────
        print("\n" + "═" * 70)
        print(f"  TOP {args.top_k} DRUG CANDIDATES FOR: {query_name.upper()}")
        print("═" * 70)
        cols = ["compound_id", "smiles", "docking_score", "gnn_score",
                "admet_score", "final_score", "qed", "sa_score"]
        show_cols = [c for c in cols if c in final_df.columns]
        print(final_df[show_cols].head(args.top_k).to_string(index=False))
        print("═" * 70)

        # ─── Launch dashboard if requested ──────────────────────────────────
        if args.dashboard:
            logger.info("Launching Streamlit dashboard...")
            os.system(f"streamlit run {ROOT}/dashboard/app.py")

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        try:
            output_dir = Path(args.output_dir) if args.output_dir else ROOT / "outputs"
            with open(output_dir / "pipeline_status.json", "w") as f:
                json.dump({"stage": "Error", "progress": -1, "details": str(e)}, f)
        except Exception:
            pass
        sys.exit(1)


if __name__ == "__main__":
    main()
