"""
TargetNet — Interactive Streamlit Dashboard
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Full-featured drug discovery dashboard with:
  - Disease search → pipeline trigger
  - 3D protein viewer (py3Dmol / stmol)
  - Interactive compound ranking table
  - ADMET radar charts (Plotly)
  - Docking score distribution plots
  - Generative design trigger
  - XAI explanation viewer
  - Export buttons (CSV, SDF, PDB)

Launch:
    streamlit run dashboard/app.py

Libraries required:
    streamlit, plotly, stmol, py3Dmol, pandas
"""

import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TargetNet — AI Drug Discovery",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=JetBrains+Mono&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.main { background: #0a0e1a; }

.metric-container {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    margin-bottom: 1rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: #6366f1;
}
.metric-label {
    font-size: 0.75rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}
.compound-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.5rem;
    transition: border-color 0.2s;
}
.compound-card:hover {
    border-color: #6366f1;
}
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
}
.badge-pareto { background: rgba(34,197,94,0.2); color: #22c55e; }
.badge-source { background: rgba(99,102,241,0.2); color: #6366f1; }
</style>
""", unsafe_allow_html=True)


# ─── Header ──────────────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div style='background: linear-gradient(135deg, #6366f1, #8b5cf6, #ec4899);
                border-radius: 16px; padding: 2rem; text-align: center;
                margin-bottom: 2rem;'>
        <h1 style='font-size: 2.5rem; font-weight: 700; color: white; margin: 0;'>
            ⚗️ TargetNet
        </h1>
        <p style='color: rgba(255,255,255,0.85); margin: 0.5rem 0 0;'>
            AI-Driven Drug Discovery Platform | Protein → Pocket → Docking → GNN → Ranking
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
def render_sidebar():
    st.sidebar.markdown("## ⚙️ Pipeline Controls")

    input_type = st.sidebar.radio("Input Type", ["Disease", "Target Protein"])
    if input_type == "Disease":
        target = st.sidebar.text_input(
            "🔍 Disease Name",
            value="lung cancer",
            help="Examples: lung cancer, covid-19, leukemia, diabetes"
        )
    else:
        target = st.sidebar.text_input(
            "🧬 Protein Name / Gene",
            value="EGFR",
            help="Examples: EGFR, Mpro, ABL1"
        )

    mode = st.sidebar.selectbox(
        "Pipeline Mode",
        options=["full", "docking_only", "screen", "generative"],
        index=0
    )

    top_k = st.sidebar.slider("Top-K Candidates", 5, 50, 10)
    max_compounds = st.sidebar.slider("Max Compounds to fetch", 1000, 50000, 5000, step=1000)

    mutations = st.sidebar.text_input(
        "Mutations (optional)",
        placeholder="EGFR:T790M,ABL1:T315I",
        help="Gene:MutationCode pairs"
    )

    advanced = st.sidebar.expander("Advanced Settings")
    with advanced:
        exhaustiveness = st.slider("Docking Exhaustiveness", 4, 32, 8)
        st.info(f"Higher = more thorough (but slower). 8 = fast, 16 = balanced.")

        use_generative = st.checkbox("Enable Generative Design", value=False)
        use_xai        = st.checkbox("Enable XAI Explanations",  value=True)

    run_button = st.sidebar.button("🚀 Run Pipeline", type="primary", use_container_width=True)

    return {
        "input_type":     input_type,
        "target":         target,
        "mode":           mode,
        "top_k":          top_k,
        "max_compounds":  max_compounds,
        "mutations":      mutations,
        "exhaustiveness": exhaustiveness,
        "use_generative": use_generative,
        "use_xai":        use_xai,
        "run":            run_button
    }


# ─── Run Pipeline (Async via Subprocess) ──────────────────────────────────────
def run_pipeline(params: dict, output_dir: Path):
    """Execute the TargetNet pipeline natively with real-time JSON tracking."""
    import subprocess
    import json

    cmd = [
        "python", str(ROOT / "main.py"),
        "--mode",    params["mode"],
        "--top_k",   str(params["top_k"]),
        "--max_compounds", str(params["max_compounds"])
    ]
    if params["input_type"] == "Disease":
        cmd += ["--disease", params["target"]]
    else:
        cmd += ["--protein", params["target"]]
        
    if params.get("mutations"):
        cmd += ["--mutations", params["mutations"]]

    status_file = output_dir / "pipeline_status.json"
    if status_file.exists():
        status_file.unlink()

    # Launch in background
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    st.markdown("### 🧠 Pipeline Execution Progress")
    progress_bar = st.progress(0.0, text="Initializing Pipeline...")
    status_text  = st.empty()
    details_text = st.empty()

    # Async Polling loop
    while process.poll() is None:
        if status_file.exists():
            try:
                with open(status_file, "r") as f:
                    data = json.load(f)
                
                pct = max(0, min(100, data.get("progress", 0)))
                stage = data.get("stage", "Running")
                details = data.get("details", "")
                
                if pct < 0: # Error state
                    st.error(f"Pipeline failed: {details}")
                    return
                
                progress_bar.progress(pct / 100.0, text=f"Stage: {stage}")
                status_text.markdown(f"**Current Stage:** {stage} ({pct}%)")
                details_text.caption(f"*Details: {details}*")
                
                if pct == 100:
                    break
            except Exception:
                pass
        time.sleep(1.0)

    # Make sure we didn't crash silently
    if process.returncode != 0 and process.returncode is not None:
        st.error(f"Pipeline crashed with exit code {process.returncode}")
        stderr = process.stderr.read().decode('utf-8', errors='ignore')
        if stderr:
            st.code(stderr[-1000:])
        return

    progress_bar.progress(1.0, text="Complete!")
    status_text.success("✅ Pipeline completed successfully!")
    details_text.empty()
    time.sleep(1.5)
    st.rerun()


# ─── Metrics Row ─────────────────────────────────────────────────────────────
def render_metrics(df: pd.DataFrame, n_targets: int, n_screened: int):
    cols = st.columns(5)
    metrics = [
        ("Targets",      str(n_targets),        "Disease proteins"),
        ("Screened",     f"{n_screened:,}",      "Compounds docked"),
        ("Top Ranked",   str(len(df)),           "Final candidates"),
        ("Best Docking", f"{df['docking_score'].min():.2f}" if not df.empty and 'docking_score' in df else "—", "kcal/mol"),
        ("Pareto Hits",  str(int(df['pareto_optimal'].sum())) if 'pareto_optimal' in df else "—", "Non-dominated"),
    ]
    for col, (label, value, sublabel) in zip(cols, metrics):
        with col:
            st.markdown(f"""
            <div class="metric-container">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
                <div style="font-size:0.7rem; color:#64748b">{sublabel}</div>
            </div>""", unsafe_allow_html=True)


# ─── Compound Table ───────────────────────────────────────────────────────────
def render_compound_table(df: pd.DataFrame):
    st.markdown("### 🏆 Top Drug Candidates")

    if df.empty:
        st.info("No compounds to display. Run the pipeline first.")
        return

    # Column config for interactive table
    col_config = {
        "rank":           st.column_config.NumberColumn("Rank", format="%d"),
        "compound_id":    st.column_config.TextColumn("Compound ID"),
        "smiles":         st.column_config.TextColumn("SMILES", width="medium"),
        "docking_score":  st.column_config.NumberColumn("Docking (kcal/mol)", format="%.2f"),
        "gnn_pki":        st.column_config.NumberColumn("GNN pKi", format="%.3f"),
        "admet_score":    st.column_config.NumberColumn("ADMET Score", format="%.3f"),
        "topsis_score":   st.column_config.NumberColumn("TOPSIS Score", format="%.4f"),
        "qed":            st.column_config.NumberColumn("QED", format="%.3f"),
        "pareto_optimal": st.column_config.CheckboxColumn("Pareto ⭐"),
        "source":         st.column_config.TextColumn("Source"),
    }

    show_cols = [c for c in col_config if c in df.columns]
    st.dataframe(
        df[show_cols].reset_index(drop=True),
        column_config={k: v for k, v in col_config.items() if k in show_cols},
        use_container_width=True,
        height=400
    )

    # Download button
    csv = df.to_csv(index=False)
    st.download_button(
        label="📥 Download CSV",
        data=csv,
        file_name="targetnet_candidates.csv",
        mime="text/csv"
    )


# ─── ADMET Radar Chart ────────────────────────────────────────────────────────
def render_admet_radar(df: pd.DataFrame):
    st.markdown("### 🔬 ADMET Profile Radar")

    if df.empty:
        return

    admet_cols = {
        "herg_pic50": "hERG (safe↑)",
        "ames_prob":  "AMES (low↑)",
        "caco2_logp": "Caco-2 (high↑)",
        "logs_esol":  "LogS (high↑)",
        "admet_score":"ADMET Score",
    }

    available = {k: v for k, v in admet_cols.items() if k in df.columns}
    if len(available) < 3:
        st.info("Insufficient ADMET columns for radar chart.")
        return

    top5 = df.head(5)
    fig  = go.Figure()

    categories = list(available.values())

    for _, row in top5.iterrows():
        values = []
        for col in available:
            val = row.get(col, 0)
            # Normalize to 0-1 for radar: hERG invert (lower is safer)
            if col == "herg_pic50":
                val = max(0, min(1, (7.0 - float(val or 4)) / 3.0))
            elif col == "ames_prob":
                val = max(0, min(1, 1.0 - float(val or 0)))
            elif col == "caco2_logp":
                val = max(0, min(1, (float(val or -5) + 5.15) / 2.0))
            elif col == "logs_esol":
                val = max(0, min(1, (float(val or -6) + 6) / 4.0))
            else:
                val = float(val or 0)
            values.append(round(val, 3))

        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            name=str(row.get("compound_id", ""))[:15],
            opacity=0.6
        ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(30,41,59,0.8)",
            radialaxis=dict(visible=True, range=[0, 1], color="#94a3b8"),
            angularaxis=dict(color="#94a3b8")
        ),
        showlegend=True,
        paper_bgcolor="rgba(10,14,26,0)",
        plot_bgcolor="rgba(10,14,26,0)",
        font=dict(color="#f1f5f9", family="Inter"),
        height=450,
        legend=dict(bgcolor="rgba(30,41,59,0.8)", bordercolor="#334155")
    )
    st.plotly_chart(fig, use_container_width=True)


# ─── Docking Score Distribution ───────────────────────────────────────────────
def render_score_distribution(df: pd.DataFrame):
    st.markdown("### 📊 Score Distributions")

    if df.empty or "docking_score" not in df.columns:
        return

    col1, col2 = st.columns(2)

    with col1:
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=df["docking_score"],
            nbinsx=20,
            marker_color="#6366f1",
            opacity=0.8,
            name="Docking Score"
        ))
        fig.update_layout(
            title="Docking Score Distribution",
            xaxis_title="Binding Affinity (kcal/mol)",
            yaxis_title="Count",
            paper_bgcolor="rgba(10,14,26,0)",
            plot_bgcolor="rgba(30,41,59,0.5)",
            font=dict(color="#f1f5f9"),
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "gnn_pki" in df.columns and "docking_score" in df.columns:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=df["docking_score"],
                y=df["gnn_pki"],
                mode="markers",
                marker=dict(
                    color=df.get("topsis_score", pd.Series([0.5]*len(df))),
                    colorscale="Viridis",
                    size=8,
                    colorbar=dict(title="TOPSIS")
                ),
                text=df.get("compound_id", pd.Series([""]* len(df))),
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Docking: %{x:.2f} kcal/mol<br>"
                    "GNN pKi: %{y:.3f}<extra></extra>"
                )
            ))
            fig2.update_layout(
                title="Docking Score vs GNN pKi",
                xaxis_title="Docking Score (kcal/mol)",
                yaxis_title="GNN pKi",
                paper_bgcolor="rgba(10,14,26,0)",
                plot_bgcolor="rgba(30,41,59,0.5)",
                font=dict(color="#f1f5f9"),
                height=300
            )
            st.plotly_chart(fig2, use_container_width=True)


# ─── 3D Protein-Ligand Viewer ────────────────────────────────────────────────
def render_protein_viewer(structure_paths: dict, docking_paths: dict):
    st.markdown("### 🧬 3D Protein-Ligand Interaction")

    if not structure_paths:
        st.info("No structures available. Run the pipeline to generate predictions.")
        return

    col1, col2 = st.columns([1, 2])
    with col1:
        uid = st.selectbox("Select Target Protein", list(structure_paths.keys()))
        pdb_path = structure_paths.get(uid, "")
        
        ligands = list(docking_paths.get(uid, {}).keys())
        selected_lig = None
        if ligands:
            selected_lig = st.selectbox("Select Docked Ligand", ["None"] + ligands)

    if not pdb_path or not Path(pdb_path).exists():
        st.warning(f"Structure file not found: {pdb_path}")
        return

    with col2:
        try:
            import py3Dmol
            viewer = py3Dmol.view(width=700, height=500)
            
            # Load Protein
            pdb_str = Path(pdb_path).read_text()
            viewer.addModel(pdb_str, "pdb")
            viewer.setStyle({'model': -1}, {"cartoon": {"colorscheme": "grey"}})
            
            # Load Ligand
            if selected_lig and selected_lig != "None":
                lig_pdbqt = docking_paths[uid][selected_lig]
                if Path(lig_pdbqt).exists():
                    lig_str = Path(lig_pdbqt).read_text()
                    viewer.addModel(lig_str, "pdbqt")
                    viewer.setStyle({'model': -1}, {"stick": {"colorscheme": "greenCarbon"}})
                    # Zoom to ligand
                    viewer.zoomTo({'model': -1})
                else:
                    viewer.zoomTo({'model': 0})
            else:
                viewer.zoomTo({'model': 0})
                
            viewer.setBackgroundColor("#0a0e1a")

            try:
                from stmol import showmol
                showmol(viewer, height=500, width=700)
            except ImportError:
                st.info("Install stmol for embedded 3D viewer: pip install stmol")
                st.code(f"# View in PyMOL:\nload {pdb_path}, {uid}")

        except ImportError:
            st.info("3D viewer requires py3dmol and stmol: pip install py3dmol stmol")
            if Path(pdb_path).exists():
                st.download_button("📥 Download PDB", data=Path(pdb_path).read_text(), file_name=f"{uid}_structure.pdb", mime="chemical/x-pdb")

# ─── Explainability Viewer ───────────────────────────────────────────────────
def render_xai_viewer(final_df: pd.DataFrame, output_dir: Path):
    st.markdown("### 🧠 AI Rationale & Explainability")
    
    if final_df.empty:
        st.info("No candidates available.")
        return
        
    compound = st.selectbox("Analyze Compound", final_df["compound_id"].tolist())
    exp_path = output_dir / "xai" / f"{compound}_explanation.txt"
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.markdown("#### Selection Reasoning")
        if exp_path.exists():
            st.markdown(exp_path.read_text())
        else:
            st.warning("No XAI explanation generated for this compound (Ensure XAI is enabled before run).")
            
    with col2:
        st.markdown("#### Toxicity & Pharmacokinetics")
        row = final_df[final_df["compound_id"] == compound]
        if not row.empty:
            admet_score = row["admet_score"].values[0]
            st.metric("ADMET Safety Score", f"{admet_score:.3f}")
            st.caption("Score normalized (0-1), higher is safer.")
            
            pml_path = output_dir / "xai" / f"{row['targets'].values[0].split('|')[0]}_xai_coloring.pml" if "targets" in row else None
            if pml_path and pml_path.exists():
                st.download_button("📥 Download PyMOL Interaction Script", data=pml_path.read_text(), file_name=f"{compound}_xai_coloring.pml", mime="text/plain")


# ─── Generative Design Panel ─────────────────────────────────────────────────
def render_generative_panel(final_df: pd.DataFrame, output_dir: Path):
    st.markdown("### 🧪 Generative Molecular Design")

    gen_path = output_dir / "generative" / "generated_candidates.csv"
    if gen_path.exists():
        gen_df = pd.read_csv(gen_path)
        st.success(f"Generated {len(gen_df)} novel candidates")
        st.dataframe(gen_df[["compound_id","smiles","score","qed","sa_score"]],
                     use_container_width=True)
    else:
        if st.button("🎲 Run Generative Design", type="secondary"):
            with st.spinner("Generating novel molecules from top scaffolds..."):
                try:
                    from src.advanced.generative_design import GenerativeDesigner
                    import yaml
                    with open(ROOT / "config.yaml") as f:
                        cfg = yaml.safe_load(f)
                    designer = GenerativeDesigner(cfg, output_dir)
                    seed_smiles = []
                    if not final_df.empty and "smiles" in final_df.columns:
                        seed_smiles = final_df["smiles"].dropna().tolist()[:3]
                    gen_df = designer.generate_analogs(seed_smiles, n_generate=200, top_k=5)
                    if not gen_df.empty:
                        st.success(f"Generated {len(gen_df)} novel molecules!")
                        st.dataframe(gen_df[["compound_id","smiles","score","qed","sa_score"]])
                    else:
                        st.warning("Generation produced no valid molecules.")
                except Exception as e:
                    st.error(f"Generative design failed: {e}")


# ─── Main App ─────────────────────────────────────────────────────────────────
def main():
    render_header()
    params      = render_sidebar()
    output_dir  = ROOT / "outputs"

    disease_slug = params["target"].replace(" ", "_").lower()
    report_path = output_dir / "reports" / f"targetnet_{disease_slug}.csv"
    final_df    = pd.DataFrame()

    if params["run"]:
        run_pipeline(params, output_dir)

    if report_path.exists():
        try:
            final_df = pd.read_csv(report_path)
            st.success(f"Results loaded: {len(final_df)} compounds ranked")
        except pd.errors.EmptyDataError:
            st.warning(f"Report file ({report_path.name}) exists but is empty. Please run the pipeline to generate valid results.")
    else:
        st.markdown("""
        <div style='background:#1e293b; border:1px solid #334155; border-radius:12px;
                    padding:2rem; text-align:center; margin-top:2rem;'>
            <h3 style='color:#6366f1'>🚀 Ready to Discover</h3>
            <p style='color:#94a3b8; margin-top:0.5rem'>
                Enter a disease name in the sidebar and click "Run Pipeline"<br>
                to start the AI-driven drug discovery process.
            </p>
            <p style='color:#64748b; font-size:0.875rem; margin-top:1rem'>
                Supported diseases: lung cancer, covid-19, leukemia, breast cancer,
                alzheimer's disease, diabetes, hiv, tuberculosis
            </p>
        </div>
        """, unsafe_allow_html=True)
        return

    # Metrics
    targets_path = output_dir / "reports" / "targetnet_*.csv"
    n_targets = len(final_df["targets"].iloc[0].split("|")) if not final_df.empty and "targets" in final_df else 0
    n_screened = 5000   # from config

    render_metrics(final_df, n_targets, n_screened)

    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "🏆 Rankings", "🔬 ADMET", "📊 Analytics",
        "🧬 3D Structure", "🧠 AI Reasoning", "🧪 Generative"
    ])

    with tab1:
        render_compound_table(final_df)

    with tab2:
        render_admet_radar(final_df)

    with tab3:
        render_score_distribution(final_df)

    with tab4:
        structure_paths = {}
        docking_paths = {}
        structs_dir = output_dir / "structures"
        if structs_dir.exists():
            for pdb in structs_dir.glob("*.pdb"):
                if "clean" in pdb.stem or "esmfold" in pdb.stem:
                    uid = pdb.stem.split("_")[0]
                    structure_paths[uid] = str(pdb)
                    
                    # Search for docked poses in target dir
                    uid_dock_dir = output_dir / "docking" / uid
                    if uid_dock_dir.exists():
                        docking_paths[uid] = {}
                        for pose in uid_dock_dir.glob("*_out.pdbqt"):
                            cid = pose.stem.split("_out")[0]
                            docking_paths[uid][cid] = str(pose)
                            
        render_protein_viewer(structure_paths, docking_paths)

    with tab5:
        render_xai_viewer(final_df, output_dir)
        
    with tab6:
        render_generative_panel(final_df, output_dir)


if __name__ == "__main__":
    main()
