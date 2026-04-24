# TargetNet — AI-Driven Drug Discovery Platform

> **"TargetNet: An End-to-End AI-Driven Drug Discovery Platform Integrating Protein Structure Prediction, Graph Neural Networks, Generative Molecular Design, and Multi-Target Docking for Oncology and Viral Disease Applications"**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🏗 Architecture — 12-Stage Pipeline

```
Disease Input
     ↓ [Stage 1]   Disease → Multi-Target Mapping (ontology + OpenTargets API)
     ↓ [Stage 2]   Protein Sequence Retrieval (UniProt REST API + PDB download)
     ↓ [Stage 3]   Multiple Sequence Alignment (ColabFold MMseqs2 / local)
     ↓ [Stage 4]   3D Structure Prediction (ESMFold v1 / OpenFold)
     ↓ [Stage 5]   Structure Quality Validation (pLDDT, Ramachandran, QMEAN)
     ↓ [Stage 6]   Binding Pocket Detection (fpocket Voronoi α-sphere method)
     ↓ [Stage 7]   Compound Library Retrieval (ZINC20 + PubChem + ChEMBL + DrugBank)
     ↓ [Stage 8]   Ligand Preprocessing + ADMET Pre-Filter (RDKit ETKDG + Meeko)
     ↓ [Stage 9]   Molecular Docking (AutoDock Vina BFGS-ILS)
     ↓ [Stage 10]  GNN Rescoring (GraphDTA: joint Protein-Ligand GCN)
     ↓ [Stage 11]  ADMET Property Prediction (ADMETlab 2.0 API / RDKit heuristics)
     ↓ [Stage 12]  Multi-Score Ranking (Z-norm + TOPSIS + Pareto front)
     ↓
Final Ranked Candidates + Streamlit Dashboard
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Create conda environment (recommended)
conda create -n targetnet python=3.9
conda activate targetnet

# Install PyTorch + PyTorch Geometric
pip install torch==2.1.0 torchvision
pip install torch-geometric torch-scatter torch-sparse

# Install remaining requirements
pip install -r requirements.txt

# Optional: AutoDock Vina Python bindings
pip install vina

# Optional: fpocket (for binding site detection)
# Linux:   sudo apt install fpocket
# macOS:   brew install fpocket
# Windows: download from https://github.com/Discngine/fpocket
```

### 2. Run the Full Pipeline

```bash
# Lung cancer — full pipeline
python main.py --disease "lung cancer" --top_k 10

# COVID-19 — with specific mutations
python main.py --disease "covid-19" --mutations "Mpro:P132H" --top_k 20

# Leukemia — fast screen mode
python main.py --disease "leukemia" --mode screen --top_k 5

# Breast cancer — open interactive dashboard after run
python main.py --disease "breast cancer" --dashboard
```

### 3. Launch Dashboard Only (after pipeline run)

```bash
streamlit run dashboard/app.py
```

### 4. Train the GNN Model

```bash
# Train GraphDTA on Davis kinase dataset
python scripts/train_gnn.py --dataset davis --epochs 200 --gpu cuda:0

# Use synthetic dataset for testing (no internet required)
python scripts/train_gnn.py --dataset synthetic --epochs 50
```

---

## 📁 Project Structure

```
TargetNet/
│
├── main.py                          # CLI entry point (12-stage pipeline)
├── config.yaml                      # Global configuration (all parameters)
├── requirements.txt                 # Python dependencies
│
├── src/
│   ├── pipeline/
│   │   ├── stage1_disease_mapper.py    # Disease → protein target mapping
│   │   ├── stage2_protein_retrieval.py # UniProt FASTA + PDB download + cleaning
│   │   ├── stage3_msa_generator.py     # ColabFold MMseqs2 MSA generation
│   │   ├── stage4_structure_pred.py    # ESMFold / OpenFold inference
│   │   ├── stage5_validation.py        # pLDDT, Ramachandran, QMEAN, RMSD
│   │   ├── stage6_pocket_detection.py  # fpocket binding pocket detection
│   │   ├── stage7_compound_retrieval.py# ZINC20 / PubChem / ChEMBL / DrugBank
│   │   ├── stage8_ligand_prep.py       # ETKDG 3D embed + Gasteiger + PDBQT
│   │   ├── stage9_docking.py           # AutoDock Vina parallel docking
│   │   ├── stage10_gnn_rescoring.py    # GraphDTA GNN binding affinity
│   │   ├── stage11_admet.py            # ADMET prediction + filtering
│   │   └── stage12_ranking.py          # Z-norm + TOPSIS + Pareto front
│   │
│   ├── models/
│   │   ├── gnn_dti.py                  # GraphDTA architecture (full implementation)
│   │   └── checkpoints/               # Trained model weights (.pt files)
│   │
│   ├── advanced/
│   │   ├── multi_target.py            # Polypharmacology + STRING PPI analysis
│   │   ├── generative_design.py       # SMILES VAE for de novo generation
│   │   └── xai_explainer.py           # Gradient attribution + explanations
│   │
│   └── utils/
│       ├── visualization.py           # PyMOL scripts + HTML reports
│       └── logger.py                  # Loguru configuration
│
├── dashboard/
│   └── app.py                        # Streamlit interactive dashboard
│
├── scripts/
│   └── train_gnn.py                  # GraphDTA training (Davis/KIBA/synthetic)
│
├── data/
│   └── disease_ontology/
│       └── disease_target_map.json   # Curated disease-target database
│
├── configs/
│   └── vina_template.conf            # AutoDock Vina config template
│
└── outputs/
    ├── structures/                   # Predicted/cleaned PDB files
    ├── docking/                      # Vina poses (PDBQT)
    ├── compounds/                    # Retrieved + preprocessed compounds
    ├── admet/                        # ADMET prediction results
    ├── generative/                   # VAE-generated molecules
    └── reports/                      # final_ranking.csv + HTML report
```

---

## 🧬 Supported Target Diseases

| Disease              | Key Targets                    | Pathway                  |
|----------------------|-------------------------------|--------------------------|
| Lung Cancer          | KRAS G12C, EGFR T790M, ALK   | MAPK/RAS signaling       |
| Leukemia             | BCR-ABL1, JAK2, FLT3         | Tyrosine kinase signaling|
| Breast Cancer        | HER2/EGFR, PI3K, AKT, mTOR  | PI3K/AKT/mTOR pathway   |
| COVID-19             | SARS-CoV-2 Mpro, RdRp, ACE2 | Viral replication        |
| Alzheimer's Disease  | BACE1, Tau, GSK3β           | Amyloid / Tau cascade    |
| Diabetes             | DPP4, GLP1R, SGLT2           | Insulin/incretin pathway |
| HIV                  | HIV-1 RT, HIV-1 Protease     | Viral replication        |
| Tuberculosis         | InhA, KasA                    | Cell wall biosynthesis   |

---

## 🔬 Key Technologies

| Component               | Technology                      | Purpose                        |
|-------------------------|--------------------------------|-------------------------------|
| Structure Prediction    | ESMFold v1 / OpenFold          | FASTA → 3D atomic coordinates |
| Structure Validation    | pLDDT, Ramachandran, QMEAN     | Quality assessment             |
| Pocket Detection        | fpocket                         | Binding site identification    |
| Compound Databases      | ZINC20, PubChem, ChEMBL        | Drug-like compound library     |
| Ligand Prep             | RDKit (ETKDG), Meeko           | 3D conformer + PDBQT           |
| Docking                 | AutoDock Vina                  | Protein-ligand docking         |
| GNN Model               | GraphDTA (PyTorch Geometric)   | Binding affinity rescoring     |
| ADMET                   | ADMETlab 2.0 / RDKit           | Drug-likeness filtering        |
| Ranking                 | TOPSIS + Pareto front          | Multi-objective ranking        |
| Generative Design       | SMILES VAE                     | De novo molecule generation    |
| XAI                     | Gradient attribution            | Binding explanation            |
| Dashboard               | Streamlit + Plotly             | Interactive visualization      |

---

## 📊 Evaluation Benchmarks

| Metric              | Target Threshold     | Method               |
|---------------------|---------------------|---------------------|
| GNN RMSE (pKi)      | < 0.8               | Davis test set       |
| GNN R²              | > 0.80              | ChEMBL benchmark     |
| Concordance Index   | > 0.85              | KIBA dataset         |
| Enrichment Factor   | EF1% > 10           | DUD-E virtual screen |
| pLDDT (structure)   | ≥ 70                | ESMFold output       |
| Ramachandran favored| ≥ 90%               | MolProbity           |

---

## ⚠️ Limitations & Ethical Notes

1. **Static docking**: AutoDock Vina uses rigid receptor — does not capture protein flexibility. Molecular dynamics (GROMACS, OpenMM) required for production binding free energies.

2. **Scoring function bias**: Vina/GNN models trained primarily on kinase datasets. May underperform for GPCRs, ion channels, or protein-protein interactions.

3. **Computational hits ≠ drugs**: All candidates require experimental validation (IC50, selectivity panels, cell viability, animal model studies) before any clinical consideration.

4. **Data bias**: ChEMBL/BindingDB overrepresent Type I kinase inhibitors. Allosteric binders or covalent inhibitors may be systematically underscored.

5. **ESMFold pLDDT confidence**: Disordered regions score low pLDDT and are not suitable for docking. Only use structured regions (pLDDT ≥ 70) for binding site analysis.

---

## 📚 Key References

1. Jumper et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature*, 596, 583–589.
2. Lin et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379, 1123–1130.
3. Trott & Olson (2010). AutoDock Vina: improving the speed and accuracy of docking. *Journal of Computational Chemistry*, 31(2), 455–461.
4. Nguyen et al. (2021). GraphDTA: predicting drug–target binding affinity with graph neural networks. *Bioinformatics*, 37(8), 1140–1147.
5. Xiong et al. (2021). ADMETlab 2.0: Updates of key ADMET properties. *Nucleic Acids Research*, 49, W5–W14.
6. Irwin et al. (2020). ZINC20—a free ultralarge-scale chemical database. *Journal of Chemical Information and Modeling*, 60(12), 6065–6073.
7. Mirdita et al. (2022). ColabFold: making protein folding accessible to all. *Nature Methods*, 19, 679–682.

---

## 📝 Citation

```bibtex
@project{targetnet2024,
  title  = {TargetNet: An End-to-End AI-Driven Drug Discovery Platform},
  author = {[Your Name]},
  year   = {2024},
  note   = {Final Year Undergraduate/Graduate Project, Computer Science / Bioinformatics}
}
```

---

**License: MIT | TargetNet v1.0 | Built for academic research purposes**
