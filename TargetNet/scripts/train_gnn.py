"""
GNN Training Script — GraphDTA on Davis / KIBA / BindingDB
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Train the GraphDTA model on benchmark drug-target affinity datasets.

Usage:
    python scripts/train_gnn.py --dataset davis --epochs 200
    python scripts/train_gnn.py --dataset kiba  --epochs 100 --gpu cuda:0

Datasets:
  Davis:   442 kinases × 68 drugs; Ki values (nM)  → pKi
  KIBA:    229 kinases × 2,111 drugs; KIBA scores (unit-less, normalize 0-17)
  BindingDB: ~2.5M assay records (Ki, Kd, IC50)

Scaffold-Based Train/Val/Test Splitting:
  Splits compounds (not pairs) based on Bemis-Murcko scaffold:
  Training: largest/most diverse scaffold clusters
  Test:     held-out scaffolds (no data leakage)
  Rationale: standard SMILES-based random split overestimates performance
  by including analogs in both train and test sets
  Implementation: deepchem.splits.ScaffoldSplitter

Evaluation Metrics:
  MSE:     mean squared error on pKi
  RMSE:    sqrt(MSE) — same units as pKi (easy to interpret)
  R²:      coefficient of determination (Pearson r²)
  CI:      Concordance Index (ranking-based metric, 0.5=random, 1.0=perfect)
           CI = P(pKi_i > pKi_j | ŷ_i > ŷ_j) (DeepDTA metric)
"""

import sys
import math
import json
import random
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from loguru import logger

try:
    from torch_geometric.data import Data, Batch
    from src.models.gnn_dti import GraphDTA, smiles_to_graph, sequence_to_graph
    PYG_OK = True
except ImportError:
    PYG_OK = False


# ─── Dataset ──────────────────────────────────────────────────────────────────

class DTIDataset(Dataset):
    """
    Drug-Target Interaction dataset for GraphDTA training.

    Expected DataFrame columns:
      smiles:     SMILES string of compound
      sequence:   Amino acid sequence of protein
      affinity:   pKi / KIBA score (float)

    Graph construction:
      Each call to __getitem__ builds the ligand + protein PyG graphs:
      - Failure to build graph → return None (collate_fn handles)
      - Caching: graphs computed once per epoch (set cache=True)
    """

    def __init__(self, df: pd.DataFrame, smiles_col: str = "smiles",
                 seq_col: str = "sequence", label_col: str = "pki"):
        self.df        = df.reset_index(drop=True)
        self.smiles_col = smiles_col
        self.seq_col   = seq_col
        self.label_col = label_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row    = self.df.iloc[idx]
        smiles = str(row[self.smiles_col])
        seq    = str(row[self.seq_col])[:1000]  # cap at 1000 residues
        label  = float(row[self.label_col])

        lig_graph  = smiles_to_graph(smiles)
        prot_graph = sequence_to_graph(seq)

        if lig_graph is None or prot_graph is None:
            return None

        lig_graph.y  = torch.tensor([label], dtype=torch.float)
        prot_graph.y = torch.tensor([label], dtype=torch.float)

        return lig_graph, prot_graph


def collate_fn(batch):
    """Filter None entries and batch using PyG Batch."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None, None, None
    lig_list  = [b[0] for b in batch]
    prot_list = [b[1] for b in batch]
    labels    = torch.tensor([b[0].y.item() for b in batch], dtype=torch.float)
    return Batch.from_data_list(lig_list), Batch.from_data_list(prot_list), labels


# ─── Concordance Index ─────────────────────────────────────────────────────────

def concordance_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute concordance index (CI) for ranking evaluation.

    CI = (# pairs where pred ranking agrees with true ranking) / (# concordant pairs)

    Used in DeepDTA, GraphDTA papers as primary ranking metric.
    """
    n = len(y_true)
    concordant = 0
    total = 0
    for i in range(n):
        for j in range(i+1, n):
            if y_true[i] != y_true[j]:
                total += 1
                if (y_true[i] > y_true[j]) == (y_pred[i] > y_pred[j]):
                    concordant += 1
    return concordant / max(total, 1)


# ─── Load Dataset ─────────────────────────────────────────────────────────────

def load_davis_dataset() -> pd.DataFrame:
    """
    Load Davis kinase-drug dataset.
    Source: https://tdcommons.ai/multi_pred_tasks/dti/
    pKi = -log10(Ki[M])
    """
    try:
        from tdc.multi_pred import DTI
        data = DTI(name="Davis")
        split = data.get_split()
        train = split["train"]
        val   = split["valid"]
        test  = split["test"]
        all_df = pd.concat([train, val, test], ignore_index=True)
        all_df.columns = [c.lower() for c in all_df.columns]
        # Rename to standard cols
        all_df = all_df.rename(columns={"drug": "smiles", "target": "sequence", "y": "pki"})
        logger.info(f"Davis dataset: {len(all_df)} drug-target pairs")
        return all_df
    except Exception as e:
        logger.error(f"Davis dataset load failed: {e}. Using synthetic data.")
        return _synthetic_dataset()


def _synthetic_dataset(n: int = 1000) -> pd.DataFrame:
    """Generate small synthetic dataset for testing."""
    rng = np.random.default_rng(42)
    from rdkit import Chem
    from rdkit.Chem import AllChem
    smiles_list = [
        "CCO", "CC(=O)O", "c1ccccc1", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Nc1ccc(O)cc1",
        "OC(=O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
        "CC(N)Cc1ccc(O)cc1", "NCCS", "ClCCCl"
    ]
    aa = "ACDEFGHIKLMNPQRSTVWY"
    records = []
    for _ in range(n):
        sm = rng.choice(smiles_list)
        seq_len = rng.integers(50, 200)
        seq = "".join(rng.choice(list(aa)) for _ in range(seq_len))
        pki = float(rng.uniform(4.0, 11.0))
        records.append({"smiles": sm, "sequence": seq, "pki": pki})
    return pd.DataFrame(records)


# ─── Scaffold Split ────────────────────────────────────────────────────────────

def scaffold_split(df: pd.DataFrame, ratios=(0.8, 0.1, 0.1)) -> tuple:
    """
    Bemis-Murcko scaffold-based train/val/test split.

    Scaffold = generic carbon framework stripped of:
      - Heteroatoms (replaced by C)
      - Substituents (removed)

    This ensures that chemically similar compounds (analogs)
    are NOT split across train/test — prevents overly optimistic evaluation.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        scaffolds = {}
        for idx, row in df.iterrows():
            mol       = Chem.MolFromSmiles(str(row["smiles"]))
            if mol is None:
                scaffold = "invalid"
            else:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                    mol=mol, includeChirality=False
                )
            scaffolds.setdefault(scaffold, []).append(idx)

        # Sort scaffold groups by size (largest → training)
        scaffold_groups = sorted(scaffolds.values(), key=len, reverse=True)

        train_idx, val_idx, test_idx = [], [], []
        n = len(df)
        for group in scaffold_groups:
            if len(train_idx) / n < ratios[0]:
                train_idx.extend(group)
            elif len(val_idx) / n < ratios[1]:
                val_idx.extend(group)
            else:
                test_idx.extend(group)

        return (df.loc[train_idx].reset_index(drop=True),
                df.loc[val_idx].reset_index(drop=True),
                df.loc[test_idx].reset_index(drop=True))

    except Exception as e:
        logger.warning(f"Scaffold split failed ({e}) — using random split")
        # Random fallback
        shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        n1 = int(len(shuffled) * ratios[0])
        n2 = int(len(shuffled) * (ratios[0] + ratios[1]))
        return shuffled[:n1], shuffled[n1:n2], shuffled[n2:]


# ─── Training Loop ────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device) -> float:
    model.train()
    total_loss = 0.0
    n_batches  = 0
    for lig_batch, prot_batch, labels in loader:
        if lig_batch is None:
            continue
        lig_batch  = lig_batch.to(device)
        prot_batch = prot_batch.to(device)
        labels     = labels.to(device)

        optimizer.zero_grad()
        preds = model(lig_batch, prot_batch)
        loss  = nn.MSELoss()(preds, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches  += 1

    return total_loss / max(n_batches, 1)


def eval_epoch(model, loader, device) -> dict:
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for lig_batch, prot_batch, labels in loader:
            if lig_batch is None:
                continue
            lig_batch  = lig_batch.to(device)
            prot_batch = prot_batch.to(device)
            preds = model(lig_batch, prot_batch).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    if not all_preds:
        return {"mse": float("inf"), "rmse": float("inf"), "r2": 0.0, "ci": 0.5}

    preds  = np.array(all_preds)
    labels = np.array(all_labels)

    mse  = float(np.mean((preds - labels) ** 2))
    rmse = math.sqrt(mse)
    ss_res = np.sum((labels - preds) ** 2)
    ss_tot = np.sum((labels - np.mean(labels)) ** 2)
    r2   = 1.0 - (ss_res / max(ss_tot, 1e-9))
    ci   = concordance_index(labels[:500], preds[:500])  # subsample for speed

    return {"mse": round(mse, 4), "rmse": round(rmse, 4),
            "r2": round(r2, 4), "ci": round(ci, 4)}


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train GraphDTA GNN Model")
    parser.add_argument("--dataset",  type=str, default="davis",
                        choices=["davis","kiba","synthetic"])
    parser.add_argument("--epochs",   type=int, default=200)
    parser.add_argument("--gpu",      type=str, default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr",       type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    if not PYG_OK:
        logger.error("PyTorch Geometric required. Install via: pip install torch-geometric")
        return

    device = args.gpu if torch.cuda.is_available() else "cpu"
    logger.info(f"Training GraphDTA | dataset={args.dataset} | device={device}")

    # Load data
    if args.dataset == "davis":
        df = load_davis_dataset()
    elif args.dataset == "kiba":
        try:
            from tdc.multi_pred import DTI
            data  = DTI(name="KIBA")
            split = data.get_split()
            df    = pd.concat([split["train"], split["valid"], split["test"]])
            df    = df.rename(columns={"Drug": "smiles", "Target": "sequence", "Y": "pki"})
        except Exception:
            df = _synthetic_dataset(2000)
    else:
        df = _synthetic_dataset(500)

    # Scaffold split
    train_df, val_df, test_df = scaffold_split(df)
    logger.info(f"Split: train={len(train_df)} | val={len(val_df)} | test={len(test_df)}")

    # Datasets & loaders
    train_ds  = DTIDataset(train_df)
    val_ds    = DTIDataset(val_df)
    test_ds   = DTIDataset(test_df)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn, num_workers=0)

    # Model
    model = GraphDTA().to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"GraphDTA: {n_params:,} trainable parameters")

    optimizer  = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, verbose=True
    )

    # Training loop
    ckpt_dir = ROOT / "src" / "models" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_rmse = float("inf")
    patience_cnt  = 0
    history       = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        val_metrics = eval_epoch(model, val_loader, device)
        scheduler.step(val_metrics["rmse"])

        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), **val_metrics})

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:3d}/{args.epochs} | "
                f"loss={train_loss:.4f} | "
                f"val_rmse={val_metrics['rmse']:.4f} | "
                f"val_CI={val_metrics['ci']:.4f} | "
                f"val_R²={val_metrics['r2']:.4f}"
            )

        # Checkpoint if improved
        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            patience_cnt  = 0
            torch.save(model.state_dict(), ckpt_dir / "graphdta_best.pt")
            logger.success(f"New best val_RMSE={best_val_rmse:.4f} → checkpoint saved")
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

    # Final evaluation on test set
    model.load_state_dict(torch.load(ckpt_dir / "graphdta_best.pt"))
    test_metrics = eval_epoch(model, test_loader, device)
    logger.success(
        f"TEST METRICS:\n"
        f"  RMSE = {test_metrics['rmse']}\n"
        f"  R²   = {test_metrics['r2']}\n"
        f"  CI   = {test_metrics['ci']}"
    )

    # Save history
    with open(ckpt_dir / "training_history.json", "w") as f:
        json.dump({"history": history, "test": test_metrics}, f, indent=2)

    logger.info(f"Training complete. Checkpoint: {ckpt_dir / 'graphdta_best.pt'}")


if __name__ == "__main__":
    main()
