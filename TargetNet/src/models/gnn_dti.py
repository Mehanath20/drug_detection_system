"""
GNN Model for Drug-Target Interaction Prediction
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GraphDTA-inspired architecture for joint protein-ligand binding affinity prediction.

Architecture Overview:
  Input:
    Protein: residue-level graph (L nodes × F_prot features)
              Nodes: amino acid one-hot (20) + physicochemical (5) = 25D
              Edges: contact within 8 Å Cα-Cα distance
    Ligand:  molecular graph (N atoms × F_lig features)
              Nodes: atomic features (44D — see AtomFeaturizer)
              Edges: bond features (10D — bond type, stereo, ring)

  Encoders:
    Ligand GCN:   4× GCNConv layers (128D hidden) + global mean pool → 256D
    Protein GCN:  4× GCNConv layers (128D hidden) + global mean pool → 256D

  Fusion:
    Concatenate [ligand_emb | protein_emb] → 512D
    MLP: 512 → 1024 → 512 → 256 → 1

  Output:
    pKi prediction (regression) or binary active/inactive (classification)

Message Passing (GCNConv):
    h_v^(k+1) = σ(W · AGG({h_u^(k): u ∈ N̂(v)}))
    where N̂(v) = N(v) ∪ {v}  (self-loop augmented)
    and AGG = row-normalized mean: Â = D̂^(-1/2) Â D̂^(-1/2)

    This is the Kipf & Welling (2017) GCN formulation.
    For drug discovery, alternatives include:
      - GATConv (attention-weighted neighbors)
      - GINConv (injective aggregation for graph-level tasks)
      - MPNNConv (edge-feature aware message passing, Gilmer 2017)

Training:
    Loss:    MSE on pKi values (regression)
    Dataset: Davis, KIBA, or BindingDB (scaffold-split)
    Optim:   Adam (lr=1e-3, weight_decay=1e-4)
    Scheduler: ReduceLROnPlateau (patience=10)

References:
  - Nguyen et al. (2021) — GraphDTA. Bioinformatics.
  - Kipf & Welling (2017) — GCN. ICLR.
  - Gilmer et al. (2017) — MPNN. ICML.
  - Ozturk et al. (2018) — DeepDTA. Bioinformatics.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from loguru import logger

try:
    from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool
    from torch_geometric.data import Data, Batch
    PYG_AVAILABLE = True
except ImportError:
    PYG_AVAILABLE = False
    logger.warning("PyTorch Geometric not available — GNN rescoring disabled")

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    RDKIT_OK = True
except ImportError:
    RDKIT_OK = False


# ─── Atom / Bond Featurizers ──────────────────────────────────────────────────

ATOM_SYMBOLS = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na',
                'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb',
                'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu',
                'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'other']

HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
] if RDKIT_OK else []


def one_hot(value, choices: list) -> List[int]:
    """Encode value as one-hot over choices, with an 'other' catch-all."""
    encoding = [0] * (len(choices) + 1)
    idx = choices.index(value) if value in choices else len(choices)
    encoding[idx] = 1
    return encoding


def atom_features(atom) -> List[float]:
    """
    44-dimensional atom feature vector:
      [0:44]  One-hot element symbol (44 elements + other)
      [44:50] One-hot degree (0-5)
      [50:58] One-hot hydrogen count (0-7)
      [58:64] One-hot formal charge (-2,-1,0,1,2,other)
      [64:70] One-hot hybridization (SP, SP2, SP3, SP3D, SP3D2, other)
      [70]    aromaticity flag (bool)
      [71:78] One-hot implicit valence (0-6)
      Total: 78 features
    """
    sym = atom.GetSymbol()
    return (
        one_hot(sym, ATOM_SYMBOLS) +
        one_hot(atom.GetDegree(), [0, 1, 2, 3, 4, 5]) +
        one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4, 5, 6, 7]) +
        one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2]) +
        one_hot(atom.GetHybridization(), HYBRIDIZATIONS) +
        [int(atom.GetIsAromatic())] +
        one_hot(atom.GetImplicitValence(), [0, 1, 2, 3, 4, 5, 6])
    )


def bond_features(bond) -> List[float]:
    """
    10-dimensional bond feature vector:
      One-hot bond type (Single, Double, Triple, Aromatic)
      Bond stereo (None, E, Z)
      Is conjugated
      Is in ring
      Is rotatable
    """
    bt = bond.GetBondTypeAsDouble()
    return [
        int(bt == 1.0),                          # single
        int(bt == 2.0),                          # double
        int(bt == 3.0),                          # triple
        int(bond.GetIsAromatic()),               # aromatic
        int(bond.GetIsConjugated()),             # conjugated
        int(bond.IsInRing()),                    # in ring
        int(bond.GetStereo() == Chem.rdchem.BondStereo.STEREOANY),
        int(bond.GetStereo() == Chem.rdchem.BondStereo.STEREOE),
        int(bond.GetStereo() == Chem.rdchem.BondStereo.STEREOZ),
        int(bond.GetStereo() == Chem.rdchem.BondStereo.STEREONONE),
    ]


def smiles_to_graph(smiles: str) -> Optional["Data"]:
    """
    Convert SMILES string to PyTorch Geometric Data object.

    Graph representation:
      Nodes: atoms with 78-dim feature vector
      Edges: bonds (bidirectional edge list) with 10-dim feature vector
      x:     [N_atoms, 78]
      edge_index: [2, 2*N_bonds]
      edge_attr:  [2*N_bonds, 10]
    """
    if not RDKIT_OK or not PYG_AVAILABLE:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None

        atom_feats = [atom_features(a) for a in mol.GetAtoms()]
        x = torch.tensor(atom_feats, dtype=torch.float)

        edge_index, edge_attrs = [], []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bf    = bond_features(bond)
            # Bidirectional edges
            edge_index += [[i, j], [j, i]]
            edge_attrs += [bf, bf]

        if not edge_index:
            # Isolated atom (single-atom molecule)
            edge_index = torch.zeros((2, 0), dtype=torch.long)
            edge_attr  = torch.zeros((0, 10), dtype=torch.float)
        else:
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr  = torch.tensor(edge_attrs, dtype=torch.float)

        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    except Exception as e:
        logger.debug(f"SMILES→graph failed: {e}")
        return None


def sequence_to_graph(sequence: str, contact_threshold: float = 8.0) -> Optional["Data"]:
    """
    Build residue-level protein graph from sequence.

    Without 3D coordinates, use ESM-2 amino acid embeddings (33 tokens)
    as node features and sequence proximity as edges:
      - Sequence-based edges: |i - j| ≤ 2 (short-range contacts always present)
      - Physicochemical similarity edges: cosine(feature_i, feature_j) > threshold

    In full pipeline, contact edges are derived from predicted 3D structure:
      - Cα-Cα distance matrix computed from PDB coordinates
      - Edge if d(i,j) ≤ contact_threshold (default 8.0 Å)
      - Optionally: weighted by 1/d for distance-sensitive attention

    Node features (25D):
      - One-hot amino acid type (20D)
      - Physicochemical: charge, hydrophobicity, size, polarity, volume (5D)
    """
    if not PYG_AVAILABLE:
        return None

    AA_ALPHA = 'ACDEFGHIKLMNPQRSTVWY'
    AA_PHYSCHEM = {
        # (charge, hydrophobicity, size, polarity, volume)
        'A': [0, 1.8, 1, 0, 88.6],   'C': [0, 2.5, 2, 0, 108.5],
        'D': [-1,-3.5, 2, 1, 111.1], 'E': [-1,-3.5, 3, 1, 138.4],
        'F': [0, 2.8, 4, 0, 189.9],  'G': [0,-0.4, 0, 0, 60.1],
        'H': [0.5,-3.2,4, 1, 153.2], 'I': [0, 4.5, 3, 0, 166.7],
        'K': [1,-3.9, 4, 1, 168.6],  'L': [0, 3.8, 3, 0, 166.7],
        'M': [0, 1.9, 4, 0, 162.9],  'N': [0,-3.5, 3, 1, 114.1],
        'P': [0,-1.6, 2, 0, 112.7],  'Q': [0,-3.5, 4, 1, 143.8],
        'R': [1,-4.5, 5, 1, 173.4],  'S': [0,-0.8, 2, 1, 89.0],
        'T': [0,-0.7, 2, 1, 116.1],  'V': [0, 4.2, 3, 0, 140.0],
        'W': [0,-0.9, 5, 0, 227.8],  'Y': [0,-1.3, 5, 1, 193.6],
    }

    L = min(len(sequence), 1000)   # cap at 1000 residues for graph size
    seq = sequence[:L]

    # Node features
    feats = []
    for aa in seq:
        if aa not in AA_ALPHA:
            aa = 'G'   # substitute unknown with Gly
        oh  = [1 if AA_ALPHA[i] == aa else 0 for i in range(20)]
        phc = AA_PHYSCHEM.get(aa, [0, 0, 0, 0, 0])
        # Normalize physicochemical to [-1, 1]
        phc_norm = [
            phc[0],                        # charge: -1,0,1
            phc[1] / 5.0,                  # hydrophobicity: normalize by max
            phc[2] / 5.0,                  # size
            phc[3],                        # polarity: 0 or 1
            phc[4] / 250.0                 # volume: normalize
        ]
        feats.append(oh + phc_norm)

    x = torch.tensor(feats, dtype=torch.float)

    # Sequence-proximity edges (short-range contacts)
    edges = []
    for i in range(L):
        for j in range(i+1, min(i+3, L)):  # connect i to i+1, i+2
            edges.append([i, j])
            edges.append([j, i])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    return Data(x=x, edge_index=edge_index)


# ─── GNN Architecture ─────────────────────────────────────────────────────────

class LigandGCN(nn.Module):
    """
    Graph Convolutional Network for molecular graphs.
    Encodes atomic graph into fixed-size molecular fingerprint.

    Architecture:
      GCNConv(78→128) → BN → ReLU → Dropout
      GCNConv(128→128) → BN → ReLU → Dropout
      GCNConv(128→128) → BN → ReLU → Dropout
      GCNConv(128→128) → BN → ReLU
      GlobalMeanPool + GlobalMaxPool → concat → Linear(256→256) → ReLU
    """

    def __init__(self, in_features: int = 78, hidden: int = 128,
                 out_features: int = 256, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.conv3 = GCNConv(hidden, hidden)
        self.conv4 = GCNConv(hidden, hidden)

        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.bn3   = nn.BatchNorm1d(hidden)
        self.bn4   = nn.BatchNorm1d(hidden)

        self.drop  = nn.Dropout(p=dropout)
        self.fc    = nn.Linear(2 * hidden, out_features)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn4(self.conv4(x, edge_index)))

        # Dual pooling for better expressiveness
        mean_pool = global_mean_pool(x, batch)
        max_pool  = global_max_pool(x, batch)
        pooled    = torch.cat([mean_pool, max_pool], dim=1)

        return F.relu(self.fc(pooled))


class ProteinGCN(nn.Module):
    """
    GCN encoder for protein residue graphs.
    Identical architecture to LigandGCN but with protein-specific input dim.
    """

    def __init__(self, in_features: int = 25, hidden: int = 128,
                 out_features: int = 256, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(in_features, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.conv3 = GCNConv(hidden, hidden)
        self.conv4 = GCNConv(hidden, hidden)
        self.bn1   = nn.BatchNorm1d(hidden)
        self.bn2   = nn.BatchNorm1d(hidden)
        self.bn3   = nn.BatchNorm1d(hidden)
        self.bn4   = nn.BatchNorm1d(hidden)
        self.drop  = nn.Dropout(p=dropout)
        self.fc    = nn.Linear(2 * hidden, out_features)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.bn1(self.conv1(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn2(self.conv2(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn3(self.conv3(x, edge_index)))
        x = self.drop(x)
        x = F.relu(self.bn4(self.conv4(x, edge_index)))
        mean_p = global_mean_pool(x, batch)
        max_p  = global_max_pool(x, batch)
        return F.relu(self.fc(torch.cat([mean_p, max_p], dim=1)))


class GraphDTA(nn.Module):
    """
    Complete GraphDTA model: joint Protein-Ligand GCN + MLP predictor.

    Binding affinity prediction:
      pKi = -log10(Ki)  where Ki is in molar units
      Model directly regresses pKi on [0, 12] scale

    For classification (active/inactive):
      Replace final output with sigmoid + BCE loss
      Threshold: pKi > 5.0 = active (IC50 < 10 µM)
    """

    def __init__(self, cfg: dict = None):
        super().__init__()
        cfg        = cfg or {}
        hidden     = cfg.get("hidden_dim", 128)
        dropout    = cfg.get("dropout", 0.2)
        out_feat   = 256

        self.ligand_encoder  = LigandGCN(in_features=78,  hidden=hidden, out_features=out_feat, dropout=dropout)
        self.protein_encoder = ProteinGCN(in_features=25, hidden=hidden, out_features=out_feat, dropout=dropout)

        # MLP fusion head
        self.mlp = nn.Sequential(
            nn.Linear(2 * out_feat, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Dropout(dropout),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, ligand_data, protein_data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            ligand_data:  PyG Data batch for molecular graphs
            protein_data: PyG Data batch for protein residue graphs

        Returns:
            Tensor [batch_size, 1] — predicted pKi values
        """
        lig_emb  = self.ligand_encoder(ligand_data)    # [B, 256]
        prot_emb = self.protein_encoder(protein_data)  # [B, 256]
        joint    = torch.cat([lig_emb, prot_emb], dim=1)  # [B, 512]
        return self.mlp(joint).squeeze(-1)             # [B]

    def predict_affinity(self, smiles: str, sequence: str,
                         device: str) -> float:
        """
        Predict binding affinity for a single (smiles, sequence) pair.

        Returns:
            Predicted pKi (float) or 5.0 (neutral) if graph construction fails
        """
        lig_graph  = smiles_to_graph(smiles)
        prot_graph = sequence_to_graph(sequence)

        if lig_graph is None or prot_graph is None:
            return 5.0

        lig_batch  = Batch.from_data_list([lig_graph]).to(device)
        prot_batch = Batch.from_data_list([prot_graph]).to(device)

        self.eval()
        with torch.no_grad():
            pred = self.forward(lig_batch, prot_batch)
        return float(pred.item())
