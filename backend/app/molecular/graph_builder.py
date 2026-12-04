"""Molecular graph builder producing PyTorch Geometric Data objects with structural encodings."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Data

HYBRIDIZATION_MAP = {
    Chem.HybridizationType.SP: 0,
    Chem.HybridizationType.SP2: 1,
    Chem.HybridizationType.SP3: 2,
    Chem.HybridizationType.SP3D: 3,
    Chem.HybridizationType.SP3D2: 4,
}

BOND_TYPE_MAP = {
    Chem.BondType.SINGLE: 0,
    Chem.BondType.DOUBLE: 1,
    Chem.BondType.TRIPLE: 2,
    Chem.BondType.AROMATIC: 3,
}

ATOM_FEATURE_DIM = 15
EDGE_FEATURE_DIM = 6
PE_DIM = 8


def _atom_valence(atom: Chem.Atom, explicit: bool) -> int:
    if hasattr(Chem, "ValenceType"):
        vtype = Chem.ValenceType.EXPLICIT if explicit else Chem.ValenceType.IMPLICIT
        return int(atom.GetValence(vtype))
    return int(atom.GetExplicitValence() if explicit else atom.GetImplicitValence())


def _atom_features(atom: Chem.Atom) -> list[float]:
    hyb = HYBRIDIZATION_MAP.get(atom.GetHybridization(), 5)
    chiral = int(atom.GetChiralTag())
    return [
        float(atom.GetAtomicNum()) / 100.0,
        float(atom.GetTotalDegree()) / 6.0,
        float(atom.GetFormalCharge()) / 4.0,
        float(atom.GetTotalNumHs()) / 4.0,
        1.0 if atom.GetIsAromatic() else 0.0,
        1.0 if atom.IsInRing() else 0.0,
        float(atom.GetMass()) / 200.0,
        1.0 if hyb == 0 else 0.0,
        1.0 if hyb == 1 else 0.0,
        1.0 if hyb == 2 else 0.0,
        1.0 if hyb >= 3 else 0.0,
        1.0 if chiral > 0 else 0.0,
        float(_atom_valence(atom, explicit=True)) / 6.0,
        float(_atom_valence(atom, explicit=False)) / 4.0,
        1.0 if atom.GetAtomicNum() in {7, 8, 9, 15, 16, 17, 35, 53} else 0.0,
    ]


def _bond_features(bond: Chem.Bond) -> list[float]:
    btype = BOND_TYPE_MAP.get(bond.GetBondType(), 0)
    return [
        1.0 if btype == 0 else 0.0,
        1.0 if btype == 1 else 0.0,
        1.0 if btype == 2 else 0.0,
        1.0 if btype == 3 else 0.0,
        1.0 if bond.GetIsConjugated() else 0.0,
        1.0 if bond.IsInRing() else 0.0,
    ]


def _compute_rwpe(num_nodes: int, edge_index: torch.Tensor, k_steps: int = PE_DIM) -> torch.Tensor:
    """Compute Random-Walk Positional Encoding (diagonal of P^1 .. P^k)."""
    if num_nodes == 0:
        return torch.zeros((0, k_steps), dtype=torch.float32)
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    if edge_index.numel() > 0:
        src = edge_index[0].numpy()
        dst = edge_index[1].numpy()
        adj[src, dst] = 1.0
    deg = adj.sum(axis=1, keepdims=True)
    deg[deg == 0.0] = 1.0
    rw = adj / deg
    pe = np.zeros((num_nodes, k_steps), dtype=np.float32)
    cur = np.eye(num_nodes, dtype=np.float32)
    for step in range(k_steps):
        cur = cur @ rw
        pe[:, step] = np.diag(cur)
    return torch.from_numpy(pe)


def mol_to_pyg_data(
    mol: Chem.Mol,
    pos: list[list[float]] | None = None,
) -> Data:
    """Convert RDKit Mol into a PyG Data object with node features, edge features, and RWPE."""
    node_feats = [_atom_features(a) for a in mol.GetAtoms()]
    x = torch.tensor(node_feats, dtype=torch.float32)

    edges: list[list[int]] = []
    edge_attrs: list[list[float]] = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        edges.append([i, j])
        edge_attrs.append(bf)
        edges.append([j, i])
        edge_attrs.append(bf)

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float32)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    pe = _compute_rwpe(mol.GetNumAtoms(), edge_index, k_steps=PE_DIM)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, pe=pe)
    if pos is not None and len(pos) == mol.GetNumAtoms():
        data.pos = torch.tensor(pos, dtype=torch.float32)
    return data


def summarize_graph(mol: Chem.Mol) -> dict[str, Any]:
    """Return JSON-serializable molecular graph summary for frontend visualization."""
    atoms = [
        {
            "idx": int(a.GetIdx()),
            "symbol": a.GetSymbol(),
            "atomic_num": int(a.GetAtomicNum()),
            "formal_charge": int(a.GetFormalCharge()),
            "is_aromatic": bool(a.GetIsAromatic()),
            "in_ring": bool(a.IsInRing()),
            "hybridization": str(a.GetHybridization()),
        }
        for a in mol.GetAtoms()
    ]
    bonds = [
        {
            "idx": int(b.GetIdx()),
            "begin_atom_idx": int(b.GetBeginAtomIdx()),
            "end_atom_idx": int(b.GetEndAtomIdx()),
            "bond_type": str(b.GetBondType()),
            "is_conjugated": bool(b.GetIsConjugated()),
            "in_ring": bool(b.IsInRing()),
        }
        for b in mol.GetBonds()
    ]
    return {
        "num_nodes": len(atoms),
        "num_edges": len(bonds),
        "atoms": atoms,
        "bonds": bonds,
    }
