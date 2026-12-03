"""Integrated Gradients & GNNExplainer-style node/edge attributions for BioFusion-MoE."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from app.ml.inference import LoadedBioFusionCheckpoint
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data
from app.molecular.standardization import standardize_smiles


def compute_integrated_gradients_and_gnn_masks(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles: str,
    target: str = "hia_prob",
    steps: int = 16,
) -> dict[str, Any]:
    """Compute node-level Integrated Gradients and bond-level GNNExplainer edge sensitivity."""
    std = standardize_smiles(smiles)
    mol = std.mol
    if mol is None:
        return {"atom_scores": [], "bond_scores": []}
    canon_smiles = std.standardized_smiles

    include_mordred = bool(getattr(checkpoint, "include_mordred", False))
    feature_set = str(getattr(checkpoint, "feature_set", "v1"))
    num_conformers = int(getattr(checkpoint, "num_conformers", 2))
    resolved_target = {
        "hia": "hia_prob",
        "hia_binary": "hia_prob",
        "hob_20": "hob_20_prob",
        "hob_50": "hob_50_prob",
    }.get(target, target)
    model = checkpoint.model
    device = next(model.parameters()).device
    model.eval()

    data = mol_to_pyg_data(mol)
    raw_vec, _ = extract_tabular_feature_vector(
        mol, include_mordred=include_mordred, feature_set=feature_set
    )
    tab_norm = torch.tensor(
        checkpoint.preprocessor.transform(raw_vec.reshape(1, -1)), dtype=torch.float32, device=device
    )
    confs = generate_conformers(mol, num_conformers=num_conformers, optimize=False)
    conf_tensors = [
        [
            (
                torch.tensor(c["atomic_numbers"], dtype=torch.long),
                torch.tensor(c["coords"], dtype=torch.float32),
            )
            for c in confs
        ]
    ]

    x_orig = data.x.clone().detach().to(device)
    x_base = torch.zeros_like(x_orig)
    edge_attr_orig = data.edge_attr.clone().detach().to(device)
    pe = data.pe.clone().detach().to(device)
    edge_index = data.edge_index.clone().detach().to(device)
    batch_vec = torch.zeros(x_orig.size(0), dtype=torch.long, device=device)

    # Precompute non-graph modality embeddings so attribution focuses cleanly on graph features
    with torch.no_grad():
        seq_emb = model.sequence_encoder.encode_smiles([canon_smiles], device=device)
        conf_emb, _ = model.conformer_encoder(conf_tensors, device=device)
        tab_emb = model.tabular_encoder(tab_norm)

    total_grads = torch.zeros_like(x_orig)
    for step in range(1, steps + 1):
        alpha = float(step) / float(steps)
        x_interp = (x_base + alpha * (x_orig - x_base)).requires_grad_(True)
        g_emb = model.graph_encoder(x_interp, edge_index, edge_attr_orig, pe, batch_vec)
        fused, _ = model.fusion(
            {
                "sequence": seq_emb,
                "graph": g_emb,
                "conformer_3d": conf_emb,
                "tabular": tab_emb,
            }
        )
        biomoe_out = model.biomoe(fused)
        pk_out = model.pk_layer(biomoe_out["representation"], aux_outputs=biomoe_out["aux_outputs"])
        pred_out = model.heads(biomoe_out["representation"], pk_out)
        score = pred_out[resolved_target].sum()
        model.zero_grad()
        score.backward()
        if x_interp.grad is not None:
            total_grads += x_interp.grad.detach()

    avg_grads = total_grads / float(steps)
    ig_node = ((x_orig - x_base) * avg_grads).sum(dim=-1).detach().cpu().numpy()

    # GNNExplainer-style bond/edge importance via continuous edge mask gradient
    bond_scores: list[float] = []
    if edge_attr_orig.size(0) > 0:
        edge_mask = torch.ones((edge_attr_orig.size(0), 1), device=device, requires_grad=True)
        g_emb_e = model.graph_encoder(x_orig, edge_index, edge_attr_orig * edge_mask, pe, batch_vec)
        fused_e, _ = model.fusion(
            {
                "sequence": seq_emb,
                "graph": g_emb_e,
                "conformer_3d": conf_emb,
                "tabular": tab_emb,
            }
        )
        biomoe_e = model.biomoe(fused_e)
        pk_e = model.pk_layer(biomoe_e["representation"], aux_outputs=biomoe_e["aux_outputs"])
        pred_e = model.heads(biomoe_e["representation"], pk_e)
        model.zero_grad()
        pred_e[resolved_target].sum().backward()
        edge_grad = (
            edge_mask.grad.abs().squeeze(-1).detach().cpu().numpy()
            if edge_mask.grad is not None
            else np.zeros(edge_attr_orig.size(0))
        )
        # Edges are bidirectional (2 per RDKit bond)
        for b_idx in range(mol.GetNumBonds()):
            e0 = 2 * b_idx
            e1 = 2 * b_idx + 1
            val = float(0.5 * (edge_grad[e0] + edge_grad[e1])) if e1 < len(edge_grad) else 0.0
            bond_scores.append(val)

    return {
        "atom_scores": [float(v) for v in ig_node],
        "bond_scores": bond_scores,
    }
