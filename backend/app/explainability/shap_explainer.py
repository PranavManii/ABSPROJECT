"""SHAP explanations for BioFusion-MoE tabular branch and baseline tree models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
import torch

from app.ml.inference import LoadedBioFusionCheckpoint
from app.molecular.descriptors import CORE_PHYSICOCHEMICAL_NAMES, extract_tabular_feature_vector
from app.molecular.standardization import standardize_smiles


def compute_tabular_shap_for_biofusion(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles: str,
    target: str = "hia_prob",
    nsamples: int = 40,
) -> list[dict[str, Any]]:
    """Compute KernelSHAP attributions over surviving core physicochemical descriptors for BioFusion-MoE."""
    std = standardize_smiles(smiles)
    mol = std.mol
    if mol is None:
        return []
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
    raw_vec, feat_names = extract_tabular_feature_vector(
        mol, include_mordred=include_mordred, feature_set=feature_set
    )
    norm_vec = checkpoint.preprocessor.transform(raw_vec.reshape(1, -1))

    keep_mask = checkpoint.preprocessor.keep_mask_
    if keep_mask is not None and len(keep_mask) == len(feat_names):
        kept_orig_indices = [idx for idx, kept in enumerate(keep_mask) if kept]
    else:
        kept_orig_indices = list(range(norm_vec.shape[1]))

    core_count = len(CORE_PHYSICOCHEMICAL_NAMES)
    surviving_core_pairs = [
        (transformed_idx, orig_idx)
        for transformed_idx, orig_idx in enumerate(kept_orig_indices)
        if orig_idx < core_count
    ]
    if not surviving_core_pairs:
        return []

    core_t_indices = [pair[0] for pair in surviving_core_pairs]
    num_core = len(core_t_indices)

    # Keep background small and fast around zero-mean standardized reference
    background = np.zeros((1, num_core), dtype=np.float32)

    from app.molecular.conformers import generate_conformers
    from app.molecular.graph_builder import mol_to_pyg_data
    from torch_geometric.data import Batch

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

    model = checkpoint.model
    device = next(model.parameters()).device
    model.eval()
    base_graph = mol_to_pyg_data(mol)

    def predict_fn(core_mat: np.ndarray) -> np.ndarray:
        bsz = core_mat.shape[0]
        full_mat = np.repeat(norm_vec, bsz, axis=0)
        full_mat[:, core_t_indices] = core_mat
        tab_t = torch.tensor(full_mat, dtype=torch.float32, device=device)
        gb = Batch.from_data_list([base_graph.clone() for _ in range(bsz)]).to(device)
        cb = conf_tensors * bsz
        with torch.no_grad():
            out = model(
                smiles_list=[canon_smiles] * bsz,
                graph_batch=gb,
                conformer_batches=cb,
                tabular_x=tab_t,
            )
        return out["predictions"][resolved_target].detach().cpu().numpy()

    explainer = shap.KernelExplainer(predict_fn, background)
    shap_vals = explainer.shap_values(norm_vec[:, core_t_indices], nsamples=nsamples, silent=True)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    sv = np.asarray(shap_vals).reshape(-1)

    items = []
    for sv_idx, (_, orig_idx) in enumerate(surviving_core_pairs):
        if sv_idx >= len(sv):
            break
        items.append(
            {
                "feature": feat_names[orig_idx],
                "shap_value": round(float(sv[sv_idx]), 5),
                "abs_importance": round(float(abs(sv[sv_idx])), 5),
                "raw_value": round(float(raw_vec[orig_idx]), 4),
                "association_note": "Statistical association (SHAP); does not imply standalone causal mechanism.",
            }
        )
    items.sort(key=lambda x: x["abs_importance"], reverse=True)
    return items[:15]
