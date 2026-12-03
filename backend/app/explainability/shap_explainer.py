"""SHAP explanations for BioFusion-MoE tabular branch and baseline tree models."""

from __future__ import annotations

from typing import Any

import numpy as np
import shap
import torch
from rdkit import Chem

from app.ml.inference import LoadedBioFusionCheckpoint
from app.molecular.descriptors import CORE_PHYSICOCHEMICAL_NAMES, extract_tabular_feature_vector


def compute_tabular_shap_for_biofusion(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles: str,
    target: str = "hia_prob",
    nsamples: int = 40,
) -> list[dict[str, Any]]:
    """Compute KernelSHAP attributions over core physicochemical descriptors for BioFusion-MoE."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    raw_vec, feat_names = extract_tabular_feature_vector(mol)
    norm_vec = checkpoint.preprocessor.transform(raw_vec.reshape(1, -1))
    num_core = min(len(CORE_PHYSICOCHEMICAL_NAMES), norm_vec.shape[1])

    # Keep background small and fast around zero-mean standardized reference
    background = np.zeros((1, norm_vec.shape[1]), dtype=np.float32)

    from app.molecular.conformers import generate_conformers
    from app.molecular.graph_builder import mol_to_pyg_data
    from torch_geometric.data import Batch

    confs = generate_conformers(mol, num_conformers=1, optimize=False)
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
    model.eval()

    def predict_fn(core_mat: np.ndarray) -> np.ndarray:
        bsz = core_mat.shape[0]
        full_mat = np.repeat(norm_vec, bsz, axis=0)
        full_mat[:, :num_core] = core_mat
        tab_t = torch.tensor(full_mat, dtype=torch.float32)
        gb = Batch.from_data_list([mol_to_pyg_data(mol)] * bsz)
        cb = conf_tensors * bsz
        with torch.no_grad():
            out = model(
                smiles_list=[smiles] * bsz,
                graph_batch=gb,
                conformer_batches=cb,
                tabular_x=tab_t,
            )
        return out["predictions"][target].cpu().numpy()

    explainer = shap.KernelExplainer(predict_fn, background[:, :num_core])
    shap_vals = explainer.shap_values(norm_vec[:, :num_core], nsamples=nsamples, silent=True)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    sv = np.asarray(shap_vals).reshape(-1)

    # Map surviving feature names after variance filter
    keep_mask = checkpoint.preprocessor.keep_mask_
    if keep_mask is not None:
        kept_names = [n for n, k in zip(feat_names, keep_mask) if k]
    else:
        kept_names = feat_names

    items = []
    for idx in range(min(num_core, len(sv))):
        fname = kept_names[idx] if idx < len(kept_names) else f"feature_{idx}"
        items.append(
            {
                "feature": fname,
                "shap_value": round(float(sv[idx]), 5),
                "abs_importance": round(float(abs(sv[idx])), 5),
                "raw_value": round(float(raw_vec[idx]), 4),
                "association_note": "Statistical association (SHAP); does not imply standalone causal mechanism.",
            }
        )
    items.sort(key=lambda x: x["abs_importance"], reverse=True)
    return items[:15]
