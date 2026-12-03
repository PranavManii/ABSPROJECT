"""Model inference engine loading BioFusion-MoE checkpoints & running uncertainty-aware predictions."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from app.core.exceptions import ModelNotReadyError
from app.ml.models.biofusion_moe import BioFusionMoE
from app.ml.models.tabular_encoder import TabularPreprocessor
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data


class LoadedBioFusionCheckpoint:
    def __init__(self, checkpoint_path: str | Path) -> None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise ModelNotReadyError(f"Model checkpoint not found: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.model_config = payload["model_config"]
        self.preprocessor = TabularPreprocessor.from_dict(payload["preprocessor"])
        self.decision_thresholds: dict[str, dict[str, float]] = payload.get(
            "decision_thresholds", {}
        )
        self.num_conformers = int(payload.get("num_conformers", 2))
        self.train_smiles: list[str] = payload.get("train_smiles", [])
        self.train_embeddings: np.ndarray = np.asarray(payload.get("train_embeddings", []), dtype=np.float32)
        self.val_residuals_hob: list[float] = payload.get("val_residuals_hob", [])

        self.model = BioFusionMoE(**self.model_config)
        self.model.load_state_dict(payload["model_state_dict"])
        self.model.eval()
        # Dropout toggling is global to the module, so serialize inference per
        # checkpoint when the same instance is shared across request threads.
        self.inference_lock = threading.Lock()


_CHECKPOINT_CACHE: OrderedDict[str, tuple[float, LoadedBioFusionCheckpoint]] = OrderedDict()
_CHECKPOINT_CACHE_LOCK = threading.Lock()
_CHECKPOINT_CACHE_SIZE = 4


def load_checkpoint(checkpoint_path: str | Path) -> LoadedBioFusionCheckpoint:
    """Load a checkpoint once per process and reuse it until the file changes."""
    path = Path(checkpoint_path).resolve()
    if not path.exists():
        raise ModelNotReadyError(f"Model checkpoint not found: {path}")
    mtime = path.stat().st_mtime
    with _CHECKPOINT_CACHE_LOCK:
        cached = _CHECKPOINT_CACHE.get(str(path))
        if cached is not None and cached[0] == mtime:
            _CHECKPOINT_CACHE.move_to_end(str(path))
            return cached[1]
    checkpoint = LoadedBioFusionCheckpoint(path)
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE[str(path)] = (mtime, checkpoint)
        _CHECKPOINT_CACHE.move_to_end(str(path))
        while len(_CHECKPOINT_CACHE) > _CHECKPOINT_CACHE_SIZE:
            _CHECKPOINT_CACHE.popitem(last=False)
    return checkpoint


def clear_checkpoint_cache() -> None:
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE.clear()


class _FeatureCache:
    """Bounded process-local cache for deterministic molecular featurization.

    Conformer generation (ETKDGv3) and descriptor extraction are the dominant
    per-request cost and are fully determined by the molecule, so repeated
    analyses of the same structure can reuse them. Graph objects are cloned on
    read because PyG batching mutates its inputs.
    """

    def __init__(self, max_entries: int = 512) -> None:
        self._entries: OrderedDict[str, tuple[Any, list[np.ndarray], np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries

    def get(
        self, smiles: str, num_conformers: int = 2
    ) -> tuple[Any, list[np.ndarray], np.ndarray]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES at inference: {smiles}")
        canonical = Chem.MolToSmiles(mol)
        key = f"{canonical}|{num_conformers}"
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                graph, conformer_arrays, tab_vec = cached
                return graph.clone(), conformer_arrays, tab_vec

        graph = mol_to_pyg_data(mol)
        confs = generate_conformers(mol, num_conformers=num_conformers, optimize=False)
        conformer_arrays = [
            (
                np.asarray(c["atomic_numbers"], dtype=np.int64),
                np.asarray(c["coords"], dtype=np.float32),
            )
            for c in confs
        ]
        tab_vec, _ = extract_tabular_feature_vector(mol)

        with self._lock:
            self._entries[key] = (graph, conformer_arrays, tab_vec)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return graph.clone(), conformer_arrays, tab_vec


_FEATURE_CACHE = _FeatureCache()


def clear_feature_cache() -> None:
    """Clear cached molecular featurizations (useful for tests and memory reclamation)."""
    global _FEATURE_CACHE
    _FEATURE_CACHE = _FeatureCache()


def predict_with_biofusion(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles_list: list[str],
    phys_params: list[list[float]] | None = None,
    use_mc_dropout: bool = True,
    mc_samples: int = 8,
    available_modalities: tuple[bool, bool, bool, bool] = (True, True, True, True),
) -> list[dict[str, Any]]:
    """Run multimodal BioFusion-MoE inference with MC-Dropout epistemic + heteroscedastic aleatoric uncertainty."""
    graphs = []
    conformer_batches: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    tab_rows: list[np.ndarray] = []

    for smi in smiles_list:
        graph, conformer_arrays, tab_vec = _FEATURE_CACHE.get(
            smi, num_conformers=checkpoint.num_conformers
        )
        graphs.append(graph)
        conformer_batches.append(
            [
                (
                    torch.tensor(atomic_numbers, dtype=torch.long),
                    torch.tensor(coords, dtype=torch.float32),
                )
                for atomic_numbers, coords in conformer_arrays
            ]
        )
        tab_rows.append(tab_vec)

    tab_norm = checkpoint.preprocessor.transform(np.vstack(tab_rows).astype(np.float32))
    tab_tensor = torch.tensor(tab_norm, dtype=torch.float32)
    graph_batch = Batch.from_data_list(graphs)
    phys_tensor = (
        torch.tensor(phys_params, dtype=torch.float32) if phys_params is not None else None
    )

    bsz = len(smiles_list)
    mod_mask = torch.tensor(available_modalities, dtype=torch.bool).unsqueeze(0).expand(bsz, -1)

    model = checkpoint.model
    with checkpoint.inference_lock:
        model.eval()
        with torch.no_grad():
            det_out = model(
                smiles_list=smiles_list if available_modalities[0] else None,
                graph_batch=graph_batch if available_modalities[1] else None,
                conformer_batches=conformer_batches if available_modalities[2] else None,
                tabular_x=tab_tensor if available_modalities[3] else None,
                phys_params=phys_tensor,
                modality_mask=mod_mask,
            )

        # Epistemic uncertainty estimation via MC Dropout passes.
        # Repeating the batch and running one forward pass is equivalent to S
        # sequential passes (dropout masks differ per batch element) but avoids
        # Python/dispatch overhead for small requests.
        epistemic_hia: np.ndarray
        epistemic_hob: np.ndarray
        if use_mc_dropout and mc_samples > 1:
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.train()
            with torch.no_grad():
                mc_out = model(
                    smiles_list=(
                        [s for s in smiles_list for _ in range(mc_samples)]
                        if available_modalities[0]
                        else None
                    ),
                    graph_batch=(
                        Batch.from_data_list([g for g in graphs for _ in range(mc_samples)])
                        if available_modalities[1]
                        else None
                    ),
                    conformer_batches=(
                        [c for c in conformer_batches for _ in range(mc_samples)]
                        if available_modalities[2]
                        else None
                    ),
                    tabular_x=(
                        tab_tensor.repeat_interleave(mc_samples, dim=0)
                        if available_modalities[3]
                        else None
                    ),
                    phys_params=(
                        phys_tensor.repeat_interleave(mc_samples, dim=0)
                        if phys_tensor is not None
                        else None
                    ),
                    modality_mask=mod_mask.repeat_interleave(mc_samples, dim=0),
                )
            model.eval()
            hia_all = mc_out["predictions"]["hia_prob"].reshape(bsz, mc_samples).numpy()
            hob_all = (
                mc_out["predictions"]["hob_continuous_pct"]
                .reshape(bsz, mc_samples)
                .numpy()
            )
            epistemic_hia = hia_all.std(axis=1)
            epistemic_hob = hob_all.std(axis=1)
        else:
            epistemic_hia = np.zeros(bsz, dtype=np.float32)
            epistemic_hob = np.zeros(bsz, dtype=np.float32)

    preds = det_out["predictions"]
    pk = det_out["pk_factors"]
    biomoe = det_out["biomoe"]
    embeddings = det_out["fused_embedding"].numpy()

    results: list[dict[str, Any]] = []
    t_hia = float(checkpoint.decision_thresholds.get("hia_binary", {}).get("threshold", 0.5))
    t_hob20 = float(checkpoint.decision_thresholds.get("hob_20", {}).get("threshold", 0.5))
    t_hob50 = float(checkpoint.decision_thresholds.get("hob_50", {}).get("threshold", 0.5))
    for i in range(bsz):
        p20 = float(preds["hob_20_prob"][i].item())
        p50 = min(float(preds["hob_50_prob"][i].item()), p20)
        hia_prob = float(preds["hia_prob"][i].item())
        hob20_binary = int(p20 >= t_hob20)
        # HOB > 50% is a subset of HOB > 20%: never emit an inconsistent pair.
        hob50_binary = int(p50 >= t_hob50 and hob20_binary == 1)
        results.append(
            {
                "smiles": smiles_list[i],
                "outputs": {
                    "hia_prob": round(hia_prob, 4),
                    "hia_binary": int(hia_prob >= t_hia),
                    "hia_continuous_pct": round(float(preds["hia_continuous_pct"][i].item()), 2),
                    "hob_continuous_pct": round(float(preds["hob_continuous_pct"][i].item()), 2),
                    "hob_20_prob": round(p20, 4),
                    "hob_20_binary": hob20_binary,
                    "hob_50_prob": round(p50, 4),
                    "hob_50_binary": hob50_binary,
                    "solubility_logs": round(float(preds["solubility_logs"][i].item()), 3),
                    "permeability_logpapp": round(float(preds["permeability_logpapp"][i].item()), 3),
                    "pgp_inhibition_prob": round(float(preds["pgp_prob"][i].item()), 4),
                    "metabolism_prob": round(float(preds["metabolism_prob"][i].item()), 4),
                },
                "pk_factors": {
                    "fa": round(float(pk["fa"][i].item()), 4),
                    "fg": round(float(pk["fg"][i].item()), 4),
                    "fh": round(float(pk["fh"][i].item()), 4),
                    "f_total": round(float(pk["f_total"][i].item()), 4),
                    "disclaimer": pk["disclaimer"],
                },
                "biomoe_weights": {
                    "utilization": {
                        k: round(float(biomoe["routing_probs"][i, idx].item()), 4)
                        for idx, k in enumerate(biomoe["expert_utilization"].keys())
                    },
                    "expert_validation_status": biomoe["expert_validation_status"],
                },
                "modality_weights": det_out["modality_weights"],
                "uncertainty_raw": {
                    "epistemic_hia_std": round(float(epistemic_hia[i]), 4),
                    "epistemic_hob_std": round(float(epistemic_hob[i]), 4),
                    "aleatoric_hia_std": round(float(preds["hia_aleatoric_std"][i].item()), 4),
                    "aleatoric_hob_std": round(float(preds["hob_aleatoric_std"][i].item()), 4),
                },
                "embedding": embeddings[i].tolist(),
            }
        )
    return results
