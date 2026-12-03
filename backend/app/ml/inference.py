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

from app.core.device import DeviceInfo, resolve_device, run_with_adaptive_batches
from app.core.exceptions import ModelNotReadyError
from app.ml.models.biofusion_moe import BioFusionMoE
from app.ml.models.tabular_encoder import TabularPreprocessor
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data
from app.molecular.standardization import standardize_smiles
from app.uncertainty.calibration import apply_calibrator_spec, apply_temperature_scaling

_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def resolve_checkpoint_path(checkpoint_path: str | Path) -> Path:
    """Resolve checkpoint path safely across working directories (Windows/Linux/macOS)."""
    raw = Path(checkpoint_path)
    if ".." in raw.parts and not raw.is_absolute():
        raise ModelNotReadyError("Invalid relative checkpoint path containing parent traversal.")

    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append((Path.cwd() / raw).resolve())
        candidates.append((_BACKEND_ROOT / raw).resolve())

    for cand in candidates:
        if cand.is_file():
            return cand

    raise ModelNotReadyError(f"Model checkpoint not found: {checkpoint_path}")


class LoadedBioFusionCheckpoint:
    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        path = resolve_checkpoint_path(checkpoint_path)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise ModelNotReadyError(f"Failed to deserialize checkpoint '{path.name}': {exc}") from exc

        if not isinstance(payload, dict):
            raise ModelNotReadyError(f"Corrupt checkpoint '{path.name}': expected dict payload.")
        for required_key in ("model_state_dict", "model_config", "preprocessor"):
            if required_key not in payload:
                raise ModelNotReadyError(
                    f"Incompatible checkpoint '{path.name}': missing '{required_key}'."
                )

        self.checkpoint_path = path
        self.model_config: dict[str, Any] = dict(payload["model_config"])
        self.preprocessor = TabularPreprocessor.from_dict(payload["preprocessor"])
        self.decision_thresholds: dict[str, dict[str, float]] = payload.get(
            "decision_thresholds", {}
        ) or {}
        self.temperature_scalers: dict[str, float] = payload.get("temperature_scalers", {}) or {}
        self.calibrator_specs: dict[str, dict[str, Any]] = payload.get("calibrator_specs", {}) or {}
        self.calibration_report: dict[str, Any] = payload.get("calibration_report", {}) or {}
        self.num_conformers = int(payload.get("num_conformers") or 2)
        self.include_mordred = bool(
            payload.get("include_mordred", self.model_config.get("include_mordred", False))
        )
        self.feature_set = str(payload.get("feature_set", "v1"))
        raw_mods = payload.get("enabled_modalities")
        self.enabled_modalities: tuple[bool, bool, bool, bool] = (
            tuple(bool(x) for x in raw_mods)
            if isinstance(raw_mods, (list, tuple)) and len(raw_mods) == 4
            else (True, True, True, True)
        )
        self.continuous_hia_supported = bool(payload.get("continuous_hia_supported", False))
        self.continuous_hob_supported = bool(payload.get("continuous_hob_supported", False))
        self.train_smiles: list[str] = payload.get("train_smiles", []) or []
        self.train_embeddings: np.ndarray = np.asarray(
            payload.get("train_embeddings", []), dtype=np.float32
        )

        # Legacy checkpoints saved unmasked zero-filled HOB residuals; ignore those to
        # prevent fabricating invalid [0%, 100%] split-conformal intervals.
        self.val_residuals_hob_masked = bool(payload.get("val_residuals_hob_masked", False))
        raw_res = payload.get("val_residuals_hob", []) or []
        self.val_residuals_hob: list[float] = (
            [float(x) for x in raw_res if np.isfinite(x)]
            if self.val_residuals_hob_masked
            else []
        )
        raw_cal = payload.get("val_cal_scores_hia", []) or []
        self.val_cal_scores_hia: list[float] = [float(x) for x in raw_cal if np.isfinite(x)]
        raw_cal_h20 = payload.get("val_cal_scores_hob20", []) or []
        self.val_cal_scores_hob20: list[float] = [float(x) for x in raw_cal_h20 if np.isfinite(x)]
        self.has_trained_aleatoric_heads = bool(payload.get("has_trained_aleatoric_heads", False))
        self.hybrid_ensemble: dict[str, Any] | None = None
        hybrid_rel = payload.get("hybrid_artifact_relpath")
        if isinstance(hybrid_rel, str) and hybrid_rel and ".." not in Path(hybrid_rel).parts:
            hpath = (path.parent / hybrid_rel).resolve()
            if hpath.is_file():
                try:
                    import joblib

                    self.hybrid_ensemble = joblib.load(hpath)
                except Exception as exc:
                    raise ModelNotReadyError(
                        f"Failed to load hybrid ensemble sidecar '{hpath.name}': {exc}"
                    ) from exc

        self.device_info: DeviceInfo = resolve_device(device)
        try:
            excluded = {"include_mordred", "feature_set", "enabled_modalities"}
            init_kwargs = {k: v for k, v in self.model_config.items() if k not in excluded}
            self.model = BioFusionMoE(**init_kwargs)
            self.model.load_state_dict(payload["model_state_dict"], strict=True)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Checkpoint architecture mismatch in '{path.name}': {exc}"
            ) from exc

        self.model.to(self.device_info.torch_device)
        self.model.eval()
        # Dropout toggling is global to the module, so serialize inference per
        # checkpoint when the same instance is shared across request threads.
        self.inference_lock = threading.Lock()


_CHECKPOINT_CACHE: OrderedDict[tuple[str, str], tuple[float, LoadedBioFusionCheckpoint]] = OrderedDict()
_CHECKPOINT_CACHE_LOCK = threading.Lock()
_CHECKPOINT_CACHE_SIZE = 4


def load_checkpoint(
    checkpoint_path: str | Path,
    device: str | None = None,
) -> LoadedBioFusionCheckpoint:
    """Load a checkpoint once per (process, device) and reuse it until the file changes."""
    path = resolve_checkpoint_path(checkpoint_path)
    mtime = path.stat().st_mtime
    device_key = resolve_device(device).resolved
    cache_key = (str(path), device_key)
    with _CHECKPOINT_CACHE_LOCK:
        cached = _CHECKPOINT_CACHE.get(cache_key)
        if cached is not None and cached[0] == mtime:
            _CHECKPOINT_CACHE.move_to_end(cache_key)
            return cached[1]
    checkpoint = LoadedBioFusionCheckpoint(path, device=device_key)
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE[cache_key] = (mtime, checkpoint)
        _CHECKPOINT_CACHE.move_to_end(cache_key)
        while len(_CHECKPOINT_CACHE) > _CHECKPOINT_CACHE_SIZE:
            _CHECKPOINT_CACHE.popitem(last=False)
    return checkpoint


def clear_checkpoint_cache() -> None:
    with _CHECKPOINT_CACHE_LOCK:
        _CHECKPOINT_CACHE.clear()


class _FeatureCache:
    """Bounded process-local cache for deterministic molecular featurization.

    Conformer generation (ETKDGv3) and descriptor extraction are the dominant
    per-request cost and are fully determined by the standardized molecule, so
    repeated analyses reuse them. Graph objects are cloned on read because PyG
    batching mutates its inputs.
    """

    def __init__(self, max_entries: int = 512) -> None:
        self._entries: OrderedDict[str, tuple[Any, list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = max_entries

    def get(
        self,
        smiles: str,
        num_conformers: int = 2,
        include_mordred: bool = False,
        feature_set: str = "v1",
    ) -> tuple[Any, list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
        try:
            std = standardize_smiles(smiles)
            canonical = std.standardized_smiles
            mol = std.mol
        except Exception:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES at inference: {smiles}")
            canonical = Chem.MolToSmiles(mol)

        if mol is None:
            raise ValueError(f"Invalid SMILES at inference: {smiles}")

        key = f"{canonical}|{num_conformers}|{int(include_mordred)}|{feature_set}"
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
        if feature_set != "v1":
            tab_vec, _ = extract_tabular_feature_vector(
                mol, include_mordred=include_mordred, feature_set=feature_set
            )
        else:
            tab_vec, _ = extract_tabular_feature_vector(mol, include_mordred=include_mordred)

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


def _prepare_model_inputs(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles_list: list[str],
    phys_params: list[list[float]] | None,
) -> list[dict[str, Any]]:
    num_conformers = int(getattr(checkpoint, "num_conformers", 2))
    include_mordred = bool(getattr(checkpoint, "include_mordred", False))
    feature_set = str(getattr(checkpoint, "feature_set", "v1"))
    items: list[dict[str, Any]] = []
    raw_tabs: list[np.ndarray] = []

    for idx, smi in enumerate(smiles_list):
        try:
            std_smi = standardize_smiles(smi).standardized_smiles
        except Exception:
            std_smi = smi
        if include_mordred or feature_set != "v1":
            graph, conformer_arrays, tab_vec = _FEATURE_CACHE.get(
                std_smi,
                num_conformers=num_conformers,
                include_mordred=include_mordred,
                feature_set=feature_set,
            )
        else:
            graph, conformer_arrays, tab_vec = _FEATURE_CACHE.get(
                std_smi,
                num_conformers=num_conformers,
            )

        conf_tensors = [
            (
                torch.tensor(atomic_numbers, dtype=torch.long),
                torch.tensor(coords, dtype=torch.float32),
            )
            for atomic_numbers, coords in conformer_arrays
        ]
        raw_tabs.append(tab_vec)
        items.append(
            {
                "input_smiles": smi,
                "standardized_smiles": std_smi,
                "graph": graph,
                "conformers": conf_tensors,
                "raw_tab": tab_vec,
                "phys": phys_params[idx] if phys_params is not None and idx < len(phys_params) else None,
            }
        )

    tab_norm = checkpoint.preprocessor.transform(np.vstack(raw_tabs).astype(np.float32))
    for idx, item in enumerate(items):
        item["tab_norm"] = tab_norm[idx]
    return items


def _ensure_model_on_device(model: Any, target_device: torch.device) -> None:
    if isinstance(model, torch.nn.Module):
        try:
            cur = next(model.parameters()).device
        except StopIteration:
            cur = target_device
        if cur != target_device:
            model.to(target_device)


def predict_with_biofusion(
    checkpoint: LoadedBioFusionCheckpoint,
    smiles_list: list[str],
    phys_params: list[list[float]] | None = None,
    use_mc_dropout: bool = True,
    mc_samples: int = 8,
    available_modalities: tuple[bool, bool, bool, bool] = (True, True, True, True),
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run multimodal BioFusion-MoE inference with MC-Dropout epistemic uncertainty and calibration."""
    if not smiles_list:
        return []

    items = _prepare_model_inputs(checkpoint, smiles_list, phys_params)
    model = checkpoint.model
    device_info = (
        resolve_device(device)
        if device is not None
        else getattr(checkpoint, "device_info", resolve_device())
    )
    temperature_scalers: dict[str, float] = getattr(checkpoint, "temperature_scalers", {}) or {}
    calibrator_specs: dict[str, dict[str, Any]] = getattr(checkpoint, "calibrator_specs", {}) or {}
    has_trained_aleatoric = bool(getattr(checkpoint, "has_trained_aleatoric_heads", False))
    cont_hia_supported = bool(getattr(checkpoint, "continuous_hia_supported", False))
    cont_hob_supported = bool(getattr(checkpoint, "continuous_hob_supported", False))
    ckpt_modalities = tuple(getattr(checkpoint, "enabled_modalities", (True, True, True, True)))
    effective_modalities = tuple(bool(a and b) for a, b in zip(available_modalities, ckpt_modalities))
    decision_thresholds = getattr(checkpoint, "decision_thresholds", {}) or {}
    t_hia = float(decision_thresholds.get("hia_binary", {}).get("threshold", 0.5))
    t_hob20 = float(decision_thresholds.get("hob_20", {}).get("threshold", 0.5))
    t_hob50 = float(decision_thresholds.get("hob_50", {}).get("threshold", 0.5))
    t_temp_hia = float(temperature_scalers.get("hia_binary", 1.0))
    t_temp_hob20 = float(temperature_scalers.get("hob_20", 1.0))
    t_temp_hob50 = float(temperature_scalers.get("hob_50", 1.0))
    cal_applied = bool(
        any(
            (calibrator_specs.get(ep, {}).get("method") not in (None, "none"))
            and (
                calibrator_specs.get(ep, {}).get("method") != "temperature"
                or abs(float(calibrator_specs.get(ep, {}).get("temperature", 1.0)) - 1.0) > 1e-4
            )
            for ep in ("hia_binary", "hob_20", "hob_50")
        )
        or any(abs(t - 1.0) > 1e-4 for t in (t_temp_hia, t_temp_hob20, t_temp_hob50))
    )

    def _apply_cal(ep: str, val: float, legacy_temp: float) -> float:
        spec = calibrator_specs.get(ep)
        if spec:
            return float(apply_calibrator_spec(np.array([val], dtype=float), spec)[0])
        return apply_temperature_scaling(val, legacy_temp) if legacy_temp != 1.0 else val

    def _run_chunk(chunk: list[dict[str, Any]], run_dev: torch.device) -> list[dict[str, Any]]:
        _ensure_model_on_device(model, run_dev)
        bsz = len(chunk)
        chunk_smiles = [it["standardized_smiles"] for it in chunk]
        graphs = [it["graph"].clone() for it in chunk]
        conf_batches = [it["conformers"] for it in chunk]
        tab_tensor = torch.tensor(
            np.stack([it["tab_norm"] for it in chunk], axis=0),
            dtype=torch.float32,
            device=run_dev,
        )
        graph_batch = Batch.from_data_list(graphs).to(run_dev)
        has_phys = all(it["phys"] is not None for it in chunk)
        phys_tensor = (
            torch.tensor([it["phys"] for it in chunk], dtype=torch.float32, device=run_dev)
            if has_phys
            else None
        )
        mod_mask = (
            torch.tensor(effective_modalities, dtype=torch.bool, device=run_dev)
            .unsqueeze(0)
            .expand(bsz, -1)
        )

        model.eval()
        with torch.no_grad():
            det_out = model(
                smiles_list=chunk_smiles if effective_modalities[0] else None,
                graph_batch=graph_batch if effective_modalities[1] else None,
                conformer_batches=conf_batches if effective_modalities[2] else None,
                tabular_x=tab_tensor if effective_modalities[3] else None,
                phys_params=phys_tensor,
                modality_mask=mod_mask,
            )

        if use_mc_dropout and mc_samples > 1:
            for m in model.modules():
                if isinstance(m, torch.nn.Dropout):
                    m.train()
            with torch.no_grad():
                mc_out = model(
                    smiles_list=(
                        [s for s in chunk_smiles for _ in range(mc_samples)]
                        if effective_modalities[0]
                        else None
                    ),
                    graph_batch=(
                        Batch.from_data_list([g.clone() for g in graphs for _ in range(mc_samples)]).to(run_dev)
                        if effective_modalities[1]
                        else None
                    ),
                    conformer_batches=(
                        [c for c in conf_batches for _ in range(mc_samples)]
                        if effective_modalities[2]
                        else None
                    ),
                    tabular_x=(
                        tab_tensor.repeat_interleave(mc_samples, dim=0)
                        if effective_modalities[3]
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
            hia_all = mc_out["predictions"]["hia_prob"].detach().cpu().reshape(bsz, mc_samples).numpy()
            hob_prob_all = mc_out["predictions"]["hob_20_prob"].detach().cpu().reshape(bsz, mc_samples).numpy()
            hob_all = (
                mc_out["predictions"]["hob_continuous_pct"]
                .detach()
                .cpu()
                .reshape(bsz, mc_samples)
                .numpy()
            )
            epistemic_hia = hia_all.std(axis=1)
            epistemic_hob_prob = hob_prob_all.std(axis=1)
            epistemic_hob = hob_all.std(axis=1)
        else:
            epistemic_hia = np.zeros(bsz, dtype=np.float32)
            epistemic_hob_prob = np.zeros(bsz, dtype=np.float32)
            epistemic_hob = np.zeros(bsz, dtype=np.float32)

        preds = det_out["predictions"]
        pk = det_out["pk_factors"]
        biomoe = det_out["biomoe"]
        embeddings = det_out["fused_embedding"].detach().cpu().numpy()
        per_sample_mod = det_out.get("modality_weights_per_sample")
        hybrid_cfg = getattr(checkpoint, "hybrid_ensemble", None)
        hybrid_ep_probs: dict[str, np.ndarray] = {}
        if isinstance(hybrid_cfg, dict) and effective_modalities[3]:
            raw_mat = np.stack([it["raw_tab"] for it in chunk], axis=0).astype(np.float32)
            for ep_key, neural_key in (("hia_binary", "hia_prob"), ("hob_20", "hob_20_prob")):
                ep_spec = hybrid_cfg.get(ep_key)
                if not ep_spec:
                    continue
                w_spec = ep_spec["weights"]
                p_nn = np.array(
                    [
                        _apply_cal(ep_key, float(preds[neural_key][idx].item()), t_temp_hia if ep_key == "hia_binary" else t_temp_hob20)
                        for idx in range(bsz)
                    ],
                    dtype=float,
                )
                p_cb_raw = ep_spec["catboost"].predict_proba(raw_mat)[:, 1]
                p_cb = apply_calibrator_spec(p_cb_raw, ep_spec.get("cb_calibrator"))
                p_brf_raw = ep_spec["balanced_rf"].predict_proba(raw_mat)[:, 1]
                p_brf = apply_calibrator_spec(p_brf_raw, ep_spec.get("brf_calibrator"))
                blended = (
                    float(w_spec["biofusion"]) * p_nn
                    + float(w_spec["catboost"]) * p_cb
                    + float(w_spec["balanced_rf"]) * p_brf
                )
                hybrid_ep_probs[ep_key] = np.clip(
                    apply_calibrator_spec(blended, ep_spec.get("ensemble_calibrator")),
                    1e-6,
                    1.0 - 1e-6,
                )

        chunk_results: list[dict[str, Any]] = []
        for i in range(bsz):
            p20_raw = float(preds["hob_20_prob"][i].item())
            p50_raw = min(float(preds["hob_50_prob"][i].item()), p20_raw)
            hia_raw = float(preds["hia_prob"][i].item())

            p20 = float(hybrid_ep_probs["hob_20"][i]) if "hob_20" in hybrid_ep_probs else _apply_cal("hob_20", p20_raw, t_temp_hob20)
            p50_cal = _apply_cal("hob_50", p50_raw, t_temp_hob50)
            p50 = min(p50_cal, p20)
            hia_prob = float(hybrid_ep_probs["hia_binary"][i]) if "hia_binary" in hybrid_ep_probs else _apply_cal("hia_binary", hia_raw, t_temp_hia)

            hob20_binary = int(p20 >= t_hob20)
            hob50_binary = int(p50 >= t_hob50 and hob20_binary == 1)

            mod_weights = (
                per_sample_mod[i]
                if isinstance(per_sample_mod, list) and i < len(per_sample_mod)
                else det_out["modality_weights"]
            )
            aleatoric_hia = (
                round(float(preds["hia_aleatoric_std"][i].item()), 4)
                if has_trained_aleatoric
                else None
            )
            aleatoric_hob = (
                round(float(preds["hob_aleatoric_std"][i].item()), 4)
                if has_trained_aleatoric
                else None
            )
            hia_cont_val = (
                round(float(preds["hia_continuous_pct"][i].item()), 2)
                if cont_hia_supported
                else None
            )
            hob_cont_val = (
                round(float(preds["hob_continuous_pct"][i].item()), 2)
                if cont_hob_supported
                else None
            )

            chunk_results.append(
                {
                    "smiles": chunk[i]["input_smiles"],
                    "standardized_smiles": chunk[i]["standardized_smiles"],
                    "outputs": {
                        "hia_prob": round(hia_prob, 4),
                        "hia_prob_uncalibrated": round(hia_raw, 4),
                        "hia_binary": int(hia_prob >= t_hia),
                        "hia_continuous_pct": hia_cont_val,
                        "hob_continuous_pct": hob_cont_val,
                        "continuous_hia_supported": cont_hia_supported,
                        "continuous_hob_supported": cont_hob_supported,
                        "continuous_hia_status": (
                            "supported" if cont_hia_supported else "unavailable_insufficient_continuous_labels"
                        ),
                        "continuous_hob_status": (
                            "supported" if cont_hob_supported else "unavailable_insufficient_continuous_labels"
                        ),
                        "hob_20_prob": round(p20, 4),
                        "hob_20_binary": hob20_binary,
                        "hob_50_prob": round(p50, 4),
                        "hob_50_binary": hob50_binary,
                        "solubility_logs": round(float(preds["solubility_logs"][i].item()), 3),
                        "permeability_logpapp": round(float(preds["permeability_logpapp"][i].item()), 3),
                        "pgp_inhibition_prob": round(float(preds["pgp_prob"][i].item()), 4),
                        "metabolism_prob": round(float(preds["metabolism_prob"][i].item()), 4),
                        "decision_thresholds": {
                            "hia_binary": round(t_hia, 4),
                            "hob_20": round(t_hob20, 4),
                            "hob_50": round(t_hob50, 4),
                        },
                        "calibration_applied": cal_applied,
                    },
                    "pk_factors": {
                        "fa": round(float(pk["fa"][i].item()), 4),
                        "fg": round(float(pk["fg"][i].item()), 4),
                        "fh": round(float(pk["fh"][i].item()), 4),
                        "f_total": round(float(pk["f_total"][i].item()), 4),
                        "mechanistic_latent_unvalidated": not (cont_hia_supported and cont_hob_supported),
                        "disclaimer": pk["disclaimer"],
                    },
                    "biomoe_weights": {
                        "utilization": {
                            k: round(float(biomoe["routing_probs"][i, idx].item()), 4)
                            for idx, k in enumerate(biomoe["expert_utilization"].keys())
                        },
                        "expert_validation_status": biomoe["expert_validation_status"],
                    },
                    "modality_weights": mod_weights,
                    "uncertainty_raw": {
                        "epistemic_hia_std": round(float(epistemic_hia[i]), 4),
                        "epistemic_hob_prob_std": round(float(epistemic_hob_prob[i]), 4),
                        "epistemic_hob_std": round(float(epistemic_hob[i]), 4) if cont_hob_supported else None,
                        "aleatoric_hia_std": aleatoric_hia,
                        "aleatoric_hob_std": aleatoric_hob,
                        "aleatoric_status": (
                            "trained" if has_trained_aleatoric else "unavailable_untrained"
                        ),
                        "calibration_applied": cal_applied,
                    },
                    "runtime": {
                        "execution_device": run_dev.type,
                        "conformer_mode": "etkdgv3_unoptimized_inference",
                        "num_conformers": int(getattr(checkpoint, "num_conformers", 2)),
                    },
                    "embedding": embeddings[i].tolist(),
                }
            )
        return chunk_results

    with checkpoint.inference_lock:
        results, active_dev = run_with_adaptive_batches(items, _run_chunk, device_info)
        for item in results:
            item["runtime"]["execution_device"] = active_dev
    return results
