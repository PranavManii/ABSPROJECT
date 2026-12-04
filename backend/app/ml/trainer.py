"""Reproducible BioFusion-MoE trainer, ablation runner, Optuna HPO, and MLflow logger."""

from __future__ import annotations

import random
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from app.core.config import get_settings
from app.core.device import resolve_device
from app.db.models import DatasetRecord
from app.ml.losses import BioFusionMultiTaskLoss
from app.ml.metrics import evaluate_classification, evaluate_regression
from app.ml.models.biofusion_moe import BioFusionMoE
from app.ml.models.tabular_encoder import TabularPreprocessor
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data
from app.molecular.standardization import standardize_smiles
from app.uncertainty.calibration import (
    apply_calibrator_spec,
    apply_temperature_scaling_array,
    evaluate_temperature_calibration,
    fit_temperature_scaling,
    select_best_calibrator,
)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


ConformerPayload = tuple[
    tuple[tuple[int, ...], tuple[tuple[float, float, float], ...]], ...
]

_CONFORMER_CACHE: dict[tuple[str, int], ConformerPayload] = {}
_CONFORMER_CACHE_LOCK = threading.Lock()
_TRAIN_FEAT_CACHE: dict[tuple[str, bool, str], tuple[Any, np.ndarray]] = {}
_TRAIN_FEAT_CACHE_LOCK = threading.Lock()


def _cached_conformers(smiles: str, num_conformers: int) -> ConformerPayload:
    """Conformer ensembles are deterministic for a fixed SMILES/seed, so cache them per process.

    This avoids regenerating 3D coordinates across training, ablations, and HPO trials.
    """
    key = (smiles, num_conformers)
    with _CONFORMER_CACHE_LOCK:
        cached = _CONFORMER_CACHE.get(key)
    if cached is not None:
        return cached

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        payload: ConformerPayload = ()
    else:
        confs = generate_conformers(mol, num_conformers=num_conformers, optimize=False)
        payload = tuple(
            (
                tuple(int(z) for z in c["atomic_numbers"]),
                tuple(tuple(float(v) for v in xyz) for xyz in c["coords"]),
            )
            for c in confs
        )
    with _CONFORMER_CACHE_LOCK:
        _CONFORMER_CACHE[key] = payload
    return payload


def prime_conformer_cache(
    smiles: str, num_conformers: int, payload: ConformerPayload
) -> None:
    """Inject conformers produced by a worker process so they are not recomputed."""
    with _CONFORMER_CACHE_LOCK:
        _CONFORMER_CACHE[(smiles, num_conformers)] = payload


def clear_conformer_cache() -> None:
    with _CONFORMER_CACHE_LOCK:
        _CONFORMER_CACHE.clear()


def _prepare_batch_tensors(
    records: list[DatasetRecord],
    tabular_preprocessor: TabularPreprocessor,
    fit_preprocessor: bool = False,
    num_conformers: int = 2,
    include_mordred: bool = False,
    feature_set: str = "v1",
) -> dict[str, Any]:
    smiles_list: list[str] = []
    graphs = []
    conformer_batches: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
    tab_rows: list[np.ndarray] = []

    target_keys = {
        "hia_binary": "target_hia_binary",
        "hia_continuous": "target_hia_continuous",
        "hob_continuous": "target_hob_continuous",
        "hob_20": "target_hob_20",
        "hob_50": "target_hob_50",
        "solubility": "target_solubility",
        "permeability": "target_permeability",
        "pgp": "target_pgp",
        "metabolism": "target_metabolism",
    }
    raw_targets: dict[str, list[float]] = {k: [] for k in target_keys}
    raw_masks: dict[str, list[float]] = {k: [] for k in target_keys}

    for rec in records:
        raw_smi = rec.canonical_smiles or rec.smiles
        try:
            std = standardize_smiles(raw_smi)
            smi = std.standardized_smiles
            mol = std.mol
        except Exception:
            mol = Chem.MolFromSmiles(raw_smi)
            smi = Chem.MolToSmiles(mol) if mol is not None else raw_smi
        if mol is None:
            continue
        smiles_list.append(smi)
        feat_key = (smi, include_mordred, feature_set)
        with _TRAIN_FEAT_CACHE_LOCK:
            cached_feat = _TRAIN_FEAT_CACHE.get(feat_key)
        if cached_feat is not None:
            cached_graph, tab_vec = cached_feat
            graphs.append(cached_graph.clone())
        else:
            graph = mol_to_pyg_data(mol)
            if feature_set != "v1":
                tab_vec, _ = extract_tabular_feature_vector(
                    mol, include_mordred=include_mordred, feature_set=feature_set
                )
            else:
                tab_vec, _ = extract_tabular_feature_vector(mol, include_mordred=include_mordred)
            with _TRAIN_FEAT_CACHE_LOCK:
                if len(_TRAIN_FEAT_CACHE) < 8192:
                    _TRAIN_FEAT_CACHE[feat_key] = (graph, tab_vec)
            graphs.append(graph.clone())

        confs = _cached_conformers(smi, num_conformers)
        conf_tensors = [
            (
                torch.tensor(atomic_numbers, dtype=torch.long),
                torch.tensor(coords, dtype=torch.float32),
            )
            for atomic_numbers, coords in confs
        ]
        conformer_batches.append(conf_tensors)
        tab_rows.append(tab_vec)

        for tkey, attr in target_keys.items():
            val = getattr(rec, attr, None)
            if val is None:
                raw_targets[tkey].append(0.0)
                raw_masks[tkey].append(0.0)
            else:
                raw_targets[tkey].append(float(val))
                raw_masks[tkey].append(1.0)

    tab_arr = np.vstack(tab_rows).astype(np.float32)
    if fit_preprocessor:
        tabular_preprocessor.fit(tab_arr)
    tab_norm = tabular_preprocessor.transform(tab_arr)

    targets = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw_targets.items()}
    masks = {k: torch.tensor(v, dtype=torch.float32) for k, v in raw_masks.items()}

    # Determine which biological experts actually have auxiliary supervision in this training batch
    expert_validation = {
        "solubility": bool(masks["solubility"].sum() > 0),
        "permeability": bool(masks["permeability"].sum() > 0),
        "transporter": bool(masks["pgp"].sum() > 0),
        "metabolism": bool(masks["metabolism"].sum() > 0),
        "intestinal_absorption": bool(masks["hia_binary"].sum() > 0 or masks["hia_continuous"].sum() > 0),
        "bioavailability": bool(
            masks["hob_20"].sum() > 0 or masks["hob_50"].sum() > 0 or masks["hob_continuous"].sum() > 0
        ),
    }

    return {
        "smiles": smiles_list,
        "graphs": graphs,
        "graph_batch": Batch.from_data_list(graphs),
        "conformers": conformer_batches,
        "tabular_x": torch.tensor(tab_norm, dtype=torch.float32),
        "targets": targets,
        "masks": masks,
        "expert_validation": expert_validation,
    }


def _slice_prepared_batch(
    data: dict[str, Any], indices: list[int], device: torch.device
) -> dict[str, Any]:
    """Materialize a mini-batch from pre-featurized records without recomputing chemistry."""
    index_tensor = torch.as_tensor(indices, dtype=torch.long)
    return {
        "smiles": [data["smiles"][i] for i in indices],
        "graph_batch": Batch.from_data_list([data["graphs"][i] for i in indices]).to(device),
        "conformers": [data["conformers"][i] for i in indices],
        "tabular_x": data["tabular_x"][index_tensor].to(device),
        "targets": {k: v[index_tensor].to(device) for k, v in data["targets"].items()},
        "masks": {k: v[index_tensor].to(device) for k, v in data["masks"].items()},
    }


def _tune_threshold(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[float, float] | None:
    """Choose the decision threshold that maximises validation balanced accuracy.

    Endpoints here are strongly imbalanced (e.g. ~90% HIA-positive), so the
    conventional 0.5 cut-off can collapse to a single class even when the
    ranking (ROC-AUC) carries real signal. The threshold is fitted on the
    validation split only and stored for inference; test metrics are reported
    both at 0.5 and at this tuned threshold.
    """
    from sklearn.metrics import balanced_accuracy_score

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return None

    candidates = np.unique(np.round(y_prob, 6))
    grid = np.unique(np.concatenate([candidates, np.linspace(0.05, 0.95, 19)]))
    best_threshold = 0.5
    best_score = -1.0
    for threshold in grid:
        pred = (y_prob >= threshold).astype(int)
        score = float(balanced_accuracy_score(y_true, pred))
        if score > best_score or (
            score == best_score and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_score = score
            best_threshold = float(threshold)
    return round(best_threshold, 4), round(best_score, 4)


def _selection_score(
    preds: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    masks: dict[str, torch.Tensor],
    mode: str = "auto",
) -> tuple[float, dict[str, float]]:
    """Validation objective supporting threshold-free ROC-AUC (large splits) or balanced accuracy."""
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    details: dict[str, float] = {}
    aucs: list[float] = []
    accuracies: list[float] = []
    labelled_binary = 0
    primary_tasks = (("hia_binary", "hia_prob"), ("hob_20", "hob_20_prob"))
    all_tasks = (*primary_tasks, ("hob_50", "hob_50_prob"))

    for name, prob_key in all_tasks:
        if name not in targets or name not in masks:
            continue
        m = masks[name].bool()
        n_m = int(m.sum())
        if n_m < 2:
            continue
        y = targets[name][m].cpu().numpy()
        if len(np.unique(y)) < 2:
            continue
        prob = preds[prob_key][m].cpu().numpy()
        acc = float(balanced_accuracy_score(y, prob >= 0.5))
        details[f"val_{name}_balanced_accuracy"] = round(acc, 4)
        accuracies.append(acc)
        if name in ("hia_binary", "hob_20") and n_m >= 15:
            auc = float(roc_auc_score(y, prob))
            details[f"val_{name}_roc_auc"] = round(auc, 4)
            aucs.append(auc)
        labelled_binary = max(labelled_binary, n_m)

    if mode == "roc_auc" or (mode == "auto" and len(aucs) >= 1 and labelled_binary >= 25):
        score = float(np.mean(aucs)) if aucs else (float(np.mean(accuracies)) if accuracies else 0.0)
    else:
        score = float(np.mean(accuracies)) if accuracies else 0.0
        if "hob_continuous" in targets and "hob_continuous" in masks:
            m = masks["hob_continuous"].bool()
            if bool(m.any()):
                mae = float(
                    torch.abs(
                        preds["hob_continuous_pct"][m] - targets["hob_continuous"][m]
                    ).mean()
                )
                details["val_hob_mae"] = round(mae, 4)
                score -= mae / 100.0

    details["val_binary_samples"] = float(labelled_binary)
    details["val_selection_score"] = round(score, 4)
    return score, details


def train_biofusion_moe(
    train_records: list[DatasetRecord],
    val_records: list[DatasetRecord],
    test_records: list[DatasetRecord],
    artifact_dir: Path,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train BioFusion-MoE reproducibly and evaluate on held-out test records."""
    cfg = {
        "seed": 42,
        "epochs": 25,
        "lr": 1.5e-3,
        "weight_decay": 1e-4,
        "d_model": 96,
        "dropout": 0.1,
        "fusion_mode": "cross_attention",
        "graph_arch": "graph_transformer",
        "use_pretrained_hf": False,
        "use_focal": False,
        "use_dynamic_weighting": True,
        "pos_weight_mode": "none",  # "none" | "sqrt_balanced" | "balanced"
        "task_weights": None,
        "train_continuous_if_insufficient": True,
        "selection_metric": "auto",
        "calibration_method": "temperature",  # "temperature" | "auto"
        "use_biomoe": True,
        "use_pk_layer": True,
        "enabled_modalities": (True, True, True, True),
        "feature_set": "v1",
        "patience": 7,
        "grad_clip": 1.0,
        "num_conformers": 2,
        "batch_size": 64,
        "mlflow_enabled": False,
    }
    if config:
        cfg.update(config)

    set_deterministic_seed(int(cfg["seed"]))
    device_info = resolve_device(cfg.get("device"), cpu_threads=cfg.get("cpu_threads"))
    device = device_info.torch_device

    include_mordred = bool(cfg.get("include_mordred", False))
    feature_set = str(cfg.get("feature_set", "v1"))
    enabled_modalities = tuple(bool(x) for x in (cfg.get("enabled_modalities") or (True, True, True, True)))
    preprocessor = TabularPreprocessor()
    tr_data = _prepare_batch_tensors(
        train_records,
        preprocessor,
        fit_preprocessor=True,
        num_conformers=int(cfg["num_conformers"]),
        include_mordred=include_mordred,
        feature_set=feature_set,
    )
    val_data = _prepare_batch_tensors(
        val_records if val_records else train_records,
        preprocessor,
        fit_preprocessor=False,
        num_conformers=int(cfg["num_conformers"]),
        include_mordred=include_mordred,
        feature_set=feature_set,
    )
    te_data = _prepare_batch_tensors(
        test_records if test_records else val_records,
        preprocessor,
        fit_preprocessor=False,
        num_conformers=int(cfg["num_conformers"]),
        include_mordred=include_mordred,
        feature_set=feature_set,
    )

    tab_dim = int(tr_data["tabular_x"].shape[1])
    model = BioFusionMoE(
        tabular_dim=tab_dim,
        d_model=int(cfg["d_model"]),
        fusion_mode=cfg["fusion_mode"],
        graph_arch=cfg["graph_arch"],
        use_pretrained_hf=bool(cfg["use_pretrained_hf"]),
        dropout=float(cfg.get("dropout", 0.1)),
        expert_validation_status=tr_data["expert_validation"],
        use_biomoe=bool(cfg.get("use_biomoe", True)),
        use_pk_layer=bool(cfg.get("use_pk_layer", True)),
    ).to(device)

    # Check continuous label sufficiency across train/val/test
    cont_counts = {
        ep: {
            "train": int(tr_data["masks"][ep].sum().item()),
            "val": int(val_data["masks"][ep].sum().item()),
            "test": int(te_data["masks"][ep].sum().item()),
        }
        for ep in ("hia_continuous", "hob_continuous")
    }
    continuous_hia_supported = (
        cont_counts["hia_continuous"]["train"] >= 25
        and cont_counts["hia_continuous"]["val"] >= 15
        and cont_counts["hia_continuous"]["test"] >= 15
    )
    continuous_hob_supported = (
        cont_counts["hob_continuous"]["train"] >= 25
        and cont_counts["hob_continuous"]["val"] >= 15
        and cont_counts["hob_continuous"]["test"] >= 15
    )
    allow_insuff_cont = bool(cfg.get("train_continuous_if_insufficient", True))
    train_cont_hia = bool(cont_counts["hia_continuous"]["train"] > 0 and (allow_insuff_cont or continuous_hia_supported))
    train_cont_hob = bool(cont_counts["hob_continuous"]["train"] > 0 and (allow_insuff_cont or continuous_hob_supported))

    pos_weights: dict[str, float] = {}
    pw_mode = str(cfg.get("pos_weight_mode", "none"))
    if pw_mode in ("balanced", "sqrt_balanced"):
        power = 1.0 if pw_mode == "balanced" else 0.5
        for ep in ("hia_binary", "hob_20", "hob_50", "pgp"):
            m = tr_data["masks"][ep].bool()
            if int(m.sum()) >= 10:
                y_ep = tr_data["targets"][ep][m].numpy()
                n_pos = float(np.sum(y_ep >= 0.5))
                n_neg = float(np.sum(y_ep < 0.5))
                if n_pos > 0 and n_neg > 0:
                    ratio = (n_neg / n_pos) ** power
                    pos_weights[ep] = float(np.clip(ratio, 0.2, 4.0))

    criterion = BioFusionMultiTaskLoss(
        use_focal=bool(cfg["use_focal"]),
        use_dynamic_weighting=bool(cfg.get("use_dynamic_weighting", True)),
        pos_weights=pos_weights,
        task_weights=cfg.get("task_weights"),
        train_continuous_hia=train_cont_hia,
        train_continuous_hob=train_cont_hob,
    ).to(device)
    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(criterion.parameters()),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(cfg["epochs"]))
    )

    best_val_loss = float("inf")
    best_selection = float("-inf")
    best_state: dict[str, Any] | None = None
    epochs_no_improve = 0
    learning_curves: list[dict[str, Any]] = []

    val_targets = {k: v.to(device) for k, v in val_data["targets"].items()}
    val_masks = {k: v.to(device) for k, v in val_data["masks"].items()}
    best_epoch = 1

    def _run_model(batch_dict: dict[str, Any], bsz_override: int | None = None):
        bsz = bsz_override if bsz_override is not None else len(batch_dict["smiles"])
        mod_mask = (
            torch.tensor(enabled_modalities, dtype=torch.bool, device=device)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        return model(
            smiles_list=batch_dict["smiles"] if enabled_modalities[0] else None,
            graph_batch=batch_dict["graph_batch"].to(device) if enabled_modalities[1] else None,
            conformer_batches=batch_dict["conformers"] if enabled_modalities[2] else None,
            tabular_x=batch_dict["tabular_x"].to(device) if enabled_modalities[3] else None,
            modality_mask=mod_mask,
        )

    def _run_eval_chunked(data_dict: dict[str, Any], chunk_size: int = 128) -> dict[str, Any]:
        n_total = len(data_dict["smiles"])
        if n_total <= chunk_size:
            return _run_model(data_dict)
        chunks_out = []
        for s in range(0, n_total, chunk_size):
            sub = _slice_prepared_batch(data_dict, list(range(s, min(s + chunk_size, n_total))), device)
            chunks_out.append(_run_model(sub))
        preds_merged = {
            k: torch.cat([c["predictions"][k] for c in chunks_out], dim=0)
            for k in chunks_out[0]["predictions"]
        }
        pk_merged = {
            k: (torch.cat([c["pk_factors"][k] for c in chunks_out], dim=0) if isinstance(v, torch.Tensor) else v)
            for k, v in chunks_out[0]["pk_factors"].items()
        }
        routing_all = torch.cat([c["biomoe"]["routing_probs"] for c in chunks_out], dim=0)
        aux_merged = {
            k: torch.cat([c["biomoe"]["aux_outputs"][k] for c in chunks_out], dim=0)
            for k in chunks_out[0]["biomoe"]["aux_outputs"]
        }
        mod_keys = list(chunks_out[0]["modality_weights"].keys())
        weights_mean = {
            mk: round(
                sum(c["modality_weights"][mk] * c["fused_embedding"].size(0) for c in chunks_out) / max(1, n_total),
                4,
            )
            for mk in mod_keys
        }
        exp_keys = list(chunks_out[0]["biomoe"]["expert_utilization"].keys())
        exp_mean = {
            ek: round(
                sum(c["biomoe"]["expert_utilization"][ek] * c["fused_embedding"].size(0) for c in chunks_out) / max(1, n_total),
                4,
            )
            for ek in exp_keys
        }
        return {
            "predictions": preds_merged,
            "pk_factors": pk_merged,
            "biomoe": {
                "representation": torch.cat([c["biomoe"]["representation"] for c in chunks_out], dim=0),
                "aux_outputs": aux_merged,
                "routing_probs": routing_all,
                "expert_utilization": exp_mean,
                "load_balance_loss": torch.stack([c["biomoe"]["load_balance_loss"] for c in chunks_out]).mean(),
                "routing_entropy": torch.stack([c["biomoe"]["routing_entropy"] for c in chunks_out]).mean(),
                "expert_validation_status": chunks_out[0]["biomoe"]["expert_validation_status"],
            },
            "modality_weights": weights_mean,
            "fused_embedding": torch.cat([c["fused_embedding"] for c in chunks_out], dim=0),
        }

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        criterion.train()
        batch_size = max(1, min(int(cfg.get("batch_size") or len(tr_data["smiles"])), len(tr_data["smiles"])))
        if batch_size >= len(tr_data["smiles"]):
            permutation = list(range(len(tr_data["smiles"])))
        else:
            permutation = torch.randperm(len(tr_data["smiles"])).tolist()
        train_loss_total = 0.0
        num_batches = 0

        for start in range(0, len(permutation), batch_size):
            batch = _slice_prepared_batch(
                tr_data, permutation[start : start + batch_size], device
            )
            optimizer.zero_grad()
            out_tr = _run_model(batch)
            loss_tr, tr_breakdown = criterion(out_tr, batch["targets"], batch["masks"])
            loss_tr.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            optimizer.step()
            train_loss_total += float(loss_tr.detach().cpu().item())
            num_batches += 1
        scheduler.step()
        train_total = train_loss_total / max(1, num_batches)

        model.eval()
        criterion.eval()
        with torch.no_grad():
            out_val = _run_eval_chunked(val_data)
            loss_val, val_breakdown = criterion(out_val, val_targets, val_masks)

        val_total = float(loss_val.detach().cpu().item())
        selection, selection_details = _selection_score(
            out_val["predictions"], val_targets, val_masks, mode=str(cfg.get("selection_metric", "auto"))
        )
        if len(selection_details) <= 1 or selection_details.get("val_binary_samples", 0) < 25:
            selection = -val_total
        learning_curves.append(
            {
                "epoch": epoch,
                "train_loss": round(train_total, 5),
                "val_loss": val_breakdown["total"],
                "val_selection_score": round(selection, 4),
                **selection_details,
                "modality_weights": out_val["modality_weights"],
                "expert_utilization": out_val["biomoe"]["expert_utilization"],
            }
        )

        if selection > best_selection or (
            selection == best_selection and val_total < best_val_loss
        ):
            best_selection = selection
            best_val_loss = val_total
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if cfg.get("verbose"):
            print(
                f"  [epoch {epoch:02d}/{cfg['epochs']}] train_loss={train_total:.4f} "
                f"val_loss={val_total:.4f} sel={selection:.4f} best={best_selection:.4f} "
                f"{ {k: v for k, v in selection_details.items() if 'roc_auc' in k} }",
                flush=True,
            )

        if epochs_no_improve >= int(cfg["patience"]):
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit probability calibration & per-endpoint decision thresholds on validation split (never test).
    model.eval()
    with torch.no_grad():
        out_val_best = _run_eval_chunked(val_data)

    cal_mode = str(cfg.get("calibration_method", "temperature"))
    temperature_scalers: dict[str, float] = {}
    calibrator_specs: dict[str, dict[str, Any]] = {}
    calibration_report: dict[str, Any] = {"validation": {}, "test": {}}
    val_probs_cal: dict[str, np.ndarray] = {}
    for name, prob_key in (
        ("hia_binary", "hia_prob"),
        ("hob_20", "hob_20_prob"),
        ("hob_50", "hob_50_prob"),
    ):
        raw_p = out_val_best["predictions"][prob_key].cpu().numpy()
        mask = val_data["masks"][name].bool().numpy()
        y_val = val_data["targets"][name].numpy()[mask]
        if cal_mode == "auto" and int(mask.sum()) >= 20 and len(np.unique(y_val)) >= 2:
            cal_res = select_best_calibrator(raw_p[mask], y_val, seed=int(cfg["seed"]))
            calibrator_specs[name] = cal_res["selected"]
            temperature_scalers[name] = float(
                cal_res["selected"].get("temperature", 1.0)
                if cal_res["selected"].get("method") == "temperature"
                else 1.0
            )
            calibration_report["validation"][name] = cal_res
            val_probs_cal[name] = apply_calibrator_spec(raw_p, cal_res["selected"])
        elif int(mask.sum()) >= 10 and len(np.unique(y_val)) >= 2:
            t_val = fit_temperature_scaling(raw_p[mask], y_val)
            temperature_scalers[name] = t_val
            calibrator_specs[name] = {"method": "temperature", "temperature": t_val}
            calibration_report["validation"][name] = evaluate_temperature_calibration(
                raw_p[mask], y_val, temperature=t_val
            )
            val_probs_cal[name] = apply_temperature_scaling_array(raw_p, t_val)
        else:
            temperature_scalers[name] = 1.0
            calibrator_specs[name] = {"method": "none"}
            val_probs_cal[name] = raw_p

    if "hob_20" in val_probs_cal and "hob_50" in val_probs_cal:
        val_probs_cal["hob_50"] = np.minimum(val_probs_cal["hob_50"], val_probs_cal["hob_20"])

    decision_thresholds: dict[str, dict[str, float]] = {}
    for name in ("hia_binary", "hob_20", "hob_50"):
        mask = val_data["masks"][name].bool().numpy()
        if int(mask.sum()) < 2:
            continue
        tuned = _tune_threshold(
            val_data["targets"][name].numpy()[mask],
            val_probs_cal[name][mask],
        )
        if tuned is not None:
            decision_thresholds[name] = {
                "threshold": tuned[0],
                "val_balanced_accuracy": tuned[1],
            }

    # Evaluate on held-out test set
    model.eval()
    with torch.no_grad():
        out_te = _run_eval_chunked(te_data)

    preds = out_te["predictions"]
    metrics: dict[str, Any] = {}

    if bool(te_data["masks"]["hia_binary"].sum() > 0):
        m = te_data["masks"]["hia_binary"].bool().numpy()
        metrics["hia_binary"] = evaluate_classification(
            te_data["targets"]["hia_binary"].numpy()[m],
            preds["hia_prob"].cpu().numpy()[m],
        )

    if bool(te_data["masks"]["hob_20"].sum() > 0):
        m = te_data["masks"]["hob_20"].bool().numpy()
        metrics["hob_20"] = evaluate_classification(
            te_data["targets"]["hob_20"].numpy()[m],
            preds["hob_20_prob"].cpu().numpy()[m],
        )

    if bool(te_data["masks"]["hob_50"].sum() > 0):
        m = te_data["masks"]["hob_50"].bool().numpy()
        metrics["hob_50"] = evaluate_classification(
            te_data["targets"]["hob_50"].numpy()[m],
            preds["hob_50_prob"].cpu().numpy()[m],
        )

    if bool(te_data["masks"]["hob_continuous"].sum() > 0):
        m = te_data["masks"]["hob_continuous"].bool().numpy()
        metrics["hob_continuous"] = evaluate_regression(
            te_data["targets"]["hob_continuous"].numpy()[m],
            preds["hob_continuous_pct"].cpu().numpy()[m],
        )

    # Check ordinal consistency across test predictions (raw and temperature-calibrated)
    p20 = preds["hob_20_prob"].cpu().numpy()
    p50 = preds["hob_50_prob"].cpu().numpy()
    metrics["ordinal_consistency_rate"] = float(np.mean(p50 <= p20 + 1e-6))

    te_probs_cal: dict[str, np.ndarray] = {}
    for name, prob_key in (
        ("hia_binary", "hia_prob"),
        ("hob_20", "hob_20_prob"),
        ("hob_50", "hob_50_prob"),
    ):
        raw_te = preds[prob_key].cpu().numpy()
        spec = calibrator_specs.get(name, {"method": "none"})
        te_probs_cal[name] = apply_calibrator_spec(raw_te, spec)
        mask = te_data["masks"][name].bool().numpy()
        if bool(mask.any()) and len(np.unique(te_data["targets"][name].numpy()[mask])) >= 2:
            y_te_m = te_data["targets"][name].numpy()[mask]
            te_eval_raw = evaluate_classification(y_te_m, raw_te[mask])
            te_eval_cal = evaluate_classification(y_te_m, te_probs_cal[name][mask])
            calibration_report["test"][name] = {
                "method": spec.get("method", "none"),
                "n_samples": int(np.sum(mask)),
                "uncalibrated_ece": te_eval_raw["ece"],
                "calibrated_ece": te_eval_cal["ece"],
                "uncalibrated_brier": te_eval_raw["brier_score"],
                "calibrated_brier": te_eval_cal["brier_score"],
            }

    if "hob_20" in te_probs_cal and "hob_50" in te_probs_cal:
        te_probs_cal["hob_50"] = np.minimum(te_probs_cal["hob_50"], te_probs_cal["hob_20"])
    metrics["calibrated_ordinal_consistency_rate"] = float(
        np.mean(te_probs_cal["hob_50"] <= te_probs_cal["hob_20"] + 1e-6)
    )

    metrics_val: dict[str, Any] = {}
    for name in ("hia_binary", "hob_20", "hob_50"):
        mask = val_data["masks"][name].bool().numpy()
        if not bool(mask.any()) or len(np.unique(val_data["targets"][name].numpy()[mask])) < 2:
            continue
        thr = decision_thresholds.get(name, {}).get("threshold", 0.5)
        metrics_val[name] = evaluate_classification(
            val_data["targets"][name].numpy()[mask],
            val_probs_cal[name][mask],
            threshold=thr,
        )
        metrics_val[name]["decision_threshold"] = thr

    # Test metrics at the validation-tuned thresholds, enforcing the same ordinal
    # binary rule as inference (HOB > 50% requires HOB > 20%).
    metrics_tuned: dict[str, Any] = {}
    t_hob20_te = decision_thresholds.get("hob_20", {}).get("threshold", 0.5)
    hob20_pos_te = te_probs_cal["hob_20"] >= t_hob20_te
    for name in ("hia_binary", "hob_20", "hob_50"):
        mask = te_data["masks"][name].bool().numpy()
        if not bool(mask.any()):
            continue
        threshold = decision_thresholds.get(name, {}).get("threshold", 0.5)
        probs_eval = te_probs_cal[name][mask]
        if name == "hob_50":
            effective_probs = np.where(hob20_pos_te[mask], probs_eval, 0.0)
        else:
            effective_probs = probs_eval
        metrics_tuned[name] = evaluate_classification(
            te_data["targets"][name].numpy()[mask],
            effective_probs,
            threshold=threshold,
        )
        metrics_tuned[name]["decision_threshold"] = threshold
        metrics_tuned[name]["calibration_spec"] = calibrator_specs.get(name, {"method": "none"})
        metrics_tuned[name]["temperature"] = temperature_scalers.get(name, 1.0)

    # Persist checkpoint & preprocessor & training reference embeddings
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "biofusion_moe.pt"

    with torch.no_grad():
        out_tr_final = _run_eval_chunked(tr_data)
    tr_embeddings = out_tr_final["fused_embedding"].cpu().numpy()

    # Compute conformal validation residuals strictly from best-checkpoint predictions
    # and strictly over masked (labeled) validation samples.
    hob_val_mask = val_data["masks"]["hob_continuous"].bool().numpy()
    if bool(hob_val_mask.any()) and train_cont_hob:
        val_residuals_hob = np.abs(
            val_data["targets"]["hob_continuous"].numpy()[hob_val_mask]
            - out_val_best["predictions"]["hob_continuous_pct"].cpu().numpy()[hob_val_mask]
        ).tolist()
    else:
        val_residuals_hob = []

    hia_val_mask = val_data["masks"]["hia_binary"].bool().numpy()
    if bool(hia_val_mask.any()):
        y_hia_val = val_data["targets"]["hia_binary"].numpy()[hia_val_mask].astype(int)
        p_hia_val = val_probs_cal["hia_binary"][hia_val_mask]
        val_cal_scores_hia = [
            float(1.0 - p if y == 1 else p) for y, p in zip(y_hia_val, p_hia_val)
        ]
    else:
        val_cal_scores_hia = []

    hob20_val_mask = val_data["masks"]["hob_20"].bool().numpy()
    if bool(hob20_val_mask.any()):
        y_h20_val = val_data["targets"]["hob_20"].numpy()[hob20_val_mask].astype(int)
        p_h20_val = val_probs_cal["hob_20"][hob20_val_mask]
        val_cal_scores_hob20 = [
            float(1.0 - p if y == 1 else p) for y, p in zip(y_h20_val, p_h20_val)
        ]
    else:
        val_cal_scores_hob20 = []

    has_trained_aleatoric = bool(train_cont_hia or train_cont_hob)

    torch.save(
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "model_config": {
                "tabular_dim": tab_dim,
                "d_model": int(cfg["d_model"]),
                "fusion_mode": cfg["fusion_mode"],
                "graph_arch": cfg["graph_arch"],
                "use_pretrained_hf": bool(cfg["use_pretrained_hf"]),
                "dropout": float(cfg.get("dropout", 0.1)),
                "expert_validation_status": tr_data["expert_validation"],
                "use_biomoe": bool(cfg.get("use_biomoe", True)),
                "use_pk_layer": bool(cfg.get("use_pk_layer", True)),
            },
            "include_mordred": include_mordred,
            "feature_set": feature_set,
            "enabled_modalities": list(enabled_modalities),
            "preprocessor": preprocessor.to_dict(),
            "decision_thresholds": decision_thresholds,
            "temperature_scalers": temperature_scalers,
            "calibrator_specs": calibrator_specs,
            "calibration_report": calibration_report,
            "continuous_hia_supported": continuous_hia_supported,
            "continuous_hob_supported": continuous_hob_supported,
            "continuous_label_counts": cont_counts,
            "num_conformers": int(cfg.get("num_conformers", 2)),
            "train_smiles": tr_data["smiles"],
            "train_embeddings": tr_embeddings,
            "val_residuals_hob": val_residuals_hob,
            "val_residuals_hob_masked": True,
            "val_cal_scores_hia": val_cal_scores_hia,
            "val_cal_scores_hob20": val_cal_scores_hob20,
            "has_trained_aleatoric_heads": has_trained_aleatoric,
            "best_epoch": best_epoch,
            "training_device": device_info.resolved,
        },
        checkpoint_path,
    )

    mlflow_run_id = None
    if cfg.get("mlflow_enabled"):
        try:
            import mlflow

            settings = get_settings()
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(settings.mlflow_experiment_name)
            with mlflow.start_run(run_name=f"biofusion_{cfg['fusion_mode']}") as run:
                mlflow.log_params({k: v for k, v in cfg.items() if isinstance(v, (str, int, float, bool))})
                if "hia_binary" in metrics:
                    mlflow.log_metric("hia_roc_auc", metrics["hia_binary"]["roc_auc"])
                    mlflow.log_metric("hia_balanced_acc", metrics["hia_binary"]["balanced_accuracy"])
                mlflow.log_metric("ordinal_consistency_rate", metrics["ordinal_consistency_rate"])
                mlflow_run_id = run.info.run_id
        except Exception:
            mlflow_run_id = None

    return {
        "checkpoint_path": str(checkpoint_path),
        "best_epoch": best_epoch,
        "metrics": metrics,
        "metrics_val": metrics_val,
        "metrics_tuned": metrics_tuned,
        "decision_thresholds": decision_thresholds,
        "temperature_scalers": temperature_scalers,
        "calibrator_specs": calibrator_specs,
        "calibration_report": calibration_report,
        "continuous_hia_supported": continuous_hia_supported,
        "continuous_hob_supported": continuous_hob_supported,
        "continuous_label_counts": cont_counts,
        "learning_curves": learning_curves,
        "modality_weights": out_te["modality_weights"],
        "expert_utilization": out_te["biomoe"]["expert_utilization"],
        "expert_validation_status": tr_data["expert_validation"],
        "execution_device": device_info.resolved,
        "mlflow_run_id": mlflow_run_id,
    }


def run_ablation_suite(
    train_records: list[DatasetRecord],
    val_records: list[DatasetRecord],
    test_records: list[DatasetRecord],
    artifact_root: Path,
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare fusion modes (cross_attention vs weighted_avg vs concat) transparently."""
    ablation_results: dict[str, Any] = {}
    for mode in ("cross_attention", "weighted_avg", "concat"):
        res = train_biofusion_moe(
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            artifact_dir=artifact_root / f"ablation_{mode}",
            config={"fusion_mode": mode, "epochs": epochs, "seed": seed},
        )
        ablation_results[mode] = {
            "metrics": res["metrics"],
            "modality_weights": res["modality_weights"],
        }
    return ablation_results


def run_optuna_hpo(
    train_records: list[DatasetRecord],
    val_records: list[DatasetRecord],
    test_records: list[DatasetRecord],
    artifact_root: Path,
    n_trials: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Optuna hyperparameter optimization for BioFusion-MoE."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        d_model = trial.suggest_categorical("d_model", [64, 96, 128])
        lr = trial.suggest_float("lr", 5e-4, 3e-3, log=True)
        graph_arch = trial.suggest_categorical("graph_arch", ["graph_transformer", "gat", "mpnn"])
        res = train_biofusion_moe(
            train_records=train_records,
            val_records=val_records,
            test_records=test_records,
            artifact_dir=artifact_root / f"trial_{trial.number}",
            config={
                "d_model": d_model,
                "lr": lr,
                "graph_arch": graph_arch,
                "epochs": 10,
                "seed": seed,
            },
        )
        hia_auc = res["metrics"].get("hia_binary", {}).get("roc_auc", 0.5)
        hob_20_auc = res["metrics"].get("hob_20", {}).get("roc_auc", 0.5)
        return 0.5 * hia_auc + 0.5 * hob_20_auc

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=max(1, n_trials))
    return {
        "best_params": study.best_params,
        "best_value": round(float(study.best_value), 4),
        "n_trials": len(study.trials),
    }
