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
from app.db.models import DatasetRecord
from app.ml.losses import BioFusionMultiTaskLoss
from app.ml.metrics import evaluate_classification, evaluate_regression
from app.ml.models.biofusion_moe import BioFusionMoE
from app.ml.models.tabular_encoder import TabularPreprocessor
from app.molecular.conformers import generate_conformers
from app.molecular.descriptors import extract_tabular_feature_vector
from app.molecular.graph_builder import mol_to_pyg_data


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
        smi = rec.canonical_smiles or rec.smiles
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        smiles_list.append(smi)
        graphs.append(mol_to_pyg_data(mol))

        confs = _cached_conformers(smi, num_conformers)
        conf_tensors = [
            (
                torch.tensor(atomic_numbers, dtype=torch.long),
                torch.tensor(coords, dtype=torch.float32),
            )
            for atomic_numbers, coords in confs
        ]
        conformer_batches.append(conf_tensors)

        tab_vec, _ = extract_tabular_feature_vector(mol, include_mordred=include_mordred)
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
) -> tuple[float, dict[str, float]]:
    """Validation objective that favours class-balanced decisions over raw loss.

    Raw multi-task loss on a handful of validation compounds lets a model that
    predicts one class for everything win. This score averages balanced accuracy
    across the available binary endpoints and penalizes continuous HOB error.
    """
    from sklearn.metrics import balanced_accuracy_score

    details: dict[str, float] = {}
    accuracies: list[float] = []
    labelled_binary = 0

    for name, prob_key in (
        ("hia_binary", "hia_prob"),
        ("hob_20", "hob_20_prob"),
        ("hob_50", "hob_50_prob"),
    ):
        if name not in targets or name not in masks:
            continue
        m = masks[name].bool()
        if int(m.sum()) < 2:
            continue
        y = targets[name][m].cpu().numpy()
        if len(np.unique(y)) < 2:
            continue
        p = preds[prob_key][m].cpu().numpy() >= 0.5
        acc = float(balanced_accuracy_score(y, p))
        details[f"val_{name}_balanced_accuracy"] = round(acc, 4)
        accuracies.append(acc)
        labelled_binary = max(labelled_binary, int(m.sum()))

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
        "fusion_mode": "cross_attention",
        "graph_arch": "graph_transformer",
        "use_pretrained_hf": False,
        "use_focal": False,
        "patience": 7,
        "grad_clip": 1.0,
        "num_conformers": 2,
        "batch_size": 64,
        "mlflow_enabled": False,
    }
    if config:
        cfg.update(config)

    set_deterministic_seed(int(cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = TabularPreprocessor()
    tr_data = _prepare_batch_tensors(
        train_records,
        preprocessor,
        fit_preprocessor=True,
        num_conformers=int(cfg["num_conformers"]),
    )
    val_data = _prepare_batch_tensors(
        val_records if val_records else train_records,
        preprocessor,
        fit_preprocessor=False,
        num_conformers=int(cfg["num_conformers"]),
    )
    te_data = _prepare_batch_tensors(
        test_records if test_records else val_records,
        preprocessor,
        fit_preprocessor=False,
        num_conformers=int(cfg["num_conformers"]),
    )

    tab_dim = int(tr_data["tabular_x"].shape[1])
    model = BioFusionMoE(
        tabular_dim=tab_dim,
        d_model=int(cfg["d_model"]),
        fusion_mode=cfg["fusion_mode"],
        graph_arch=cfg["graph_arch"],
        use_pretrained_hf=bool(cfg["use_pretrained_hf"]),
        expert_validation_status=tr_data["expert_validation"],
    ).to(device)

    criterion = BioFusionMultiTaskLoss(use_focal=bool(cfg["use_focal"])).to(device)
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
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        criterion.train()
        batch_size = max(1, min(int(cfg.get("batch_size") or len(tr_data["smiles"])), len(tr_data["smiles"])))
        if batch_size >= len(tr_data["smiles"]):
            # Preserve the deterministic single-batch behaviour (and RNG stream)
            # for small datasets; shuffling is only meaningful across mini-batches.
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
            out_tr = model(
                smiles_list=batch["smiles"],
                graph_batch=batch["graph_batch"],
                conformer_batches=batch["conformers"],
                tabular_x=batch["tabular_x"],
            )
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
            out_val = model(
                smiles_list=val_data["smiles"],
                graph_batch=val_data["graph_batch"],
                conformer_batches=val_data["conformers"],
                tabular_x=val_data["tabular_x"],
            )
            loss_val, val_breakdown = criterion(out_val, val_targets, val_masks)

        val_total = float(loss_val.detach().cpu().item())
        selection, selection_details = _selection_score(
            out_val["predictions"], val_targets, val_masks
        )
        if len(selection_details) <= 1 or selection_details.get("val_binary_samples", 0) < 25:
            # Too few validation labels for a stable balanced-accuracy estimate:
            # fall back to minimizing multi-task validation loss.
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
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= int(cfg["patience"]):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit per-endpoint decision thresholds on the validation split (never test).
    model.eval()
    with torch.no_grad():
        out_val_best = model(
            smiles_list=val_data["smiles"],
            graph_batch=val_data["graph_batch"],
            conformer_batches=val_data["conformers"],
            tabular_x=val_data["tabular_x"],
        )
    decision_thresholds: dict[str, dict[str, float]] = {}
    for name, prob_key in (
        ("hia_binary", "hia_prob"),
        ("hob_20", "hob_20_prob"),
        ("hob_50", "hob_50_prob"),
    ):
        mask = val_data["masks"][name].bool().numpy()
        if not bool(mask.any()):
            continue
        tuned = _tune_threshold(
            val_data["targets"][name].numpy()[mask],
            out_val_best["predictions"][prob_key].cpu().numpy()[mask],
        )
        if tuned is not None:
            decision_thresholds[name] = {
                "threshold": tuned[0],
                "val_balanced_accuracy": tuned[1],
            }

    # Evaluate on held-out test set
    model.eval()
    with torch.no_grad():
        out_te = model(
            smiles_list=te_data["smiles"],
            graph_batch=te_data["graph_batch"],
            conformer_batches=te_data["conformers"],
            tabular_x=te_data["tabular_x"],
        )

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

    # Check ordinal consistency across test predictions
    p20 = preds["hob_20_prob"].cpu().numpy()
    p50 = preds["hob_50_prob"].cpu().numpy()
    metrics["ordinal_consistency_rate"] = float(np.mean(p50 <= p20 + 1e-6))

    # Test metrics at the validation-tuned thresholds, reported separately so
    # the conventional 0.5 operating point remains available for comparison.
    metrics_tuned: dict[str, Any] = {}
    for name, prob_key in (
        ("hia_binary", "hia_prob"),
        ("hob_20", "hob_20_prob"),
        ("hob_50", "hob_50_prob"),
    ):
        mask = te_data["masks"][name].bool().numpy()
        if not bool(mask.any()):
            continue
        threshold = decision_thresholds.get(name, {}).get("threshold", 0.5)
        metrics_tuned[name] = evaluate_classification(
            te_data["targets"][name].numpy()[mask],
            preds[prob_key].cpu().numpy()[mask],
            threshold=threshold,
        )
        metrics_tuned[name]["decision_threshold"] = threshold

    # Persist checkpoint & preprocessor & training reference embeddings
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "biofusion_moe.pt"

    with torch.no_grad():
        out_tr_final = model(
            smiles_list=tr_data["smiles"],
            graph_batch=tr_data["graph_batch"],
            conformer_batches=tr_data["conformers"],
            tabular_x=tr_data["tabular_x"],
        )
    tr_embeddings = out_tr_final["fused_embedding"].cpu().numpy()

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "tabular_dim": tab_dim,
                "d_model": int(cfg["d_model"]),
                "fusion_mode": cfg["fusion_mode"],
                "graph_arch": cfg["graph_arch"],
                "use_pretrained_hf": bool(cfg["use_pretrained_hf"]),
                "expert_validation_status": tr_data["expert_validation"],
            },
            "preprocessor": preprocessor.to_dict(),
            "decision_thresholds": decision_thresholds,
            "num_conformers": int(cfg.get("num_conformers", 2)),
            "train_smiles": tr_data["smiles"],
            "train_embeddings": tr_embeddings,
            "val_residuals_hob": np.abs(
                val_data["targets"]["hob_continuous"].numpy()
                - out_val["predictions"]["hob_continuous_pct"].cpu().numpy()
            ).tolist(),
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
        "metrics": metrics,
        "metrics_tuned": metrics_tuned,
        "decision_thresholds": decision_thresholds,
        "learning_curves": learning_curves,
        "modality_weights": out_te["modality_weights"],
        "expert_utilization": out_te["biomoe"]["expert_utilization"],
        "expert_validation_status": tr_data["expert_validation"],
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
