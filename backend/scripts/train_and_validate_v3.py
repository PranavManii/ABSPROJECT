"""Reproducible dataset preprocessing, BioFusion-MoE v3 training, ablations, calibration, and hybrid evaluation.

Usage:
    ../.venv/Scripts/python.exe -u scripts/train_and_validate_v3.py --mode smoke
    ../.venv/Scripts/python.exe -u scripts/train_and_validate_v3.py --mode full
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import psutil
import torch
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.device import resolve_device  # noqa: E402
from app.datasets.splitting import scaffold_split, verify_no_leakage  # noqa: E402
from app.datasets.tdc_loader import load_tdc_multitask_rows  # noqa: E402
from app.ml.inference import load_checkpoint, predict_with_biofusion  # noqa: E402
from app.ml.metrics import evaluate_classification  # noqa: E402
from app.ml.trainer import _cached_conformers, prime_conformer_cache, train_biofusion_moe  # noqa: E402
from app.molecular.descriptors import extract_tabular_feature_vector  # noqa: E402
from app.molecular.standardization import standardize_smiles  # noqa: E402
from app.uncertainty.calibration import apply_calibrator_spec, select_best_calibrator  # noqa: E402
from app.uncertainty.conformal import conformal_classification_set  # noqa: E402

TARGET_FIELDS = (
    "target_hia_binary",
    "target_hia_continuous",
    "target_hob_continuous",
    "target_hob_20",
    "target_hob_50",
    "target_solubility",
    "target_permeability",
    "target_pgp",
    "target_metabolism",
)


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)


def _dataset_hashes(cache_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for tab in sorted(cache_dir.glob("*.tab")):
        out[tab.name] = hashlib.sha256(tab.read_bytes()).hexdigest()
    return out


def prepare_clean_records(
    cache_dir: str = "./data/datasets",
    limit: int = 0,
    num_conformers: int = 1,
    max_heavy_atoms: int = 90,
    conformer_cache_file: Path | None = None,
) -> tuple[list[SimpleNamespace], list[dict[str, str]]]:
    saved_confs: dict[str, Any] = {}
    if conformer_cache_file is not None and conformer_cache_file.is_file():
        saved_confs = torch.load(conformer_cache_file, map_location="cpu", weights_only=False)
        for smi, payload in saved_confs.items():
            prime_conformer_cache(smi, num_conformers, payload)
        print(f"Loaded {len(saved_confs)} cached 3D conformers from {conformer_cache_file}", flush=True)

    rows = load_tdc_multitask_rows(cache_dir=cache_dir, solubility_limit=2000, seed=42, max_tdc_rows=0)
    if limit > 0:
        prim = [r for r in rows if r.get("target_hia_binary") is not None or r.get("target_hob_20") is not None]
        other = [r for r in rows if r.get("target_hia_binary") is None and r.get("target_hob_20") is None]
        rows = (prim[: int(limit * 0.7)] + other[: max(0, limit - int(limit * 0.7))])[:limit]

    records: list[SimpleNamespace] = []
    excluded: list[dict[str, str]] = []
    to_persist: dict[str, Any] = dict(saved_confs)
    t0 = time.time()
    for idx, row in enumerate(rows):
        try:
            std = standardize_smiles(row["smiles"], remove_salts=True, neutralize_charges=False)
        except Exception as exc:
            excluded.append({"smiles": str(row["smiles"]), "reason": f"standardization_failed: {exc}"})
            continue
        mol = Chem.MolFromSmiles(std.standardized_smiles)
        if mol is None:
            excluded.append({"smiles": std.standardized_smiles, "reason": "invalid_smiles"})
            continue
        if mol.GetNumHeavyAtoms() > max_heavy_atoms:
            excluded.append({"smiles": std.standardized_smiles, "inchikey": std.inchikey, "reason": f"heavy_atoms>{max_heavy_atoms}"})
            continue
        if std.standardized_smiles not in to_persist:
            to_persist[std.standardized_smiles] = _cached_conformers(std.standardized_smiles, num_conformers)
            if (idx + 1) % 500 == 0:
                print(f"Prepared {idx + 1}/{len(rows)} compounds ({time.time() - t0:.1f}s)", flush=True)
        records.append(
            SimpleNamespace(
                id=f"tdcv3_{idx}",
                name=row.get("name", std.standardized_smiles),
                smiles=row["smiles"],
                canonical_smiles=std.standardized_smiles,
                standardized_smiles=std.standardized_smiles,
                inchikey=std.inchikey,
                murcko_scaffold=std.murcko_scaffold,
                **{f: row.get(f) for f in TARGET_FIELDS},
            )
        )
    if conformer_cache_file is not None and len(to_persist) > len(saved_confs):
        conformer_cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(to_persist, conformer_cache_file)
        print(f"Saved {len(to_persist)} conformers -> {conformer_cache_file} ({time.time() - t0:.1f}s)", flush=True)
    return records, excluded


def _extract_v3_features(records: list[SimpleNamespace]) -> np.ndarray:
    mats = []
    for rec in records:
        mol = Chem.MolFromSmiles(rec.canonical_smiles)
        vec, _ = extract_tabular_feature_vector(mol, include_mordred=False, feature_set="v3_rich")
        mats.append(vec)
    return np.vstack(mats).astype(np.float32)


def _eval_conformal_classification(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, Any]:
    cal_scores = [float(1.0 - p if int(y) == 1 else p) for y, p in zip(y_val, p_val)]
    covered = 0
    sizes = []
    ambiguous = 0
    empty = 0
    last_info = {}
    for y, p in zip(y_test, p_test):
        cset = conformal_classification_set(float(p), alpha=alpha, cal_scores=cal_scores)
        last_info = cset
        pset = cset["prediction_set"]
        if int(y) in pset:
            covered += 1
        if len(pset) > 1:
            ambiguous += 1
        if len(pset) == 0:
            empty += 1
        sizes.append(len(pset))
    n = max(len(y_test), 1)
    return {
        "target_coverage": round(1.0 - alpha, 2),
        "empirical_coverage": round(covered / n, 4),
        "mean_set_size": round(float(np.mean(sizes)) if sizes else 0.0, 4),
        "ambiguity_rate": round(ambiguous / n, 4),
        "empty_rate": round(empty / n, 4),
        "threshold": last_info.get("threshold"),
        "n_cal": len(cal_scores),
        "n_test": len(y_test),
    }


def run_classical_and_hybrid(
    train_recs: list[SimpleNamespace],
    val_recs: list[SimpleNamespace],
    test_recs: list[SimpleNamespace],
    v3_ckpt_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    ckpt_v3 = load_checkpoint(v3_ckpt_path, device="cpu")
    out: dict[str, Any] = {}

    for endpoint, prob_key, th_key in (
        ("target_hia_binary", "hia_prob", "hia_binary"),
        ("target_hob_20", "hob_20_prob", "hob_20"),
    ):
        tr = [r for r in train_recs if getattr(r, endpoint, None) is not None]
        va = [r for r in val_recs if getattr(r, endpoint, None) is not None]
        te = [r for r in test_recs if getattr(r, endpoint, None) is not None]

        X_tr = _extract_v3_features(tr)
        X_va = _extract_v3_features(va)
        X_te = _extract_v3_features(te)
        y_tr = np.array([int(getattr(r, endpoint)) for r in tr])
        y_va = np.array([int(getattr(r, endpoint)) for r in va])
        y_te = np.array([int(getattr(r, endpoint)) for r in te])

        candidates = {
            "logistic_regression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=seed))]),
            "random_forest": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1))]),
            "balanced_random_forest": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", BalancedRandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1))]),
            "lightgbm": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10, class_weight="balanced", random_state=seed, verbose=-1))]),
            "catboost": Pipeline([("imp", SimpleImputer(strategy="median")), ("clf", CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, auto_class_weights="Balanced", random_seed=seed, verbose=0))]),
            "tabular_mlp": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=300, early_stopping=True, random_state=seed))]),
        }

        ep_res: dict[str, Any] = {}
        va_probs: dict[str, np.ndarray] = {}
        te_probs: dict[str, np.ndarray] = {}
        for mname, clf in candidates.items():
            clf.fit(X_tr, y_tr)
            pv = clf.predict_proba(X_va)[:, 1]
            pt = clf.predict_proba(X_te)[:, 1]
            cal = select_best_calibrator(pv, y_va, seed=seed)
            pv_c = apply_calibrator_spec(pv, cal["selected"])
            pt_c = apply_calibrator_spec(pt, cal["selected"])
            va_probs[mname] = pv_c
            te_probs[mname] = pt_c
            ep_res[mname] = {
                "val": evaluate_classification(y_va, pv_c),
                "test": evaluate_classification(y_te, pt_c),
                "calibrator": cal["selected"].get("method"),
            }

        # BioFusion-MoE v3 predictions + embeddings
        bf_tr = predict_with_biofusion(ckpt_v3, [r.canonical_smiles for r in tr], use_mc_dropout=False)
        bf_va = predict_with_biofusion(ckpt_v3, [r.canonical_smiles for r in va], use_mc_dropout=False)
        bf_te = predict_with_biofusion(ckpt_v3, [r.canonical_smiles for r in te], use_mc_dropout=False)

        p_bf_va = np.array([p["outputs"][prob_key] for p in bf_va], dtype=float)
        p_bf_te = np.array([p["outputs"][prob_key] for p in bf_te], dtype=float)
        th_bf = float(ckpt_v3.decision_thresholds.get(th_key, {}).get("threshold", 0.5))
        ep_res["biofusion_moe_v3"] = {
            "val": evaluate_classification(y_va, p_bf_va, threshold=th_bf),
            "test": evaluate_classification(y_te, p_bf_te, threshold=th_bf),
            "decision_threshold": th_bf,
            "conformal": _eval_conformal_classification(y_va, p_bf_va, y_te, p_bf_te),
        }

        # Hybrid 1: CatBoost on v3_rich tabular + BioFusion-MoE v3 fused embedding
        emb_tr = np.vstack([p["embedding"] for p in bf_tr]).astype(np.float32)
        emb_va = np.vstack([p["embedding"] for p in bf_va]).astype(np.float32)
        emb_te = np.vstack([p["embedding"] for p in bf_te]).astype(np.float32)
        imp = SimpleImputer(strategy="median")
        Xh_tr = np.hstack([imp.fit_transform(X_tr), emb_tr])
        Xh_va = np.hstack([imp.transform(X_va), emb_va])
        Xh_te = np.hstack([imp.transform(X_te), emb_te])
        cb_hyb = CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, auto_class_weights="Balanced", random_seed=seed, verbose=0)
        cb_hyb.fit(Xh_tr, y_tr)
        ph_va = cb_hyb.predict_proba(Xh_va)[:, 1]
        ph_te = cb_hyb.predict_proba(Xh_te)[:, 1]
        cal_h = select_best_calibrator(ph_va, y_va, seed=seed)
        ph_va_c = apply_calibrator_spec(ph_va, cal_h["selected"])
        ph_te_c = apply_calibrator_spec(ph_te, cal_h["selected"])
        ep_res["hybrid_catboost_plus_biofusion_emb"] = {
            "val": evaluate_classification(y_va, ph_va_c),
            "test": evaluate_classification(y_te, ph_te_c),
            "calibrator": cal_h["selected"].get("method"),
        }

        # Hybrid 2: Validation-weighted soft ensemble (BioFusion-MoE v3 + CatBoost + LightGBM)
        best_w = (0.34, 0.33, 0.33)
        best_val_score = -1.0
        for w_bf in (0.1, 0.25, 0.4, 0.5, 0.7):
            for w_cb in (0.15, 0.3, 0.45):
                w_lg = max(0.0, 1.0 - w_bf - w_cb)
                blend_va = w_bf * p_bf_va + w_cb * va_probs["catboost"] + w_lg * va_probs["lightgbm"]
                ev = evaluate_classification(y_va, blend_va)
                score = ev["roc_auc"] - 0.5 * ev["brier_score"]
                if score > best_val_score:
                    best_val_score = score
                    best_w = (round(w_bf, 3), round(w_cb, 3), round(w_lg, 3))
        blend_va_best = best_w[0] * p_bf_va + best_w[1] * va_probs["catboost"] + best_w[2] * va_probs["lightgbm"]
        blend_te_best = best_w[0] * p_bf_te + best_w[1] * te_probs["catboost"] + best_w[2] * te_probs["lightgbm"]
        ep_res["hybrid_ensemble_v3_cb_lgb"] = {
            "weights": {"biofusion_v3": best_w[0], "catboost": best_w[1], "lightgbm": best_w[2]},
            "val": evaluate_classification(y_va, blend_va_best),
            "test": evaluate_classification(y_te, blend_te_best),
            "conformal": _eval_conformal_classification(y_va, blend_va_best, y_te, blend_te_best),
        }

        out[endpoint] = ep_res
    return out


def run_smoke_test(cache_dir: str, out_dir: Path) -> None:
    print(f"=== SMOKE TEST START | RAM_RSS={_rss_mb()} MB ===")
    t0 = time.time()
    records, excluded = prepare_clean_records(cache_dir=cache_dir, limit=240, num_conformers=1)
    assign = scaffold_split(records, val_ratio=0.15, test_ratio=0.15, seed=42)
    verify_no_leakage(records, assign, check_scaffolds=True, raise_on_failure=True)
    by_id = {r.id: r for r in records}
    tr, va, te = [by_id[i] for i in assign["train"]], [by_id[i] for i in assign["val"]], [by_id[i] for i in assign["test"]]
    res = train_biofusion_moe(
        tr,
        va,
        te,
        artifact_dir=out_dir / "smoke",
        config={
            "epochs": 4,
            "patience": 4,
            "d_model": 96,
            "lr": 5e-4,
            "weight_decay": 5e-3,
            "dropout": 0.2,
            "batch_size": 64,
            "num_conformers": 1,
            "feature_set": "v3_rich",
            "pos_weight_mode": "sqrt_balanced",
            "use_dynamic_weighting": False,
            "task_weights": {"hia_binary": 2.5, "hob_ordinal": 3.0, "pgp": 0.6, "permeability": 0.5, "solubility": 0.3, "pk_consistency": 0.4},
            "train_continuous_if_insufficient": False,
            "selection_metric": "roc_auc",
            "calibration_method": "auto",
            "seed": 42,
        },
    )
    elapsed = round(time.time() - t0, 2)
    print(
        f"SMOKE DONE in {elapsed}s | RAM_RSS={_rss_mb()} MB | "
        f"curves={res['learning_curves']} | metrics_val={res['metrics_val']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "hpo", "multiseed", "ablations", "compare", "full"), default="smoke")
    parser.add_argument("--cache-dir", default="./data/datasets")
    parser.add_argument("--output-dir", default="./artifacts/models/tdc_hob_v3")
    parser.add_argument("--processed-dir", default="./data/processed/tdc_adme_v3")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.mode == "smoke":
        run_smoke_test(args.cache_dir, out_dir)
        return

    t_start = time.time()
    dev_info = resolve_device()
    proc_dir = Path(args.processed_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== V3 PIPELINE [{args.mode}] | device={dev_info.resolved} | RAM_RSS={_rss_mb()} MB ===", flush=True)
    records, excluded = prepare_clean_records(
        cache_dir=args.cache_dir,
        limit=0,
        num_conformers=1,
        conformer_cache_file=proc_dir / "conformer_cache_1.pt",
    )
    by_id = {r.id: r for r in records}

    # Save reproducible clean dataset & split manifests for seeds 42, 101, 2025
    ds_hashes = _dataset_hashes(Path(args.cache_dir))

    splits: dict[int, dict[str, list[str]]] = {}
    for seed in (42, 101, 2025):
        manifest_path = proc_dir / f"split_manifest_seed{seed}.json"
        assign = scaffold_split(records, val_ratio=0.15, test_ratio=0.15, seed=seed)
        leak = verify_no_leakage(records, assign, check_scaffolds=True, raise_on_failure=True)
        splits[seed] = assign
        manifest_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "dataset_sha256": ds_hashes,
                    "total_usable": len(records),
                    "excluded_count": len(excluded),
                    "excluded": excluded,
                    "leakage_check": leak,
                    "split_counts": {k: len(v) for k, v in assign.items()},
                    "splits": assign,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    cleaned_path = proc_dir / "cleaned_tdc_multitask.jsonl"
    if not cleaned_path.exists():
        with cleaned_path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(
                    json.dumps(
                        {
                            "id": r.id,
                            "name": r.name,
                            "standardized_smiles": r.canonical_smiles,
                            "inchikey": r.inchikey,
                            "murcko_scaffold": r.murcko_scaffold,
                            **{k: getattr(r, k) for k in TARGET_FIELDS},
                        }
                    )
                    + "\n"
                )

    stages_dir = out_dir / "stages"
    stages_dir.mkdir(parents=True, exist_ok=True)

    s42 = splits[42]
    tr42 = [by_id[i] for i in s42["train"]]
    va42 = [by_id[i] for i in s42["val"]]
    te42 = [by_id[i] for i in s42["test"]]

    candidate_configs = {
        "v3_weighted_balanced": {
            "epochs": 24,
            "patience": 6,
            "d_model": 96,
            "lr": 6e-4,
            "weight_decay": 1e-2,
            "dropout": 0.25,
            "batch_size": 128,
            "cpu_threads": 6,
            "num_conformers": 1,
            "feature_set": "v3_rich",
            "pos_weight_mode": "sqrt_balanced",
            "use_dynamic_weighting": False,
            "task_weights": {
                "hia_binary": 3.0,
                "hob_ordinal": 4.0,
                "pgp": 0.6,
                "permeability": 0.5,
                "solubility": 0.25,
                "pk_consistency": 0.5,
            },
            "train_continuous_if_insufficient": False,
            "selection_metric": "roc_auc",
            "calibration_method": "auto",
            "verbose": True,
        },
        "v3_dynamic_uncertainty": {
            "epochs": 24,
            "patience": 6,
            "d_model": 96,
            "lr": 6e-4,
            "weight_decay": 1e-2,
            "dropout": 0.25,
            "batch_size": 128,
            "cpu_threads": 6,
            "num_conformers": 1,
            "feature_set": "v3_rich",
            "pos_weight_mode": "sqrt_balanced",
            "use_dynamic_weighting": True,
            "train_continuous_if_insufficient": False,
            "selection_metric": "roc_auc",
            "calibration_method": "auto",
            "verbose": True,
        },
        "v3_focal_weighted": {
            "epochs": 24,
            "patience": 6,
            "d_model": 96,
            "lr": 6e-4,
            "weight_decay": 1e-2,
            "dropout": 0.25,
            "batch_size": 128,
            "cpu_threads": 6,
            "num_conformers": 1,
            "feature_set": "v3_rich",
            "use_focal": True,
            "pos_weight_mode": "sqrt_balanced",
            "use_dynamic_weighting": False,
            "task_weights": {
                "hia_binary": 3.0,
                "hob_ordinal": 4.0,
                "pgp": 0.6,
                "permeability": 0.5,
                "solubility": 0.25,
                "pk_consistency": 0.5,
            },
            "train_continuous_if_insufficient": False,
            "selection_metric": "roc_auc",
            "calibration_method": "auto",
            "verbose": True,
        },
    }

    hpo_file = stages_dir / "hpo.json"
    if args.mode in ("hpo", "full") or not hpo_file.exists():
        hpo_val_scores: dict[str, Any] = {}
        best_cfg_name = "v3_weighted_balanced"
        best_val_auc_mean = -1.0
        for cname, cfg in candidate_configs.items():
            t_c = time.time()
            res = train_biofusion_moe(
                tr42, va42, te42, artifact_dir=out_dir / f"hpo_{cname}", config={**cfg, "seed": 42}
            )
            mv = res["metrics_val"]
            val_hia_auc = mv.get("hia_binary", {}).get("roc_auc", 0.5)
            val_hob_auc = mv.get("hob_20", {}).get("roc_auc", 0.5)
            mean_auc = 0.4 * val_hia_auc + 0.6 * val_hob_auc
            hpo_val_scores[cname] = {
                "duration_sec": round(time.time() - t_c, 2),
                "best_epoch": res["best_epoch"],
                "val_hia_roc_auc": val_hia_auc,
                "val_hob20_roc_auc": val_hob_auc,
                "weighted_val_auc": round(mean_auc, 4),
                "val_metrics": mv,
            }
            print(f"HPO_CAND {cname} ({hpo_val_scores[cname]['duration_sec']}s, ep={res['best_epoch']}): val_hia_auc={val_hia_auc:.4f}, val_hob20_auc={val_hob_auc:.4f}")
            if mean_auc > best_val_auc_mean:
                best_val_auc_mean = mean_auc
                best_cfg_name = cname
        hpo_file.write_text(json.dumps({"best_cfg_name": best_cfg_name, "scores": hpo_val_scores}, indent=2), encoding="utf-8")
    else:
        hpo_data = json.loads(hpo_file.read_text(encoding="utf-8"))
        best_cfg_name = hpo_data["best_cfg_name"]
        hpo_val_scores = hpo_data["scores"]

    winning_cfg = candidate_configs[best_cfg_name]
    print(f"SELECTED_V3_CONFIG: {best_cfg_name}")
    if args.mode == "hpo":
        return

    ms_file = stages_dir / "multiseed.json"
    if args.mode in ("multiseed", "full") or not ms_file.exists():
        multiseed_results: dict[str, Any] = {}
        for seed in (42, 101, 2025):
            sp = splits[seed]
            s_tr, s_va, s_te = [by_id[i] for i in sp["train"]], [by_id[i] for i in sp["val"]], [by_id[i] for i in sp["test"]]
            dest = out_dir if seed == 42 else (out_dir / f"seed_{seed}")
            t_run = time.time()
            res = train_biofusion_moe(s_tr, s_va, s_te, artifact_dir=dest, config={**winning_cfg, "seed": seed})
            dur = round(time.time() - t_run, 2)
            multiseed_results[str(seed)] = {
                "duration_sec": dur,
                "best_epoch": res["best_epoch"],
                "metrics_raw": res["metrics"],
                "metrics_tuned": res["metrics_tuned"],
                "metrics_val": res["metrics_val"],
                "decision_thresholds": res["decision_thresholds"],
                "calibrator_specs": res["calibrator_specs"],
                "calibration_report": res["calibration_report"],
                "modality_weights": res["modality_weights"],
                "expert_utilization": res["expert_utilization"],
                "continuous_hia_supported": res["continuous_hia_supported"],
                "continuous_hob_supported": res["continuous_hob_supported"],
                "continuous_label_counts": res["continuous_label_counts"],
            }
            print(
                f"MULTISEED seed={seed} ({dur}s, epoch={res['best_epoch']}): "
                f"HIA auc={res['metrics']['hia_binary']['roc_auc']:.4f} tuned_bal={res['metrics_tuned']['hia_binary']['balanced_accuracy']:.4f} | "
                f"HOB20 auc={res['metrics']['hob_20']['roc_auc']:.4f} tuned_bal={res['metrics_tuned']['hob_20']['balanced_accuracy']:.4f}"
            )
        ms_file.write_text(json.dumps(multiseed_results, indent=2), encoding="utf-8")
    else:
        multiseed_results = json.loads(ms_file.read_text(encoding="utf-8"))
    if args.mode == "multiseed":
        return

    ab_file = stages_dir / "ablations.json"
    if args.mode in ("ablations", "full") or not ab_file.exists():
        ab_cfg = {**winning_cfg, "epochs": 16, "patience": 5}
        ablation_specs = {
            "tabular_only": {**ab_cfg, "enabled_modalities": (False, False, False, True)},
            "graph_only": {**ab_cfg, "enabled_modalities": (False, True, False, False)},
            "graph_plus_tabular": {**ab_cfg, "enabled_modalities": (False, True, False, True)},
            "sequence_plus_tabular": {**ab_cfg, "enabled_modalities": (True, False, False, True)},
            "no_biomoe": {**ab_cfg, "use_biomoe": False},
            "no_pk_layer": {**ab_cfg, "use_pk_layer": False},
            "fusion_weighted_avg": {**ab_cfg, "fusion_mode": "weighted_avg"},
            "fusion_concat": {**ab_cfg, "fusion_mode": "concat"},
            "full_biofusion_v3": winning_cfg,
        }
        ablation_results: dict[str, Any] = {}
        for aname, acfg in ablation_specs.items():
            if aname == "full_biofusion_v3":
                ares = multiseed_results["42"]
                ablation_results[aname] = {
                    "best_epoch": ares["best_epoch"],
                    "metrics_raw": ares["metrics_raw"],
                    "metrics_tuned": ares["metrics_tuned"],
                    "modality_weights": ares["modality_weights"],
                    "calibration_report": ares["calibration_report"],
                }
                continue
            t_ab = time.time()
            res = train_biofusion_moe(tr42, va42, te42, artifact_dir=out_dir / f"ablation_{aname}", config={**acfg, "seed": 42})
            ablation_results[aname] = {
                "duration_sec": round(time.time() - t_ab, 2),
                "best_epoch": res["best_epoch"],
                "metrics_raw": res["metrics"],
                "metrics_tuned": res["metrics_tuned"],
                "modality_weights": res["modality_weights"],
                "calibration_report": res["calibration_report"],
            }
            print(
                f"ABLATION {aname:22s} ({ablation_results[aname]['duration_sec']}s): "
                f"HIA auc={res['metrics']['hia_binary']['roc_auc']:.4f} | "
                f"HOB20 auc={res['metrics']['hob_20']['roc_auc']:.4f} tuned_bal={res['metrics_tuned']['hob_20']['balanced_accuracy']:.4f}"
            )
        ab_file.write_text(json.dumps(ablation_results, indent=2), encoding="utf-8")
    else:
        ablation_results = json.loads(ab_file.read_text(encoding="utf-8"))
    if args.mode == "ablations":
        return

    comp_42 = run_classical_and_hybrid(tr42, va42, te42, out_dir / "biofusion_moe.pt", seed=42)
    s2025 = splits[2025]
    comp_2025 = run_classical_and_hybrid(
        [by_id[i] for i in s2025["train"]],
        [by_id[i] for i in s2025["val"]],
        [by_id[i] for i in s2025["test"]],
        out_dir / "seed_2025" / "biofusion_moe.pt",
        seed=2025,
    )

    ckpt_size_mb = round((out_dir / "biofusion_moe.pt").stat().st_size / (1024**2), 2)
    summary = {
        "hardware": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "torch": torch.__version__,
            "device": dev_info.resolved,
            "system_ram_gb": dev_info.system_ram_gb,
            "peak_rss_mb": _rss_mb(),
        },
        "total_duration_sec": round(time.time() - t_start, 2),
        "checkpoint_size_mb": ckpt_size_mb,
        "selected_config_name": best_cfg_name,
        "selected_config": winning_cfg,
        "hpo_val_scores": hpo_val_scores,
        "multiseed_results": multiseed_results,
        "ablation_results": ablation_results,
        "comparison_seed42": comp_42,
        "comparison_seed2025": comp_2025,
        "dependency_versions": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("torch", "torch-geometric", "rdkit", "scikit-learn", "lightgbm", "catboost", "imbalanced-learn")
        },
    }
    (out_dir / "v3_validation_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"SAVED REPORT -> {out_dir / 'v3_validation_report.json'} | ckpt_mb={ckpt_size_mb} | RSS={_rss_mb()} MB")


if __name__ == "__main__":
    main()
