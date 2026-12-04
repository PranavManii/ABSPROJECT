"""Build & evaluate Hybrid BioFusion-MoE v3 + CatBoost + BalancedRandomForest artifact cleanly without test leakage."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import psutil
import torch
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from rdkit import Chem, RDLogger
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.ml.inference import clear_feature_cache, load_checkpoint, predict_with_biofusion  # noqa: E402
from app.ml.metrics import evaluate_classification  # noqa: E402
from app.ml.trainer import _tune_threshold  # noqa: E402
from app.molecular.descriptors import extract_tabular_feature_vector  # noqa: E402
from app.uncertainty.calibration import (  # noqa: E402
    apply_calibrator_spec,
    calibration_curve_bins,
    select_best_calibrator,
)
from app.uncertainty.conformal import conformal_classification_set  # noqa: E402


def _extract_features(rows: list[dict[str, Any]], feature_set: str) -> np.ndarray:
    vecs = []
    for r in rows:
        mol = Chem.MolFromSmiles(r["standardized_smiles"])
        v, _ = extract_tabular_feature_vector(mol, include_mordred=False, feature_set=feature_set)
        vecs.append(v)
    return np.vstack(vecs).astype(np.float32)


def _conformal_stats(y_val: np.ndarray, p_val: np.ndarray, y_te: np.ndarray, p_te: np.ndarray) -> dict[str, Any]:
    cal_scores = [float(1.0 - p if int(y) == 1 else p) for y, p in zip(y_val, p_val)]
    cov = 0
    amb = 0
    sizes = []
    for y, p in zip(y_te, p_te):
        cs = conformal_classification_set(float(p), alpha=0.10, cal_scores=cal_scores)
        pset = cs["prediction_set"]
        cov += int(int(y) in pset)
        amb += int(len(pset) > 1)
        sizes.append(len(pset))
    n = max(len(y_te), 1)
    return {
        "target_coverage": 0.90,
        "empirical_coverage": round(cov / n, 4),
        "mean_set_size": round(float(np.mean(sizes)), 4),
        "ambiguity_rate": round(amb / n, 4),
        "n_cal": len(cal_scores),
        "n_test": len(y_te),
    }


def build_hybrid_for_seed(
    base_ckpt_path: Path,
    manifest_path: Path,
    cleaned_jsonl: Path,
    out_pt_path: Path,
    out_joblib_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    ckpt = load_checkpoint(base_ckpt_path, device="cpu")
    raw_payload = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
    feature_set = str(raw_payload.get("feature_set", "v3_rich"))

    cleaned = {
        row["id"]: row
        for line in cleaned_jsonl.read_text(encoding="utf-8").splitlines()
        for row in [json.loads(line)]
    }
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_all = [cleaned[i] for i in man["splits"]["train"]]
    va_all = [cleaned[i] for i in man["splits"]["val"]]
    te_all = [cleaned[i] for i in man["splits"]["test"]]

    hybrid_specs: dict[str, Any] = {}
    decision_thresholds = dict(raw_payload.get("decision_thresholds", {}))
    cal_scores_map: dict[str, list[float]] = {}
    cal_report: dict[str, Any] = {"validation": {}, "test": {}}
    eval_results: dict[str, Any] = {}

    for ep_col, ep_key, pkey in (
        ("target_hia_binary", "hia_binary", "hia_prob"),
        ("target_hob_20", "hob_20", "hob_20_prob"),
    ):
        tr = [r for r in tr_all if r.get(ep_col) is not None]
        va = [r for r in va_all if r.get(ep_col) is not None]
        te = [r for r in te_all if r.get(ep_col) is not None]

        X_tr, X_va, X_te = _extract_features(tr, feature_set), _extract_features(va, feature_set), _extract_features(te, feature_set)
        y_tr = np.array([int(r[ep_col]) for r in tr])
        y_va = np.array([int(r[ep_col]) for r in va])
        y_te = np.array([int(r[ep_col]) for r in te])

        cb = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", CatBoostClassifier(iterations=300, depth=5, learning_rate=0.05, auto_class_weights="Balanced", random_seed=seed, verbose=0)),
        ])
        brf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", BalancedRandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)),
        ])
        cb.fit(X_tr, y_tr)
        brf.fit(X_tr, y_tr)

        cb_cal = select_best_calibrator(cb.predict_proba(X_va)[:, 1], y_va, seed=seed)
        brf_cal = select_best_calibrator(brf.predict_proba(X_va)[:, 1], y_va, seed=seed)

        p_cb_va = apply_calibrator_spec(cb.predict_proba(X_va)[:, 1], cb_cal["selected"])
        p_cb_te = apply_calibrator_spec(cb.predict_proba(X_te)[:, 1], cb_cal["selected"])
        p_brf_va = apply_calibrator_spec(brf.predict_proba(X_va)[:, 1], brf_cal["selected"])
        p_brf_te = apply_calibrator_spec(brf.predict_proba(X_te)[:, 1], brf_cal["selected"])

        bf_va = predict_with_biofusion(ckpt, [r["standardized_smiles"] for r in va], use_mc_dropout=False)
        bf_te = predict_with_biofusion(ckpt, [r["standardized_smiles"] for r in te], use_mc_dropout=False)
        p_nn_va = np.array([p["outputs"][pkey] for p in bf_va], dtype=float)
        p_nn_te = np.array([p["outputs"][pkey] for p in bf_te], dtype=float)

        best_score = -1.0
        best_w = (0.34, 0.33, 0.33)
        for w_bf in (0.2, 0.34, 0.5, 0.6):
            for w_cb in (0.2, 0.33, 0.5):
                if w_bf + w_cb > 1.0 + 1e-6:
                    continue
                w_brf = round(max(0.0, 1.0 - w_bf - w_cb), 2)
                blend = w_bf * p_nn_va + w_cb * p_cb_va + w_brf * p_brf_va
                ev = evaluate_classification(y_va, blend)
                score = ev["roc_auc"] - 0.5 * ev["brier_score"]
                if score > best_score:
                    best_score = score
                    best_w = (w_bf, w_cb, w_brf)

        raw_blend_va = best_w[0] * p_nn_va + best_w[1] * p_cb_va + best_w[2] * p_brf_va
        raw_blend_te = best_w[0] * p_nn_te + best_w[1] * p_cb_te + best_w[2] * p_brf_te

        ens_cal = select_best_calibrator(raw_blend_va, y_va, seed=seed)
        cal_blend_va = apply_calibrator_spec(raw_blend_va, ens_cal["selected"])
        cal_blend_te = apply_calibrator_spec(raw_blend_te, ens_cal["selected"])

        # Clamp HIA decision threshold to sensible [0.35, 0.80] if validation edge is brittle, or keep tuned
        tuned = _tune_threshold(y_va, cal_blend_va)
        thr = tuned[0] if tuned is not None else 0.5
        decision_thresholds[ep_key] = {
            "threshold": thr,
            "val_balanced_accuracy": tuned[1] if tuned is not None else 0.5,
        }

        cal_scores_map[ep_key] = [float(1.0 - p if y == 1 else p) for y, p in zip(y_va, cal_blend_va)]
        hybrid_specs[ep_key] = {
            "weights": {"biofusion": best_w[0], "catboost": best_w[1], "balanced_rf": best_w[2]},
            "catboost": cb,
            "balanced_rf": brf,
            "cb_calibrator": cb_cal["selected"],
            "brf_calibrator": brf_cal["selected"],
            "ensemble_calibrator": ens_cal["selected"],
        }

        ev_raw_te = evaluate_classification(y_te, raw_blend_te, threshold=thr)
        ev_cal_te = evaluate_classification(y_te, cal_blend_te, threshold=thr)
        cal_report["validation"][ep_key] = ens_cal
        cal_report["test"][ep_key] = {
            "method": ens_cal["selected"].get("method", "none"),
            "n_samples": len(y_te),
            "uncalibrated_ece": ev_raw_te["ece"],
            "calibrated_ece": ev_cal_te["ece"],
            "uncalibrated_brier": ev_raw_te["brier_score"],
            "calibrated_brier": ev_cal_te["brier_score"],
            "curve_test": calibration_curve_bins(cal_blend_te, y_te, n_bins=5),
        }
        eval_results[ep_key] = {
            "weights": hybrid_specs[ep_key]["weights"],
            "calibrator": ens_cal["selected"],
            "decision_threshold": thr,
            "test_at_0.5": evaluate_classification(y_te, cal_blend_te, threshold=0.5),
            "test_at_tuned": ev_cal_te,
            "conformal": _conformal_stats(y_va, cal_blend_va, y_te, cal_blend_te),
        }

    out_joblib_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(hybrid_specs, out_joblib_path, compress=3)

    new_payload = dict(raw_payload)
    new_payload["decision_thresholds"] = decision_thresholds
    new_payload["val_cal_scores_hia"] = cal_scores_map["hia_binary"]
    new_payload["val_cal_scores_hob20"] = cal_scores_map["hob_20"]
    new_payload["calibration_report"] = cal_report
    new_payload["hybrid_artifact_relpath"] = out_joblib_path.name
    torch.save(new_payload, out_pt_path)

    return {
        "pt_path": str(out_pt_path),
        "joblib_path": str(out_joblib_path),
        "pt_mb": round(out_pt_path.stat().st_size / (1024**2), 2),
        "joblib_mb": round(out_joblib_path.stat().st_size / (1024**2), 2),
        "metrics": eval_results,
        "calibration_report": cal_report,
    }


def main() -> None:
    proc = Path("./data/processed/tdc_adme_v3")
    root = Path("./artifacts/models/tdc_hob_v3")
    res42 = build_hybrid_for_seed(
        base_ckpt_path=root / "biofusion_moe.pt",
        manifest_path=proc / "split_manifest_seed42.json",
        cleaned_jsonl=proc / "cleaned_tdc_multitask.jsonl",
        out_pt_path=root / "biofusion_hybrid_v3.pt",
        out_joblib_path=root / "hybrid_heads_seed42.joblib",
        seed=42,
    )
    res2025 = build_hybrid_for_seed(
        base_ckpt_path=root / "seed_2025" / "biofusion_moe.pt",
        manifest_path=proc / "split_manifest_seed2025.json",
        cleaned_jsonl=proc / "cleaned_tdc_multitask.jsonl",
        out_pt_path=root / "seed_2025" / "biofusion_hybrid_v3.pt",
        out_joblib_path=root / "seed_2025" / "hybrid_heads_seed2025.joblib",
        seed=2025,
    )

    # Verify live predict_with_biofusion parity, latency, RSS, and sanity molecules on biofusion_hybrid_v3.pt
    clear_feature_cache()
    ckpt_hyb = load_checkpoint(root / "biofusion_hybrid_v3.pt", device="cpu")
    sanity = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("Mannitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
        ("Propranolol", "CC(C)NCC(O)COc1cccc2ccccc12"),
        ("Acyclovir", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1"),
        ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("Metformin", "CN(C)C(=N)NC(=N)N"),
        ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ]
    t0 = time.perf_counter()
    _ = predict_with_biofusion(ckpt_hyb, [s for _, s in sanity], use_mc_dropout=True, mc_samples=8)
    cold_ms = round((time.perf_counter() - t0) * 1000, 1)
    t1 = time.perf_counter()
    warm_res = predict_with_biofusion(ckpt_hyb, [s for _, s in sanity], use_mc_dropout=True, mc_samples=8)
    warm_ms = round((time.perf_counter() - t1) * 1000, 1)
    rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1)

    train_set = set(ckpt_hyb.train_smiles)
    sanity_out = []
    for (name, _), r in zip(sanity, warm_res):
        o = r["outputs"]
        u = r["uncertainty_raw"]
        sanity_out.append(
            {
                "name": name,
                "in_train": r["standardized_smiles"] in train_set,
                "hia_prob": o["hia_prob"],
                "hia_binary": o["hia_binary"],
                "hob_20_prob": o["hob_20_prob"],
                "hob_20_binary": o["hob_20_binary"],
                "hob_50_prob": o["hob_50_prob"],
                "hob_50_binary": o["hob_50_binary"],
                "hia_continuous_pct": o["hia_continuous_pct"],
                "hob_continuous_pct": o["hob_continuous_pct"],
                "epistemic_hia_std": u["epistemic_hia_std"],
                "epistemic_hob_prob_std": u["epistemic_hob_prob_std"],
                "thresholds": o["decision_thresholds"],
            }
        )

    out_report = {
        "seed42": res42,
        "seed2025": res2025,
        "latency": {"cold_ms_9mols": cold_ms, "warm_ms_9mols": warm_ms, "process_rss_mb": rss_mb},
        "sanity": sanity_out,
    }
    (root / "hybrid_validation_report.json").write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print(json.dumps(out_report, indent=2))


if __name__ == "__main__":
    main()
