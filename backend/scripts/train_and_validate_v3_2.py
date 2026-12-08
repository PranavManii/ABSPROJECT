"""Train, validate, and benchmark BioFusion-MoE Hybrid v3.2 candidates without modifying v3.1 production checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from rdkit import RDLogger
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")
BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app.ml.hybrid_v3_2 import (  # noqa: E402
    BioFusionV32Refiner,
    assemble_refiner_features,
    assemble_tree_features,
    extract_frozen_biofusion_features,
    load_v3_2_bundle,
    parse_hobpre_xlsx,
    predict_aux_adme,
    predict_with_v3_2,
)
from app.ml import inference as _inf_mod  # noqa: E402
from app.ml.inference import clear_feature_cache, load_checkpoint, predict_with_biofusion  # noqa: E402
from app.ml.metrics import evaluate_classification  # noqa: E402
from app.ml.trainer import _tune_threshold  # noqa: E402
from app.molecular.descriptors import extract_tabular_feature_vector  # noqa: E402
from app.molecular.standardization import standardize_smiles  # noqa: E402
from app.uncertainty.calibration import (  # noqa: E402
    apply_calibrator_spec,
    calibration_curve_bins,
    select_best_calibrator,
)
from app.uncertainty.conformal import conformal_classification_set  # noqa: E402
from app.uncertainty.domain import assess_applicability_domain  # noqa: E402


def _set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def _load_tdc_binary_table(
    tab_path: Path,
    excluded_iks: set[str],
    excluded_scaffolds: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    df = pd.read_csv(tab_path, sep="\t")
    by_ik: dict[str, dict[str, Any]] = {}
    stats = {"raw": len(df), "invalid": 0, "excluded_leakage": 0, "kept": 0}
    for _, row in df.iterrows():
        smi = str(row["Drug"]).strip()
        try:
            st = standardize_smiles(smi)
            y = int(float(row["Y"]) >= 0.5)
        except Exception:
            stats["invalid"] += 1
            continue
        if st.inchikey in excluded_iks or (st.murcko_scaffold and st.murcko_scaffold in excluded_scaffolds):
            stats["excluded_leakage"] += 1
            continue
        by_ik[st.inchikey] = {
            "inchikey": st.inchikey,
            "smiles": st.standardized_smiles,
            "mol": st.mol,
            "y": y,
        }
    rows = list(by_ik.values())
    stats["kept"] = len(rows)
    return rows, stats


def _fit_aux_adme_models(
    datasets_dir: Path,
    excluded_iks: set[str],
    excluded_scaffolds: set[str],
    seed: int,
) -> tuple[dict[str, Pipeline], dict[str, Any], dict[str, dict[str, float]]]:
    """Fit leak-free TDC CC BY 4.0 auxiliary CatBoost models and cache 5-fold OOF predictions."""
    specs = (
        ("cyp3a4", datasets_dir / "cyp3a4_substrate_carbonmangels.tab"),
        ("cyp2d6", datasets_dir / "cyp2d6_substrate_carbonmangels.tab"),
        ("cyp2c9", datasets_dir / "cyp2c9_substrate_carbonmangels.tab"),
        ("pampa", datasets_dir / "pampa_ncats.tab"),
        ("approved_pampa", datasets_dir / "approved_pampa_ncats.tab"),
    )
    models: dict[str, Pipeline] = {}
    provenance: dict[str, Any] = {}
    oof_maps: dict[str, dict[str, float]] = {}
    for name, path in specs:
        rows, st = _load_tdc_binary_table(path, excluded_iks, excluded_scaffolds)
        X = np.vstack(
            [extract_tabular_feature_vector(r["mol"], include_mordred=False, feature_set="v3_2")[0] for r in rows]
        ).astype(np.float32)
        y = np.asarray([r["y"] for r in rows], dtype=int)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y), dtype=float)
        for tr_i, va_i in skf.split(X, y):
            m = Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "clf",
                        CatBoostClassifier(
                            iterations=200,
                            depth=5,
                            learning_rate=0.05,
                            auto_class_weights="Balanced",
                            random_seed=seed,
                            verbose=0,
                        ),
                    ),
                ]
            )
            m.fit(X[tr_i], y[tr_i])
            oof[va_i] = m.predict_proba(X[va_i])[:, 1]
        cv_eval = evaluate_classification(y, oof)

        full = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "clf",
                    CatBoostClassifier(
                        iterations=240,
                        depth=5,
                        learning_rate=0.05,
                        auto_class_weights="Balanced",
                        random_seed=seed,
                        verbose=0,
                    ),
                ),
            ]
        )
        full.fit(X, y)
        models[name] = full
        provenance[name] = {**st, "cv_roc_auc": cv_eval["roc_auc"], "pos_rate": round(float(y.mean()), 4)}
        oof_maps[name] = {r["inchikey"]: float(oof[i]) for i, r in enumerate(rows)}
    return models, provenance, oof_maps


def _oof_or_full_aux_probs(
    rows: list[dict[str, Any]],
    tab_v3_2: np.ndarray,
    full_aux_models: dict[str, Pipeline],
    oof_maps: dict[str, dict[str, float]],
    is_train: bool,
) -> np.ndarray:
    """Use precomputed OOF predictions where training compounds appear in auxiliary datasets."""
    if not is_train:
        return predict_aux_adme(full_aux_models, tab_v3_2)

    names = ("cyp3a4", "cyp2d6", "cyp2c9", "pampa", "approved_pampa")
    train_iks = [r["inchikey"] for r in rows]
    cols = []
    for name in names:
        preds = full_aux_models[name].predict_proba(tab_v3_2)[:, 1].astype(np.float32)
        ik_map = oof_maps.get(name, {})
        for r_idx, ik in enumerate(train_iks):
            if ik in ik_map:
                preds[r_idx] = float(ik_map[ik])
        cols.append(preds)
    return np.column_stack(cols).astype(np.float32)


def _fit_single_refiner(
    x_tr_s: np.ndarray,
    lt: np.ndarray,
    yt: np.ndarray,
    mt: np.ndarray,
    seed: int,
    max_epochs: int = 45,
) -> BioFusionV32Refiner:
    _set_seeds(seed)
    refiner = BioFusionV32Refiner(in_dim=x_tr_s.shape[1], hidden_dim=64, dropout=0.30)
    opt = torch.optim.AdamW(refiner.parameters(), lr=1.5e-3, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    task_weights = torch.tensor([0.25, 2.0, 1.0], dtype=torch.float32)

    xt_t = torch.tensor(x_tr_s, dtype=torch.float32)
    lt_t = torch.tensor(lt, dtype=torch.float32)
    yt_t = torch.tensor(yt, dtype=torch.float32)
    mt_t = torch.tensor(mt, dtype=torch.float32)

    for _epoch in range(1, max_epochs + 1):
        refiner.train()
        perm = torch.randperm(len(xt_t))
        for start in range(0, len(xt_t), 64):
            idx = perm[start : start + 64]
            opt.zero_grad()
            out_l = refiner(lt_t[idx], xt_t[idx])
            delta = out_l - lt_t[idx]
            loss_mat = bce(out_l, yt_t[idx]) * mt_t[idx] * task_weights
            denom = mt_t[idx].sum().clamp(min=1.0)
            loss = loss_mat.sum() / denom + 1.5e-2 * (delta.pow(2) * mt_t[idx]).sum() / denom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.5)
            opt.step()
        sched.step()

    refiner.eval()
    return refiner


def _train_refiner_with_oof(
    ref_x_tr: np.ndarray,
    logits3_tr: np.ndarray,
    y_mat_tr: np.ndarray,
    mask_tr: np.ndarray,
    seed: int,
    max_epochs: int = 45,
) -> tuple[BioFusionV32Refiner, StandardScaler, np.ndarray, dict[str, Any]]:
    """Train residual neural refiner without validation peeking and return 5-fold OOF probabilities."""
    # Stratify folds by primary HOB20 / HIA availability signature
    strat_key = mask_tr[:, 1].astype(int) * 2 + (y_mat_tr[:, 1] * mask_tr[:, 1]).astype(int)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros_like(y_mat_tr, dtype=np.float32)

    for fold_i, (tr_i, va_i) in enumerate(skf.split(ref_x_tr, strat_key)):
        sc_f = StandardScaler()
        xf_tr = sc_f.fit_transform(ref_x_tr[tr_i]).astype(np.float32)
        xf_va = sc_f.transform(ref_x_tr[va_i]).astype(np.float32)
        m_f = _fit_single_refiner(
            xf_tr, logits3_tr[tr_i], y_mat_tr[tr_i], mask_tr[tr_i], seed=seed + fold_i + 1, max_epochs=max_epochs
        )
        with torch.no_grad():
            oof_probs[va_i] = torch.sigmoid(
                m_f(torch.tensor(logits3_tr[va_i], dtype=torch.float32), torch.tensor(xf_va, dtype=torch.float32))
            ).numpy()

    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(ref_x_tr).astype(np.float32)
    refiner = _fit_single_refiner(x_tr_s, logits3_tr, y_mat_tr, mask_tr, seed=seed, max_epochs=max_epochs)
    return refiner, scaler, oof_probs, {"epochs": max_epochs, "in_dim": int(ref_x_tr.shape[1])}


def _build_base_estimators(seed: int) -> tuple[Pipeline, Pipeline, Pipeline]:
    cb = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                CatBoostClassifier(
                    iterations=360,
                    depth=5,
                    learning_rate=0.04,
                    l2_leaf_reg=6.0,
                    auto_class_weights="Balanced",
                    random_seed=seed,
                    verbose=0,
                ),
            ),
        ]
    )
    brf = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                BalancedRandomForestClassifier(
                    n_estimators=320,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    et = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return cb, brf, et


def _fit_endpoint_ensemble(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    oof_nn_tr: np.ndarray,
    p_nn_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    p_nn_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    p_nn_te: np.ndarray,
    seed: int,
    ep_key: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    # 5-fold OOF on train for honest weight selection without peeking at validation split
    min_class = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1))) if len(y_tr) > 0 else 0
    if len(y_tr) >= 50 and min_class >= 5:
        n_splits = 5
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_cb = np.zeros(len(y_tr), dtype=float)
        oof_brf = np.zeros(len(y_tr), dtype=float)
        oof_et = np.zeros(len(y_tr), dtype=float)
        for fold_i, (tr_i, va_i) in enumerate(skf.split(X_tr, y_tr)):
            cb_f, brf_f, et_f = _build_base_estimators(seed + fold_i + 1)
            cb_f.fit(X_tr[tr_i], y_tr[tr_i])
            brf_f.fit(X_tr[tr_i], y_tr[tr_i])
            et_f.fit(X_tr[tr_i], y_tr[tr_i])
            oof_cb[va_i] = cb_f.predict_proba(X_tr[va_i])[:, 1]
            oof_brf[va_i] = brf_f.predict_proba(X_tr[va_i])[:, 1]
            oof_et[va_i] = et_f.predict_proba(X_tr[va_i])[:, 1]

        best_score = -1e9
        best_w = (0.5, 0.5, 0.0, 0.0) if ep_key == "hia_binary" else (0.25, 0.35, 0.20, 0.20)
        if ep_key == "hia_binary":
            for w_ref in (0.3, 0.4, 0.5, 0.6, 0.7):
                w_cb = round(1.0 - w_ref, 2)
                blend_oof = w_ref * oof_nn_tr + w_cb * oof_cb
                ev = evaluate_classification(y_tr, blend_oof)
                l2_pen = 0.01 * (w_ref**2 + w_cb**2)
                score = ev["roc_auc"] - 0.5 * ev["brier_score"] - l2_pen
                if score > best_score:
                    best_score = score
                    best_w = (w_ref, w_cb, 0.0, 0.0)
        else:
            for w_ref in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                for w_cb in (0.1, 0.2, 0.3, 0.4, 0.5):
                    for w_brf in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                        w_et = round(1.0 - w_ref - w_cb - w_brf, 2)
                        if w_et < -1e-6 or w_et > 0.5:
                            continue
                        w_et = max(0.0, w_et)
                        blend_oof = w_ref * oof_nn_tr + w_cb * oof_cb + w_brf * oof_brf + w_et * oof_et
                        ev = evaluate_classification(y_tr, blend_oof)
                        l2_pen = 0.015 * (w_ref**2 + w_cb**2 + w_brf**2 + w_et**2)
                        score = ev["roc_auc"] - 0.5 * ev["brier_score"] - l2_pen
                        if score > best_score:
                            best_score = score
                            best_w = (w_ref, w_cb, w_brf, w_et)
    else:
        best_w = (0.35, 0.25, 0.20, 0.20)

    cb, brf, et = _build_base_estimators(seed)
    cb.fit(X_tr, y_tr)
    brf.fit(X_tr, y_tr)
    et.fit(X_tr, y_tr)

    nn_cal = select_best_calibrator(p_nn_va, y_va, seed=seed)
    cb_cal = select_best_calibrator(cb.predict_proba(X_va)[:, 1], y_va, seed=seed)
    brf_cal = select_best_calibrator(brf.predict_proba(X_va)[:, 1], y_va, seed=seed)
    et_cal = select_best_calibrator(et.predict_proba(X_va)[:, 1], y_va, seed=seed)

    p_nn_va_c = apply_calibrator_spec(p_nn_va, nn_cal["selected"])
    p_cb_va_c = apply_calibrator_spec(cb.predict_proba(X_va)[:, 1], cb_cal["selected"])
    p_brf_va_c = apply_calibrator_spec(brf.predict_proba(X_va)[:, 1], brf_cal["selected"])
    p_et_va_c = apply_calibrator_spec(et.predict_proba(X_va)[:, 1], et_cal["selected"])

    p_nn_te_c = apply_calibrator_spec(p_nn_te, nn_cal["selected"])
    p_cb_te_c = apply_calibrator_spec(cb.predict_proba(X_te)[:, 1], cb_cal["selected"])
    p_brf_te_c = apply_calibrator_spec(brf.predict_proba(X_te)[:, 1], brf_cal["selected"])
    p_et_te_c = apply_calibrator_spec(et.predict_proba(X_te)[:, 1], et_cal["selected"])

    raw_blend_va = (
        best_w[0] * p_nn_va_c + best_w[1] * p_cb_va_c + best_w[2] * p_brf_va_c + best_w[3] * p_et_va_c
    )
    raw_blend_te = (
        best_w[0] * p_nn_te_c + best_w[1] * p_cb_te_c + best_w[2] * p_brf_te_c + best_w[3] * p_et_te_c
    )

    ens_cal = select_best_calibrator(raw_blend_va, y_va, seed=seed)
    cal_blend_va = apply_calibrator_spec(raw_blend_va, ens_cal["selected"])
    cal_blend_te = apply_calibrator_spec(raw_blend_te, ens_cal["selected"])

    tuned = _tune_threshold(y_va, cal_blend_va)
    thr = tuned[0] if tuned is not None else 0.5
    ev_raw_te = evaluate_classification(y_te, raw_blend_te, threshold=thr)
    ev_cal_te = evaluate_classification(y_te, cal_blend_te, threshold=thr)

    ep_spec = {
        "weights": {
            "refiner": best_w[0],
            "catboost": best_w[1],
            "balanced_rf": best_w[2],
            "extra_trees": best_w[3],
        },
        "catboost": cb,
        "balanced_rf": brf,
        "extra_trees": et,
        "nn_calibrator": nn_cal["selected"],
        "cb_calibrator": cb_cal["selected"],
        "brf_calibrator": brf_cal["selected"],
        "et_calibrator": et_cal["selected"],
        "ensemble_calibrator": ens_cal["selected"],
    }
    ep_metrics = {
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "n_test": int(len(y_te)),
        "weights": ep_spec["weights"],
        "calibrator": ens_cal["selected"],
        "decision_threshold": round(float(thr), 4),
        "val_balanced_accuracy": round(float(tuned[1]), 4) if tuned is not None else 0.5,
        "test_at_0.5": evaluate_classification(y_te, cal_blend_te, threshold=0.5),
        "test_at_tuned": ev_cal_te,
        "conformal": _conformal_stats(y_va, cal_blend_va, y_te, cal_blend_te),
    }
    ep_cal = {
        "validation": ens_cal,
        "test": {
            "method": ens_cal["selected"].get("method", "none"),
            "n_samples": int(len(y_te)),
            "uncalibrated_ece": ev_raw_te["ece"],
            "calibrated_ece": ev_cal_te["ece"],
            "uncalibrated_brier": ev_raw_te["brier_score"],
            "calibrated_brier": ev_cal_te["brier_score"],
            "curve_test": calibration_curve_bins(cal_blend_te, y_te, n_bins=5),
        },
    }
    return ep_spec, ep_metrics, ep_cal, cal_blend_va, cal_blend_te


def _ad_breakdown(
    smiles_list: list[str],
    embeddings: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    train_smiles: list[str],
    train_embeddings: np.ndarray,
) -> dict[str, Any]:
    buckets: dict[str, list[tuple[int, float]]] = {
        "in_domain": [],
        "warning_boundary": [],
        "out_of_domain": [],
    }
    for smi, emb, yt, yp in zip(smiles_list, embeddings, y_true, y_prob):
        ad = assess_applicability_domain(
            smi,
            train_smiles,
            query_embedding=emb,
            train_embeddings=train_embeddings,
        )
        buckets[ad["status"]].append((int(yt), float(yp)))

    summary: dict[str, Any] = {}
    for status, items in buckets.items():
        if not items:
            summary[status] = {"n": 0}
            continue
        ys = np.array([x[0] for x in items], dtype=int)
        ps = np.array([x[1] for x in items], dtype=float)
        preds = (ps >= threshold).astype(int)
        err = float(np.mean(preds != ys))
        entry: dict[str, Any] = {
            "n": len(items),
            "error_rate_at_tuned": round(err, 4),
            "brier": round(float(np.mean((ps - ys) ** 2)), 4),
        }
        if len(np.unique(ys)) > 1:
            entry["roc_auc"] = evaluate_classification(ys, ps, threshold=threshold)["roc_auc"]
        summary[status] = entry
    return summary


def run_variant_for_seed(
    variant_name: str,
    seed: int,
    base_ckpt_path: Path,
    manifest_path: Path,
    cleaned: dict[str, dict[str, Any]],
    datasets_dir: Path,
    ext_test1: list[dict[str, Any]],
    ext_test2: list[dict[str, Any]],
    ext_union: list[dict[str, Any]],
    extra_hob_train: list[dict[str, Any]],
    out_dir: Path,
    save_artifacts: bool,
    feat_memo: dict[str, dict[str, Any]] | None = None,
    aux_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _set_seeds(seed)
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr_base = [cleaned[i] for i in man["splits"]["train"]]
    va_base = [cleaned[i] for i in man["splits"]["val"]]
    te_base = [cleaned[i] for i in man["splits"]["test"]]

    # Leak-free exclusion set across val, test, AND external HOB Test 1 & 2
    heldout_all = va_base + te_base + ext_union
    excluded_iks = {r["inchikey"] for r in heldout_all}
    excluded_scaffolds = {r["murcko_scaffold"] for r in heldout_all if r.get("murcko_scaffold")}

    # If adding extra_hob_train (v3.2-HOB+), strictly exclude any matching inchikey OR scaffold in val/test/ext!
    filtered_extra_hob: list[dict[str, Any]] = []
    if extra_hob_train:
        base_train_iks = {r["inchikey"] for r in tr_base}
        for r in extra_hob_train:
            if r["inchikey"] in excluded_iks or r["inchikey"] in base_train_iks:
                continue
            if r.get("murcko_scaffold") and r["murcko_scaffold"] in excluded_scaffolds:
                continue
            filtered_extra_hob.append(r)

    tr_all_full = tr_base + filtered_extra_hob
    tr_all = [
        r
        for r in tr_all_full
        if any(r.get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]
    va_eval_rows = [
        r
        for r in va_base
        if any(r.get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]
    te_eval_rows = [
        r
        for r in te_base
        if any(r.get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]

    base_ckpt = load_checkpoint(base_ckpt_path, device="cpu")
    feats_tr = extract_frozen_biofusion_features(base_ckpt, [r["standardized_smiles"] for r in tr_all], memo=feat_memo)
    feats_va = extract_frozen_biofusion_features(base_ckpt, [r["standardized_smiles"] for r in va_eval_rows], memo=feat_memo)
    feats_te = extract_frozen_biofusion_features(base_ckpt, [r["standardized_smiles"] for r in te_eval_rows], memo=feat_memo)
    feats_ext1 = extract_frozen_biofusion_features(base_ckpt, [r["standardized_smiles"] for r in ext_test1], memo=feat_memo)
    feats_ext_u = extract_frozen_biofusion_features(base_ckpt, [r["standardized_smiles"] for r in ext_union], memo=feat_memo)

    if aux_cache is not None and "models" in aux_cache:
        aux_models = aux_cache["models"]
        aux_prov = aux_cache["prov"]
        aux_oofs = aux_cache["oofs"]
    else:
        aux_models, aux_prov, aux_oofs = _fit_aux_adme_models(
            datasets_dir=datasets_dir,
            excluded_iks=excluded_iks,
            excluded_scaffolds=excluded_scaffolds,
            seed=seed,
        )
        if aux_cache is not None:
            aux_cache["models"] = aux_models
            aux_cache["prov"] = aux_prov
            aux_cache["oofs"] = aux_oofs

    aux_tr = _oof_or_full_aux_probs(
        tr_all, feats_tr["tab_v3_2"], aux_models, aux_oofs, is_train=True
    )
    aux_va = predict_aux_adme(aux_models, feats_va["tab_v3_2"])
    aux_te = predict_aux_adme(aux_models, feats_te["tab_v3_2"])
    aux_ext1 = predict_aux_adme(aux_models, feats_ext1["tab_v3_2"])
    aux_ext_u = predict_aux_adme(aux_models, feats_ext_u["tab_v3_2"])

    va_base = va_eval_rows
    te_base = te_eval_rows

    ref_x_tr = assemble_refiner_features(feats_tr, aux_tr)
    ref_x_va = assemble_refiner_features(feats_va, aux_va)
    ref_x_te = assemble_refiner_features(feats_te, aux_te)
    ref_x_ext1 = assemble_refiner_features(feats_ext1, aux_ext1)
    ref_x_ext_u = assemble_refiner_features(feats_ext_u, aux_ext_u)

    def _targets_and_masks(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        y_m = np.zeros((len(rows), 3), dtype=np.float32)
        m_m = np.zeros((len(rows), 3), dtype=np.float32)
        for i, r in enumerate(rows):
            for c_idx, col in enumerate(("target_hia_binary", "target_hob_20", "target_hob_50")):
                val = r.get(col)
                if val is not None:
                    y_m[i, c_idx] = float(int(val))
                    m_m[i, c_idx] = 1.0
        return y_m, m_m

    y_mat_tr, m_mat_tr = _targets_and_masks(tr_all)
    y_mat_va, m_mat_va = _targets_and_masks(va_base)

    refiner, ref_scaler, oof_ref_tr, ref_info = _train_refiner_with_oof(
        ref_x_tr=ref_x_tr,
        logits3_tr=feats_tr["frozen_logits_6"][:, :3],
        y_mat_tr=y_mat_tr,
        mask_tr=m_mat_tr,
        seed=seed,
    )

    def _ref_probs(logits3: np.ndarray, rx: np.ndarray) -> np.ndarray:
        refiner.eval()
        with torch.no_grad():
            return torch.sigmoid(
                refiner(
                    torch.tensor(logits3, dtype=torch.float32),
                    torch.tensor(ref_scaler.transform(rx).astype(np.float32), dtype=torch.float32),
                )
            ).numpy()

    p_ref_tr = _ref_probs(feats_tr["frozen_logits_6"][:, :3], ref_x_tr)
    p_ref_va = _ref_probs(feats_va["frozen_logits_6"][:, :3], ref_x_va)
    p_ref_te = _ref_probs(feats_te["frozen_logits_6"][:, :3], ref_x_te)
    p_ref_ext1 = _ref_probs(feats_ext1["frozen_logits_6"][:, :3], ref_x_ext1)
    p_ref_ext_u = _ref_probs(feats_ext_u["frozen_logits_6"][:, :3], ref_x_ext_u)

    tree_tr = assemble_tree_features(feats_tr, aux_tr)
    tree_va = assemble_tree_features(feats_va, aux_va)
    tree_te = assemble_tree_features(feats_te, aux_te)
    tree_ext1 = assemble_tree_features(feats_ext1, aux_ext1)
    tree_ext_u = assemble_tree_features(feats_ext_u, aux_ext_u)

    ep_specs: dict[str, Any] = {}
    ep_metrics: dict[str, Any] = {}
    ep_cals: dict[str, Any] = {}
    cal_scores_map: dict[str, list[float]] = {}
    decision_thresholds: dict[str, dict[str, float]] = {}
    val_probs_by_ep: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    test_probs_by_ep: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]] = {}
    ext_eval: dict[str, Any] = {}

    for col_idx, (ep_col, ep_key) in enumerate(
        (
            ("target_hia_binary", "hia_binary"),
            ("target_hob_20", "hob_20"),
            ("target_hob_50", "hob_50"),
        )
    ):
        tr_idx = [i for i, r in enumerate(tr_all) if r.get(ep_col) is not None]
        va_idx = [i for i, r in enumerate(va_base) if r.get(ep_col) is not None]
        te_idx = [i for i, r in enumerate(te_base) if r.get(ep_col) is not None]

        y_tr_e = np.array([int(tr_all[i][ep_col]) for i in tr_idx], dtype=int)
        y_va_e = np.array([int(va_base[i][ep_col]) for i in va_idx], dtype=int)
        y_te_e = np.array([int(te_base[i][ep_col]) for i in te_idx], dtype=int)

        spec, metrics, cal_info, cal_va, cal_te = _fit_endpoint_ensemble(
            X_tr=tree_tr[tr_idx],
            y_tr=y_tr_e,
            oof_nn_tr=oof_ref_tr[tr_idx, col_idx],
            p_nn_tr=p_ref_tr[tr_idx, col_idx],
            X_va=tree_va[va_idx],
            y_va=y_va_e,
            p_nn_va=p_ref_va[va_idx, col_idx],
            X_te=tree_te[te_idx],
            y_te=y_te_e,
            p_nn_te=p_ref_te[te_idx, col_idx],
            seed=seed,
            ep_key=ep_key,
        )
        ep_specs[ep_key] = spec
        ep_metrics[ep_key] = metrics
        ep_cals[ep_key] = cal_info
        decision_thresholds[ep_key] = {
            "threshold": float(metrics["decision_threshold"]),
            "val_balanced_accuracy": float(metrics["val_balanced_accuracy"]),
        }
        cal_scores_map[ep_key] = [float(1.0 - p if y == 1 else p) for y, p in zip(y_va_e, cal_va)]
        val_probs_by_ep[ep_key] = (y_va_e, cal_va)
        test_probs_by_ep[ep_key] = (
            y_te_e,
            cal_te,
            feats_te["fused_embedding"][te_idx],
            [te_base[i]["standardized_smiles"] for i in te_idx],
        )

        if ep_key in ("hob_20", "hob_50"):
            def _predict_ext(tx: np.ndarray, p_ref_vec: np.ndarray) -> np.ndarray:
                w = spec["weights"]
                pn = apply_calibrator_spec(p_ref_vec, spec["nn_calibrator"])
                pc = apply_calibrator_spec(spec["catboost"].predict_proba(tx)[:, 1], spec["cb_calibrator"])
                pb = apply_calibrator_spec(spec["balanced_rf"].predict_proba(tx)[:, 1], spec["brf_calibrator"])
                pe = apply_calibrator_spec(spec["extra_trees"].predict_proba(tx)[:, 1], spec["et_calibrator"])
                raw_b = w["refiner"] * pn + w["catboost"] * pc + w["balanced_rf"] * pb + w["extra_trees"] * pe
                return apply_calibrator_spec(raw_b, spec["ensemble_calibrator"])

            thr = float(metrics["decision_threshold"])
            p_ext1 = _predict_ext(tree_ext1, p_ref_ext1[:, col_idx])
            y_ext1 = np.array([int(r[ep_col]) for r in ext_test1], dtype=int)
            p_extu = _predict_ext(tree_ext_u, p_ref_ext_u[:, col_idx])
            y_extu = np.array([int(r[ep_col]) for r in ext_union], dtype=int)
            ext_eval[ep_key] = {
                "hobpre_test1_unseen": {
                    "at_0.5": evaluate_classification(y_ext1, p_ext1, threshold=0.5),
                    "at_tuned": evaluate_classification(y_ext1, p_ext1, threshold=thr),
                    "conformal": _conformal_stats(y_va_e, cal_va, y_ext1, p_ext1),
                },
                "hobpre_union_unseen": {
                    "at_0.5": evaluate_classification(y_extu, p_extu, threshold=0.5),
                    "at_tuned": evaluate_classification(y_extu, p_extu, threshold=thr),
                    "conformal": _conformal_stats(y_va_e, cal_va, y_extu, p_extu),
                },
            }

    # Preserve full base AD domain references + append any newly added extra HOB training compounds
    if filtered_extra_hob:
        extra_feats = extract_frozen_biofusion_features(
            base_ckpt, [r["standardized_smiles"] for r in filtered_extra_hob], memo=feat_memo
        )
        train_smiles = list(base_ckpt.train_smiles or [r["standardized_smiles"] for r in tr_base]) + [
            r["standardized_smiles"] for r in filtered_extra_hob
        ]
        if len(base_ckpt.train_embeddings) > 0:
            train_embeddings = np.vstack([base_ckpt.train_embeddings, extra_feats["fused_embedding"]]).astype(
                np.float32
            )
        else:
            train_embeddings = feats_tr["fused_embedding"]
    else:
        train_smiles = list(base_ckpt.train_smiles or [r["standardized_smiles"] for r in tr_all])
        train_embeddings = (
            np.asarray(base_ckpt.train_embeddings, dtype=np.float32)
            if len(base_ckpt.train_embeddings) > 0
            else feats_tr["fused_embedding"]
        )

    ad_breakdown = {
        ep_key: _ad_breakdown(
            smiles_list=s_list,
            embeddings=emb_m,
            y_true=yt_e,
            y_prob=yp_e,
            threshold=decision_thresholds[ep_key]["threshold"],
            train_smiles=train_smiles,
            train_embeddings=train_embeddings,
        )
        for ep_key, (yt_e, yp_e, emb_m, s_list) in test_probs_by_ep.items()
    }

    saved_paths: dict[str, Any] = {}
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)
        pt_path = out_dir / ("biofusion_hybrid_v3_2.pt" if seed == 42 else f"biofusion_hybrid_v3_2_seed{seed}.pt")
        joblib_path = out_dir / (
            "hybrid_heads_v3_2.joblib" if seed == 42 else f"hybrid_heads_v3_2_seed{seed}.joblib"
        )
        joblib.dump(
            {
                "version": "3.2",
                "variant": variant_name,
                "aux_models": aux_models,
                "refiner_scaler": ref_scaler,
                "endpoints": ep_specs,
            },
            joblib_path,
            compress=3,
        )
        base_rel = os.path.relpath(base_ckpt_path.resolve(), out_dir.resolve())
        torch.save(
            {
                "version": "3.2",
                "variant": variant_name,
                "seed": seed,
                "base_checkpoint_relpath": base_rel,
                "hybrid_artifact_relpath": joblib_path.name,
                "refiner_config": {"in_dim": int(ref_x_tr.shape[1]), "hidden_dim": 64, "dropout": 0.30},
                "refiner_state_dict": refiner.state_dict(),
                "decision_thresholds": decision_thresholds,
                "val_cal_scores_hia": cal_scores_map["hia_binary"],
                "val_cal_scores_hob20": cal_scores_map["hob_20"],
                "val_cal_scores_hob50": cal_scores_map["hob_50"],
                "train_smiles": train_smiles,
                "train_embeddings": train_embeddings.astype(np.float32),
                "aux_provenance": aux_prov,
                "extra_hob_count": len(filtered_extra_hob),
            },
            pt_path,
        )
        saved_paths = {
            "pt_path": str(pt_path),
            "joblib_path": str(joblib_path),
            "pt_mb": round(pt_path.stat().st_size / (1024**2), 2),
            "joblib_mb": round(joblib_path.stat().st_size / (1024**2), 2),
        }

    return {
        "variant": variant_name,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "extra_hob_train_added": len(filtered_extra_hob),
        "refiner_training": ref_info,
        "aux_provenance": aux_prov,
        "metrics": ep_metrics,
        "calibration": ep_cals,
        "external_unseen_hob": ext_eval,
        "ad_test_breakdown": ad_breakdown,
        "artifacts": saved_paths,
    }


def eval_v3_1_baseline(
    seed: int,
    hyb_ckpt_path: Path,
    manifest_path: Path,
    cleaned: dict[str, dict[str, Any]],
    ext_test1: list[dict[str, Any]],
    ext_union: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate existing frozen v3.1 artifact on identical held-out & external unseen splits."""
    ckpt = load_checkpoint(hyb_ckpt_path, device="cpu")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    va_base = [
        cleaned[i]
        for i in man["splits"]["val"]
        if any(cleaned[i].get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]
    te_base = [
        cleaned[i]
        for i in man["splits"]["test"]
        if any(cleaned[i].get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]

    preds_va = predict_with_biofusion(ckpt, [r["standardized_smiles"] for r in va_base], use_mc_dropout=False)
    preds_te = predict_with_biofusion(ckpt, [r["standardized_smiles"] for r in te_base], use_mc_dropout=False)
    preds_ext_u = predict_with_biofusion(ckpt, [r["standardized_smiles"] for r in ext_union], use_mc_dropout=False)
    ext_by_smi = {r["standardized_smiles"]: pr for r, pr in zip(ext_union, preds_ext_u)}
    preds_ext1 = [ext_by_smi[r["standardized_smiles"]] for r in ext_test1]

    out: dict[str, Any] = {"seed": seed, "metrics": {}, "external_unseen_hob": {}}
    thrs = ckpt.decision_thresholds
    for ep_col, ep_key, pkey in (
        ("target_hia_binary", "hia_binary", "hia_prob"),
        ("target_hob_20", "hob_20", "hob_20_prob"),
        ("target_hob_50", "hob_50", "hob_50_prob"),
    ):
        va_idx = [i for i, r in enumerate(va_base) if r.get(ep_col) is not None]
        te_idx = [i for i, r in enumerate(te_base) if r.get(ep_col) is not None]
        y_va = np.array([int(va_base[i][ep_col]) for i in va_idx], dtype=int)
        y_te = np.array([int(te_base[i][ep_col]) for i in te_idx], dtype=int)
        p_va = np.array([preds_va[i]["outputs"][pkey] for i in va_idx], dtype=float)
        p_te = np.array([preds_te[i]["outputs"][pkey] for i in te_idx], dtype=float)
        thr = float(thrs.get(ep_key, {}).get("threshold", 0.5))
        out["metrics"][ep_key] = {
            "decision_threshold": round(thr, 4),
            "test_at_0.5": evaluate_classification(y_te, p_te, threshold=0.5),
            "test_at_tuned": evaluate_classification(y_te, p_te, threshold=thr),
            "conformal": _conformal_stats(y_va, p_va, y_te, p_te),
        }
        if ep_key in ("hob_20", "hob_50"):
            y_e1 = np.array([int(r[ep_col]) for r in ext_test1], dtype=int)
            p_e1 = np.array([pr["outputs"][pkey] for pr in preds_ext1], dtype=float)
            y_eu = np.array([int(r[ep_col]) for r in ext_union], dtype=int)
            p_eu = np.array([pr["outputs"][pkey] for pr in preds_ext_u], dtype=float)
            out["external_unseen_hob"][ep_key] = {
                "hobpre_test1_unseen": {
                    "at_0.5": evaluate_classification(y_e1, p_e1, threshold=0.5),
                    "at_tuned": evaluate_classification(y_e1, p_e1, threshold=thr),
                    "conformal": _conformal_stats(y_va, p_va, y_e1, p_e1),
                },
                "hobpre_union_unseen": {
                    "at_0.5": evaluate_classification(y_eu, p_eu, threshold=0.5),
                    "at_tuned": evaluate_classification(y_eu, p_eu, threshold=thr),
                    "conformal": _conformal_stats(y_va, p_va, y_eu, p_eu),
                },
            }
    out["ad_test_breakdown"] = {
        ep_key: _ad_breakdown(
            smiles_list=[te_base[i]["standardized_smiles"] for i in [j for j, r in enumerate(te_base) if r.get(ep_col) is not None]],
            embeddings=np.stack(
                [preds_te[i]["embedding"] for i in [j for j, r in enumerate(te_base) if r.get(ep_col) is not None]],
                axis=0,
            ),
            y_true=np.array(
                [int(te_base[i][ep_col]) for i in [j for j, r in enumerate(te_base) if r.get(ep_col) is not None]],
                dtype=int,
            ),
            y_prob=np.array(
                [preds_te[i]["outputs"][pkey] for i in [j for j, r in enumerate(te_base) if r.get(ep_col) is not None]],
                dtype=float,
            ),
            threshold=float(thrs.get(ep_key, {}).get("threshold", 0.5)),
            train_smiles=ckpt.train_smiles,
            train_embeddings=ckpt.train_embeddings,
        )
        for ep_col, ep_key, pkey in (
            ("target_hia_binary", "hia_binary", "hia_prob"),
            ("target_hob_20", "hob_20", "hob_20_prob"),
            ("target_hob_50", "hob_50", "hob_50_prob"),
        )
    }
    return out


def eval_saved_v3_2_checkpoint(
    variant_name: str,
    seed: int,
    pt_path: Path,
    manifest_path: Path,
    cleaned: dict[str, dict[str, Any]],
    ext_test1: list[dict[str, Any]],
    ext_union: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate an already-saved v3.2 bundle round-trip using predict_with_v3_2."""
    bundle = load_v3_2_bundle(pt_path, device="cpu")
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    va_base = [
        cleaned[i]
        for i in man["splits"]["val"]
        if any(cleaned[i].get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]
    te_base = [
        cleaned[i]
        for i in man["splits"]["test"]
        if any(cleaned[i].get(col) is not None for col in ("target_hia_binary", "target_hob_20", "target_hob_50"))
    ]

    preds_va = predict_with_v3_2(bundle, [r["standardized_smiles"] for r in va_base], use_mc_dropout=False)
    preds_te = predict_with_v3_2(bundle, [r["standardized_smiles"] for r in te_base], use_mc_dropout=False)
    preds_ext_u = predict_with_v3_2(bundle, [r["standardized_smiles"] for r in ext_union], use_mc_dropout=False)
    ext_by_smi = {r["standardized_smiles"]: pr for r, pr in zip(ext_union, preds_ext_u)}
    preds_ext1 = [ext_by_smi[r["standardized_smiles"]] for r in ext_test1]

    out: dict[str, Any] = {
        "variant": variant_name,
        "seed": seed,
        "aux_provenance": bundle.payload.get("aux_provenance", {}),
        "extra_hob_train_added": int(bundle.payload.get("extra_hob_count", 0)),
        "metrics": {},
        "external_unseen_hob": {},
        "ad_test_breakdown": {},
        "artifacts": {
            "pt_path": str(pt_path),
            "pt_mb": round(pt_path.stat().st_size / (1024**2), 2),
        },
    }
    thrs = bundle.decision_thresholds
    for ep_col, ep_key, pkey in (
        ("target_hia_binary", "hia_binary", "hia_prob"),
        ("target_hob_20", "hob_20", "hob_20_prob"),
        ("target_hob_50", "hob_50", "hob_50_prob"),
    ):
        va_idx = [i for i, r in enumerate(va_base) if r.get(ep_col) is not None]
        te_idx = [i for i, r in enumerate(te_base) if r.get(ep_col) is not None]
        y_va = np.array([int(va_base[i][ep_col]) for i in va_idx], dtype=int)
        y_te = np.array([int(te_base[i][ep_col]) for i in te_idx], dtype=int)
        p_va = np.array([preds_va[i]["outputs"][pkey] for i in va_idx], dtype=float)
        p_te = np.array([preds_te[i]["outputs"][pkey] for i in te_idx], dtype=float)
        thr = float(thrs.get(ep_key, {}).get("threshold", 0.5))
        ep_spec = bundle.heads["endpoints"].get(ep_key, {})
        out["metrics"][ep_key] = {
            "weights": ep_spec.get("weights", {}),
            "calibrator": ep_spec.get("ensemble_calibrator", {}),
            "decision_threshold": round(thr, 4),
            "test_at_0.5": evaluate_classification(y_te, p_te, threshold=0.5),
            "test_at_tuned": evaluate_classification(y_te, p_te, threshold=thr),
            "conformal": _conformal_stats(y_va, p_va, y_te, p_te),
        }
        buckets: dict[str, list[tuple[int, float]]] = {"in_domain": [], "warning_boundary": [], "out_of_domain": []}
        for i, yt, yp in zip(te_idx, y_te, p_te):
            buckets[preds_te[i]["applicability_domain"]["status"]].append((int(yt), float(yp)))
        ad_summary: dict[str, Any] = {}
        for status, items in buckets.items():
            if not items:
                ad_summary[status] = {"n": 0}
                continue
            ys = np.array([x[0] for x in items], dtype=int)
            ps = np.array([x[1] for x in items], dtype=float)
            entry: dict[str, Any] = {
                "n": len(items),
                "error_rate_at_tuned": round(float(np.mean((ps >= thr).astype(int) != ys)), 4),
                "brier": round(float(np.mean((ps - ys) ** 2)), 4),
            }
            if len(np.unique(ys)) > 1:
                entry["roc_auc"] = evaluate_classification(ys, ps, threshold=thr)["roc_auc"]
            ad_summary[status] = entry
        out["ad_test_breakdown"][ep_key] = ad_summary

        if ep_key in ("hob_20", "hob_50"):
            y_e1 = np.array([int(r[ep_col]) for r in ext_test1], dtype=int)
            p_e1 = np.array([pr["outputs"][pkey] for pr in preds_ext1], dtype=float)
            y_eu = np.array([int(r[ep_col]) for r in ext_union], dtype=int)
            p_eu = np.array([pr["outputs"][pkey] for pr in preds_ext_u], dtype=float)
            out["external_unseen_hob"][ep_key] = {
                "hobpre_test1_unseen": {
                    "at_0.5": evaluate_classification(y_e1, p_e1, threshold=0.5),
                    "at_tuned": evaluate_classification(y_e1, p_e1, threshold=thr),
                    "conformal": _conformal_stats(y_va, p_va, y_e1, p_e1),
                },
                "hobpre_union_unseen": {
                    "at_0.5": evaluate_classification(y_eu, p_eu, threshold=0.5),
                    "at_tuned": evaluate_classification(y_eu, p_eu, threshold=thr),
                    "conformal": _conformal_stats(y_va, p_va, y_eu, p_eu),
                },
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & validate BioFusion-MoE Hybrid v3.2 candidates.")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate already-saved v3.2 artifacts without retraining.")
    parser.add_argument("--feat-cache", type=str, default="", help="Optional path to save/reuse extracted frozen features.")
    args = parser.parse_args()
    t_start = time.perf_counter()
    proc = BACKEND_ROOT / "data/processed/tdc_adme_v3"
    datasets_dir = BACKEND_ROOT / "data/datasets"
    v3_dir = BACKEND_ROOT / "artifacts/models/tdc_hob_v3"
    v3_2_dir = BACKEND_ROOT / "artifacts/models/tdc_hob_v3_2"
    v3_2_tdc_dir = v3_2_dir / "tdc_only"
    v3_2_hob_dir = v3_2_dir / "hob_expanded"

    cleaned = {
        row["id"]: row
        for line in (proc / "cleaned_tdc_multitask.jsonl").read_text(encoding="utf-8").splitlines()
        for row in [json.loads(line)]
    }
    v3_all_iks = {r["inchikey"] for r in cleaned.values()}

    hob_sheets = parse_hobpre_xlsx(datasets_dir / "hobpre/hob_data_set.xlsx")
    tr_h = {r["inchikey"]: r for r in hob_sheets["Training set"]}
    t1_h = {r["inchikey"]: r for r in hob_sheets["Test set 1"]}
    t2_h = {r["inchikey"]: r for r in hob_sheets["Test set 2"]}

    ext_test1 = [v for ik, v in t1_h.items() if ik not in v3_all_iks and ik not in tr_h]
    ext_test2 = [v for ik, v in t2_h.items() if ik not in v3_all_iks and ik not in tr_h]
    ext_union_map = {r["inchikey"]: r for r in ext_test1 + ext_test2}
    ext_union = list(ext_union_map.values())
    extra_hob_train = [
        v for ik, v in tr_h.items() if ik not in v3_all_iks and ik not in t1_h and ik not in t2_h
    ]

    print(
        f"[v3.2 Setup] ext_test1={len(ext_test1)}, ext_test2={len(ext_test2)}, "
        f"ext_union={len(ext_union)}, hobpre_extra_train_pool={len(extra_hob_train)}"
    )

    clear_feature_cache()
    _inf_mod._FEATURE_CACHE._max_entries = 8192
    cache_path = Path(args.feat_cache) if args.feat_cache else None
    cached_bundle: dict[str, Any] = {}
    if cache_path is not None and cache_path.is_file():
        print(f"[v3.2] Loading cached frozen features from {cache_path}...", flush=True)
        cached_bundle = joblib.load(cache_path)

    if "v3_1_seed42" in cached_bundle and "v3_1_seed2025" in cached_bundle:
        v3_1_seed42 = cached_bundle["v3_1_seed42"]
        v3_1_seed2025 = cached_bundle["v3_1_seed2025"]
    else:
        print("[v3.2] Evaluating v3.1 baseline...", flush=True)
        v3_1_seed42 = eval_v3_1_baseline(
            seed=42,
            hyb_ckpt_path=v3_dir / "biofusion_hybrid_v3.pt",
            manifest_path=proc / "split_manifest_seed42.json",
            cleaned=cleaned,
            ext_test1=ext_test1,
            ext_union=ext_union,
        )
        v3_1_seed2025 = eval_v3_1_baseline(
            seed=2025,
            hyb_ckpt_path=v3_dir / "seed_2025/biofusion_hybrid_v3.pt",
            manifest_path=proc / "split_manifest_seed2025.json",
            cleaned=cleaned,
            ext_test1=ext_test1,
            ext_union=ext_union,
        )
    print(f"[v3.2] v3.1 baseline ready in {round(time.perf_counter()-t_start, 1)}s", flush=True)

    if args.eval_only:
        print("[v3.2] --eval-only: benchmarking saved v3.2-TDC & v3.2-HOB+ bundles...", flush=True)
        v3_2_tdc_42 = eval_saved_v3_2_checkpoint(
            "v3.2-TDC", 42, v3_2_tdc_dir / "biofusion_hybrid_v3_2.pt", proc / "split_manifest_seed42.json", cleaned, ext_test1, ext_union
        )
        v3_2_tdc_2025 = eval_saved_v3_2_checkpoint(
            "v3.2-TDC", 2025, v3_2_tdc_dir / "biofusion_hybrid_v3_2_seed2025.pt", proc / "split_manifest_seed2025.json", cleaned, ext_test1, ext_union
        )
        v3_2_hob_42 = eval_saved_v3_2_checkpoint(
            "v3.2-HOB+", 42, v3_2_hob_dir / "biofusion_hybrid_v3_2.pt", proc / "split_manifest_seed42.json", cleaned, ext_test1, ext_union
        )
        v3_2_hob_2025 = eval_saved_v3_2_checkpoint(
            "v3.2-HOB+", 2025, v3_2_hob_dir / "biofusion_hybrid_v3_2_seed2025.pt", proc / "split_manifest_seed2025.json", cleaned, ext_test1, ext_union
        )
    else:
        memo42: dict[str, dict[str, Any]] = cached_bundle.get("memo42", {})
        memo2025: dict[str, dict[str, Any]] = cached_bundle.get("memo2025", {})
        aux42: dict[str, Any] = cached_bundle.get("aux42", {})
        aux2025: dict[str, Any] = cached_bundle.get("aux2025", {})

        v3_2_tdc_42 = run_variant_for_seed(
            variant_name="v3.2-TDC",
            seed=42,
            base_ckpt_path=v3_dir / "biofusion_moe.pt",
            manifest_path=proc / "split_manifest_seed42.json",
            cleaned=cleaned,
            datasets_dir=datasets_dir,
            ext_test1=ext_test1,
            ext_test2=ext_test2,
            ext_union=ext_union,
            extra_hob_train=[],
            out_dir=v3_2_tdc_dir,
            save_artifacts=True,
            feat_memo=memo42,
            aux_cache=aux42,
        )
        print(f"[v3.2] v3.2-TDC seed42 finished ({v3_2_tdc_42['elapsed_sec']}s)", flush=True)
        v3_2_tdc_2025 = run_variant_for_seed(
            variant_name="v3.2-TDC",
            seed=2025,
            base_ckpt_path=v3_dir / "seed_2025/biofusion_moe.pt",
            manifest_path=proc / "split_manifest_seed2025.json",
            cleaned=cleaned,
            datasets_dir=datasets_dir,
            ext_test1=ext_test1,
            ext_test2=ext_test2,
            ext_union=ext_union,
            extra_hob_train=[],
            out_dir=v3_2_tdc_dir,
            save_artifacts=True,
            feat_memo=memo2025,
            aux_cache=aux2025,
        )
        print(f"[v3.2] v3.2-TDC seed2025 finished ({v3_2_tdc_2025['elapsed_sec']}s)", flush=True)

        v3_2_hob_42 = run_variant_for_seed(
            variant_name="v3.2-HOB+",
            seed=42,
            base_ckpt_path=v3_dir / "biofusion_moe.pt",
            manifest_path=proc / "split_manifest_seed42.json",
            cleaned=cleaned,
            datasets_dir=datasets_dir,
            ext_test1=ext_test1,
            ext_test2=ext_test2,
            ext_union=ext_union,
            extra_hob_train=extra_hob_train,
            out_dir=v3_2_hob_dir,
            save_artifacts=True,
            feat_memo=memo42,
            aux_cache=aux42,
        )
        print(f"[v3.2] v3.2-HOB+ seed42 finished ({v3_2_hob_42['elapsed_sec']}s)", flush=True)
        v3_2_hob_2025 = run_variant_for_seed(
            variant_name="v3.2-HOB+",
            seed=2025,
            base_ckpt_path=v3_dir / "seed_2025/biofusion_moe.pt",
            manifest_path=proc / "split_manifest_seed2025.json",
            cleaned=cleaned,
            datasets_dir=datasets_dir,
            ext_test1=ext_test1,
            ext_test2=ext_test2,
            ext_union=ext_union,
            extra_hob_train=extra_hob_train,
            out_dir=v3_2_hob_dir,
            save_artifacts=True,
            feat_memo=memo2025,
            aux_cache=aux2025,
        )
        print(f"[v3.2] v3.2-HOB+ seed2025 finished ({v3_2_hob_2025['elapsed_sec']}s)", flush=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(
                {
                    "v3_1_seed42": v3_1_seed42,
                    "v3_1_seed2025": v3_1_seed2025,
                    "memo42": memo42,
                    "memo2025": memo2025,
                    "aux42": aux42,
                    "aux2025": aux2025,
                },
                cache_path,
                compress=1,
            )
            print(f"[v3.2] Saved feature cache to {cache_path}", flush=True)

    # Sanity & round-trip inference check on saved v3.2 artifacts (seed42)
    sanity = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
        ("Mannitol", "OC[C@@H](O)[C@@H](O)[C@H](O)[C@H](O)CO"),
        ("Propranolol", "CC(C)NCC(O)COc1cccc2ccccc12"),
        ("Acyclovir", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1"),
        ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
        ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("Metformin_canonical", "CN(C)C(=N)NC(=N)N"),
        ("Metformin_tautomer", "CN(C)C(=N)N=C(N)N"),
        ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1"),
    ]

    bundle_tdc = load_v3_2_bundle(v3_2_tdc_dir / "biofusion_hybrid_v3_2.pt", device="cpu")
    preds_tdc = predict_with_v3_2(bundle_tdc, [s for _, s in sanity], use_mc_dropout=True, mc_samples=8)

    bundle_hob = load_v3_2_bundle(v3_2_hob_dir / "biofusion_hybrid_v3_2.pt", device="cpu")
    preds_hob = predict_with_v3_2(bundle_hob, [s for _, s in sanity], use_mc_dropout=True, mc_samples=8)

    ckpt_31 = load_checkpoint(v3_dir / "biofusion_hybrid_v3.pt", device="cpu")
    preds_31 = predict_with_biofusion(ckpt_31, [s for _, s in sanity], use_mc_dropout=True, mc_samples=8)

    sanity_comparison = []
    for (name, _), r31, rtdc, rhob in zip(sanity, preds_31, preds_tdc, preds_hob):
        ad_31 = assess_applicability_domain(
            r31["standardized_smiles"],
            ckpt_31.train_smiles,
            query_embedding=r31["embedding"],
            train_embeddings=ckpt_31.train_embeddings if len(ckpt_31.train_embeddings) > 0 else None,
        )
        sanity_comparison.append(
            {
                "name": name,
                "v3_1": {
                    "hia_prob": r31["outputs"]["hia_prob"],
                    "hob_20_prob": r31["outputs"]["hob_20_prob"],
                    "ad_status": ad_31["status"],
                    "max_tanimoto": ad_31["max_tanimoto"],
                },
                "v3_2_tdc": {
                    "hia_prob": rtdc["outputs"]["hia_prob"],
                    "hob_20_prob": rtdc["outputs"]["hob_20_prob"],
                    "ad_status": rtdc["applicability_domain"]["status"],
                    "max_tanimoto": rtdc["applicability_domain"]["max_tanimoto"],
                },
                "v3_2_hob": {
                    "hia_prob": rhob["outputs"]["hia_prob"],
                    "hob_20_prob": rhob["outputs"]["hob_20_prob"],
                    "ad_status": rhob["applicability_domain"]["status"],
                    "max_tanimoto": rhob["applicability_domain"]["max_tanimoto"],
                },
            }
        )

    report = {
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "process_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 1),
        "external_benchmark_counts": {
            "hobpre_test1_unseen": len(ext_test1),
            "hobpre_test2_unseen": len(ext_test2),
            "hobpre_union_unseen": len(ext_union),
        },
        "v3_1_baseline": {"seed42": v3_1_seed42, "seed2025": v3_1_seed2025},
        "v3_2_tdc": {"seed42": v3_2_tdc_42, "seed2025": v3_2_tdc_2025},
        "v3_2_hob_expanded": {"seed42": v3_2_hob_42, "seed2025": v3_2_hob_2025},
        "sanity_comparison": sanity_comparison,
    }
    v3_2_dir.mkdir(parents=True, exist_ok=True)
    report_path = v3_2_dir / "v3_2_validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SAVED REPORT: {report_path} in {report['total_elapsed_sec']}s")


if __name__ == "__main__":
    main()
