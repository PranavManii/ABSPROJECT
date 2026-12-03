"""Probability calibration via temperature scaling, Platt scaling, and isotonic regression."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from app.ml.metrics import compute_ece


def fit_temperature_scaling(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T > 0 minimizing NLL on validation probabilities."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=float)
    z = logit(p)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        scaled = expit(z / t)
        scaled = np.clip(scaled, 1e-7, 1.0 - 1e-7)
        ce = float(-np.mean(y * np.log(scaled) + (1.0 - y) * np.log(1.0 - scaled)))
        return ce + 1e-2 * float(log_t[0] ** 2)

    res = minimize(nll, x0=np.array([0.0]), bounds=[(-0.7, 2.5)])
    return round(float(np.exp(res.x[0])), 4)


def apply_temperature_scaling(prob: float, temperature: float = 1.0) -> float:
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    t = max(float(temperature), 0.1)
    return round(float(expit(logit(p) / t)), 6)


def apply_temperature_scaling_array(probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    t = max(float(temperature), 0.1)
    return np.asarray(expit(logit(p) / t), dtype=float)


def fit_platt_scaling(probs: np.ndarray, y_true: np.ndarray) -> tuple[float, float]:
    """Fit regularized 2-parameter Platt scaling expit(a * logit(p) + b)."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=float)
    z = logit(p)

    def obj(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        scaled = np.clip(expit(a * z + b), 1e-7, 1.0 - 1e-7)
        ce = float(-np.mean(y * np.log(scaled) + (1.0 - y) * np.log(1.0 - scaled)))
        return ce + 1e-2 * ((a - 1.0) ** 2 + b**2)

    res = minimize(obj, x0=np.array([1.0, 0.0]), bounds=[(0.1, 5.0), (-3.0, 3.0)])
    return round(float(res.x[0]), 4), round(float(res.x[1]), 4)


def apply_platt_scaling_array(probs: np.ndarray, a: float = 1.0, b: float = 0.0) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.asarray(expit(float(a) * logit(p) + float(b)), dtype=float)


def fit_isotonic_calibrator(probs: np.ndarray, y_true: np.ndarray) -> dict[str, list[float]]:
    """Fit monotonic IsotonicRegression and serialize breakpoints cleanly."""
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(y_true, dtype=float)
    iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    iso.fit(p, y)
    return {
        "x_thresholds": [round(float(x), 6) for x in iso.X_thresholds_],
        "y_thresholds": [round(float(v), 6) for v in iso.y_thresholds_],
    }


def apply_isotonic_array(probs: np.ndarray, calibrator: dict[str, list[float]]) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    xs = np.asarray(calibrator.get("x_thresholds", [0.0, 1.0]), dtype=float)
    ys = np.asarray(calibrator.get("y_thresholds", [0.0, 1.0]), dtype=float)
    if len(xs) < 2 or len(xs) != len(ys):
        return p
    return np.asarray(np.interp(p, xs, ys), dtype=float)


def apply_calibrator_spec(probs: np.ndarray, spec: dict[str, Any] | None) -> np.ndarray:
    if not spec or spec.get("method") in (None, "none"):
        return np.asarray(probs, dtype=float)
    method = spec["method"]
    if method == "temperature":
        return apply_temperature_scaling_array(probs, float(spec.get("temperature", 1.0)))
    if method == "platt":
        return apply_platt_scaling_array(probs, float(spec.get("a", 1.0)), float(spec.get("b", 0.0)))
    if method == "isotonic":
        return apply_isotonic_array(probs, spec)
    return np.asarray(probs, dtype=float)


def calibration_curve_bins(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 8) -> list[dict[str, float | int]]:
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(y_true, dtype=int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if not np.any(mask):
            continue
        bins.append(
            {
                "bin_low": round(lo, 3),
                "bin_high": round(hi, 3),
                "count": int(np.sum(mask)),
                "mean_prob": round(float(np.mean(p[mask])), 4),
                "empirical_pos_rate": round(float(np.mean(y[mask])), 4),
            }
        )
    return bins


def select_best_calibrator(probs: np.ndarray, y_true: np.ndarray, seed: int = 42) -> dict[str, Any]:
    """Compare none vs temperature vs Platt vs CV-checked isotonic; skip if none improves reliability."""
    p_raw = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y_true, dtype=int)
    base_ece = compute_ece(y, p_raw)
    base_brier = float(brier_score_loss(y, p_raw))
    base_nll = float(log_loss(y, p_raw, labels=[0, 1]))

    candidates: list[tuple[str, dict[str, Any], float, float, float]] = [
        ("none", {"method": "none"}, base_ece, base_brier, base_nll)
    ]

    min_class = min(int(np.sum(y == 0)), int(np.sum(y == 1)))
    if len(y) >= 20 and min_class >= 4:
        # Evaluate temperature and Platt via 3-fold stratified out-of-fold CV on calibration/val set
        n_splits = min(3, min_class)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        oof_temp = np.zeros_like(p_raw)
        oof_platt = np.zeros_like(p_raw)
        oof_iso = np.zeros_like(p_raw)
        for tr_idx, va_idx in skf.split(p_raw, y):
            t_fold = fit_temperature_scaling(p_raw[tr_idx], y[tr_idx])
            oof_temp[va_idx] = apply_temperature_scaling_array(p_raw[va_idx], t_fold)
            a_f, b_f = fit_platt_scaling(p_raw[tr_idx], y[tr_idx])
            oof_platt[va_idx] = apply_platt_scaling_array(p_raw[va_idx], a_f, b_f)
            if len(y) >= 50:
                iso_f = fit_isotonic_calibrator(p_raw[tr_idx], y[tr_idx])
                oof_iso[va_idx] = apply_isotonic_array(p_raw[va_idx], iso_f)

        t_full = fit_temperature_scaling(p_raw, y)
        candidates.append(
            (
                "temperature",
                {"method": "temperature", "temperature": t_full},
                compute_ece(y, oof_temp),
                float(brier_score_loss(y, oof_temp)),
                float(log_loss(y, oof_temp, labels=[0, 1])),
            )
        )
        a_full, b_full = fit_platt_scaling(p_raw, y)
        candidates.append(
            (
                "platt",
                {"method": "platt", "a": a_full, "b": b_full},
                compute_ece(y, oof_platt),
                float(brier_score_loss(y, oof_platt)),
                float(log_loss(y, oof_platt, labels=[0, 1])),
            )
        )
        if len(y) >= 50:
            iso_full = fit_isotonic_calibrator(p_raw, y)
            candidates.append(
                (
                    "isotonic",
                    {"method": "isotonic", **iso_full},
                    compute_ece(y, oof_iso),
                    float(brier_score_loss(y, oof_iso)),
                    float(log_loss(y, oof_iso, labels=[0, 1])),
                )
            )

    # Pick method minimizing OOF Brier + 0.5 * OOF ECE; require actual improvement over uncalibrated
    best = min(candidates, key=lambda c: c[3] + 0.5 * c[2])
    if best[0] != "none" and (best[3] > base_brier + 1e-4 or best[2] > base_ece + 0.01):
        best = candidates[0]

    p_best = apply_calibrator_spec(p_raw, best[1])
    return {
        "selected": best[1],
        "comparison": {
            name: {
                "oof_ece": round(ece, 4),
                "oof_brier": round(brier, 4),
                "oof_nll": round(nll, 4),
            }
            for name, _, ece, brier, nll in candidates
        },
        "uncalibrated_ece": round(base_ece, 4),
        "calibrated_ece": round(compute_ece(y, p_best), 4),
        "uncalibrated_brier": round(base_brier, 4),
        "calibrated_brier": round(float(brier_score_loss(y, p_best)), 4),
        "curve_uncalibrated": calibration_curve_bins(p_raw, y),
        "curve_calibrated": calibration_curve_bins(p_best, y),
    }


def evaluate_temperature_calibration(
    probs: np.ndarray,
    y_true: np.ndarray,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Compare uncalibrated vs temperature-scaled ECE and Brier score."""
    p_raw = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    y = np.asarray(y_true, dtype=int)
    if len(y) == 0:
        return {"n_samples": 0, "temperature": 1.0}
    temp = float(temperature) if temperature is not None else fit_temperature_scaling(p_raw, y)
    p_cal = apply_temperature_scaling_array(p_raw, temp)
    return {
        "n_samples": int(len(y)),
        "temperature": round(temp, 4),
        "uncalibrated_ece": round(compute_ece(y, p_raw), 4),
        "calibrated_ece": round(compute_ece(y, p_cal), 4),
        "uncalibrated_brier": round(float(brier_score_loss(y, p_raw)), 4),
        "calibrated_brier": round(float(brier_score_loss(y, p_cal)), 4),
    }
