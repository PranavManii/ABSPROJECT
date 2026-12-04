"""Split conformal prediction intervals for regression and prediction sets for classification."""

from __future__ import annotations

from typing import Any

import numpy as np


def conformal_regression_interval(
    y_pred: float,
    calibration_residuals: list[float] | np.ndarray | None,
    alpha: float = 0.1,
    clip_min: float = 0.0,
    clip_max: float = 100.0,
    fallback_std: float | None = None,
) -> dict[str, Any]:
    """Compute distribution-free split conformal prediction interval at coverage 1 - alpha.

    When fewer than 5 finite masked calibration residuals are available, no interval
    is fabricated from untrained aleatoric heads; instead `available=False` is reported.
    """
    del fallback_std  # Untrained or uncalibrated std must not synthesize conformal intervals.
    valid_res: np.ndarray | None = None
    if calibration_residuals is not None:
        arr = np.asarray(calibration_residuals, dtype=float)
        arr = np.abs(arr[np.isfinite(arr)])
        if len(arr) >= 5:
            valid_res = np.sort(arr)

    if valid_res is not None:
        n = len(valid_res)
        q_idx = min(int(np.ceil((n + 1) * (1.0 - alpha))) - 1, n - 1)
        q_idx = max(q_idx, 0)
        q_val = float(valid_res[q_idx])
        lower = max(clip_min, y_pred - q_val)
        upper = min(clip_max, y_pred + q_val)
        return {
            "lower": round(float(lower), 2),
            "upper": round(float(upper), 2),
            "half_width": round(float(q_val), 2),
            "target_coverage": round(1.0 - alpha, 2),
            "n_calibration": int(n),
            "method": "split_conformal",
            "available": True,
            "reason": None,
        }

    return {
        "lower": None,
        "upper": None,
        "half_width": None,
        "target_coverage": round(1.0 - alpha, 2),
        "n_calibration": int(len(calibration_residuals) if calibration_residuals is not None else 0),
        "method": "unavailable",
        "available": False,
        "reason": "Insufficient valid masked validation residuals (< 5) for split conformal calibration.",
    }


def conformal_classification_set(
    prob_pos: float,
    alpha: float = 0.1,
    cal_scores: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Return conformal prediction set ({0}, {1}, or {0, 1}) and calibration status."""
    valid_scores: np.ndarray | None = None
    if cal_scores is not None:
        arr = np.asarray(cal_scores, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) >= 5:
            valid_scores = np.sort(arr)

    if valid_scores is not None:
        n = len(valid_scores)
        q_idx = min(max(int(np.ceil((n + 1) * (1.0 - alpha))) - 1, 0), n - 1)
        threshold = float(valid_scores[q_idx])
        method = "split_conformal"
        calibrated = True
        n_cal = int(n)
    else:
        threshold = 1.0 - alpha
        method = "uncalibrated_threshold"
        calibrated = False
        n_cal = 0

    score_1 = 1.0 - prob_pos
    score_0 = prob_pos
    pred_set: list[int] = []
    if score_0 <= threshold:
        pred_set.append(0)
    if score_1 <= threshold:
        pred_set.append(1)
    if not pred_set:
        pred_set = [1 if prob_pos >= 0.5 else 0]

    return {
        "prediction_set": pred_set,
        "is_ambiguous": len(pred_set) > 1,
        "confidence_level": round(1.0 - alpha, 2),
        "threshold": round(float(threshold), 4),
        "n_calibration": n_cal,
        "method": method,
        "calibrated": calibrated,
    }
