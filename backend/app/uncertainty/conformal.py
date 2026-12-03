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
    fallback_std: float = 12.0,
) -> dict[str, Any]:
    """Compute distribution-free split conformal prediction interval at coverage 1 - alpha."""
    if calibration_residuals is not None and len(calibration_residuals) >= 5:
        res_arr = np.sort(np.abs(np.asarray(calibration_residuals, dtype=float)))
        n = len(res_arr)
        q_idx = min(int(np.ceil((n + 1) * (1.0 - alpha))) - 1, n - 1)
        q_idx = max(q_idx, 0)
        q_val = float(res_arr[q_idx])
        method = "split_conformal"
    else:
        # Normal approximation fallback when calibration residuals are unavailable
        q_val = 1.645 * float(fallback_std)
        method = "gaussian_fallback"

    lower = max(clip_min, y_pred - q_val)
    upper = min(clip_max, y_pred + q_val)
    return {
        "lower": round(float(lower), 2),
        "upper": round(float(upper), 2),
        "half_width": round(float(q_val), 2),
        "target_coverage": round(1.0 - alpha, 2),
        "method": method,
    }


def conformal_classification_set(
    prob_pos: float,
    alpha: float = 0.1,
    cal_scores: list[float] | None = None,
) -> dict[str, Any]:
    """Return conformal prediction set ({0}, {1}, or {0, 1}) and abstention flag."""
    if cal_scores and len(cal_scores) >= 5:
        arr = np.sort(np.asarray(cal_scores, dtype=float))
        n = len(arr)
        q_idx = min(max(int(np.ceil((n + 1) * (1.0 - alpha))) - 1, 0), n - 1)
        threshold = float(arr[q_idx])
    else:
        threshold = 1.0 - alpha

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
    }
