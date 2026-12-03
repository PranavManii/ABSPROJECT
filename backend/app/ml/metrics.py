"""Scientific validation metrics for classification, regression, calibration, and coverage."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def evaluate_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full suite of binary classification and calibration metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = (0, 0, 0, 0)
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    has_both_classes = len(np.unique(y_true_arr)) > 1

    return {
        "n_samples": int(len(y_true_arr)),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true_arr, y_pred)) if has_both_classes else 0.0, 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else 0.5, 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)) if has_both_classes else float(np.mean(y_true_arr)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "ece": round(compute_ece(y_true_arr, y_prob_arr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower_bound: np.ndarray | None = None,
    upper_bound: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R2, and optional prediction interval coverage."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    out: dict[str, Any] = {
        "n_samples": int(len(yt)),
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)) if len(yt) >= 2 and np.var(yt) > 1e-8 else 0.0, 4),
    }
    if lower_bound is not None and upper_bound is not None and len(yt) > 0:
        covered = (yt >= lower_bound) & (yt <= upper_bound)
        out["prediction_interval_coverage"] = round(float(np.mean(covered)), 4)
    return out
