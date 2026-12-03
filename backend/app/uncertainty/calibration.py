"""Probability calibration via temperature scaling."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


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
        # Mild shrinkage toward T=1 prevents collapse on small/separable calibration sets
        return ce + 1e-2 * float(log_t[0] ** 2)

    res = minimize(nll, x0=np.array([0.0]), bounds=[(-0.7, 2.5)])
    return round(float(np.exp(res.x[0])), 4)


def apply_temperature_scaling(prob: float, temperature: float = 1.0) -> float:
    p = float(np.clip(prob, 1e-6, 1.0 - 1e-6))
    t = max(float(temperature), 0.1)
    return round(float(expit(logit(p) / t)), 6)
