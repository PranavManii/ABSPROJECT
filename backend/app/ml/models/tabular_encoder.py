"""Physicochemical Intelligence: Lightweight residual tabular encoder with training-only normalization."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn


class TabularPreprocessor:
    """Fits imputer, variance mask, and standard scaler strictly on training data to prevent leakage."""

    def __init__(self, variance_threshold: float = 1e-6) -> None:
        self.variance_threshold = variance_threshold
        self.medians_: np.ndarray | None = None
        self.keep_mask_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.fitted: bool = False

    def fit(self, X: np.ndarray) -> TabularPreprocessor:
        X_clean = np.where(np.isfinite(X), X, np.nan)
        self.medians_ = np.nanmedian(X_clean, axis=0)
        self.medians_ = np.where(np.isfinite(self.medians_), self.medians_, 0.0)

        X_imp = np.where(np.isnan(X_clean), self.medians_, X_clean)
        variances = np.var(X_imp, axis=0)
        self.keep_mask_ = variances > self.variance_threshold
        if not np.any(self.keep_mask_):
            self.keep_mask_ = np.ones(X.shape[1], dtype=bool)

        X_sel = X_imp[:, self.keep_mask_]
        self.mean_ = np.mean(X_sel, axis=0)
        self.std_ = np.std(X_sel, axis=0)
        self.std_ = np.where(self.std_ > 1e-6, self.std_, 1.0)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            # Identity safe transform if not yet fitted
            X_clean = np.where(np.isfinite(X), X, 0.0)
            return X_clean.astype(np.float32)

        assert self.medians_ is not None and self.keep_mask_ is not None
        assert self.mean_ is not None and self.std_ is not None
        X_clean = np.where(np.isfinite(X), X, np.nan)
        X_imp = np.where(np.isnan(X_clean), self.medians_, X_clean)
        X_sel = X_imp[:, self.keep_mask_]
        X_norm = (X_sel - self.mean_) / self.std_
        return np.clip(X_norm, -10.0, 10.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            return {"fitted": False}
        return {
            "fitted": True,
            "variance_threshold": self.variance_threshold,
            "medians": self.medians_.tolist() if self.medians_ is not None else [],
            "keep_mask": self.keep_mask_.tolist() if self.keep_mask_ is not None else [],
            "mean": self.mean_.tolist() if self.mean_ is not None else [],
            "std": self.std_.tolist() if self.std_ is not None else [],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TabularPreprocessor:
        inst = cls(variance_threshold=float(payload.get("variance_threshold", 1e-6)))
        if payload.get("fitted"):
            inst.medians_ = np.asarray(payload["medians"], dtype=np.float32)
            inst.keep_mask_ = np.asarray(payload["keep_mask"], dtype=bool)
            inst.mean_ = np.asarray(payload["mean"], dtype=np.float32)
            inst.std_ = np.asarray(payload["std"], dtype=np.float32)
            inst.fitted = True
        return inst


class TabularEncoder(nn.Module):
    """Residual MLP encoder for physicochemical descriptors and molecular fingerprints."""

    def __init__(self, in_dim: int, out_dim: int = 128, hidden_dim: int = 192, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.res_norm(h + self.res_block(h))
        return self.out_proj(h)
