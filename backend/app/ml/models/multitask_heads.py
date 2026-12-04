"""Unified Multi-Task Prediction Network with mathematically guaranteed ordinal HOB consistency."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class UnifiedMultiTaskHeads(nn.Module):
    """Multi-task prediction heads with ordinal HOB guarantee: P(HOB > 50%) <= P(HOB > 20%)."""

    def __init__(self, d_model: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.shared_head = nn.Sequential(
            nn.Linear(d_model + 4, d_model),  # +4 for [Fa, Fg, Fh, F]
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # HIA heads
        self.hia_binary_logit = nn.Linear(d_model, 1)
        self.hia_continuous_raw = nn.Linear(d_model, 1)

        # HOB ordinal factorization:
        # P(HOB > 20%) = sigmoid(z_20)
        # P(HOB > 50%) = P(HOB > 20%) * sigmoid(z_50_given_20)  --> strictly <= P(HOB > 20%)
        self.hob_20_logit = nn.Linear(d_model, 1)
        self.hob_50_given_20_logit = nn.Linear(d_model, 1)
        self.hob_residual_pct = nn.Linear(d_model, 1)

        # Auxiliary ADME heads
        self.solubility_head = nn.Linear(d_model, 1)       # logS
        self.permeability_head = nn.Linear(d_model, 1)     # logPapp
        self.pgp_logit_head = nn.Linear(d_model, 1)        # P-gp inhibition
        self.metabolism_logit_head = nn.Linear(d_model, 1) # CYP metabolism

        # Heteroscedastic aleatoric log-variance for continuous HIA and HOB
        self.hia_log_var = nn.Linear(d_model, 1)
        self.hob_log_var = nn.Linear(d_model, 1)

    def forward(
        self,
        biomoe_repr: torch.Tensor,
        pk_outputs: dict[str, Any],
    ) -> dict[str, torch.Tensor]:
        pk_vec = torch.stack(
            [pk_outputs["fa"], pk_outputs["fg"], pk_outputs["fh"], pk_outputs["f_total"]],
            dim=-1,
        )
        h = self.shared_head(torch.cat([biomoe_repr, pk_vec], dim=-1))

        hia_logit = self.hia_binary_logit(h).squeeze(-1)
        hia_prob = torch.sigmoid(hia_logit)
        # Blend mechanistic Fa with learned HIA continuous refinement
        hia_cont_pct = (
            0.5 * (torch.sigmoid(self.hia_continuous_raw(h).squeeze(-1)) * 100.0)
            + 0.5 * pk_outputs["hia_mechanistic_pct"]
        ).clamp(0.0, 100.0)

        # Ordinal-consistent HOB probabilities
        p_hob_20 = torch.sigmoid(self.hob_20_logit(h).squeeze(-1))
        p_hob_50_cond = torch.sigmoid(self.hob_50_given_20_logit(h).squeeze(-1))
        p_hob_50 = (p_hob_20 * p_hob_50_cond).clamp(0.0, 1.0)

        # Mechanistically constrained HOB continuous %
        hob_refine = torch.sigmoid(self.hob_residual_pct(h).squeeze(-1)) * 100.0
        hob_cont_pct = (0.65 * pk_outputs["hob_mechanistic_pct"] + 0.35 * hob_refine).clamp(
            0.0, 100.0
        )

        hia_log_var = self.hia_log_var(h).squeeze(-1).clamp(-6.0, 4.0)
        hob_log_var = self.hob_log_var(h).squeeze(-1).clamp(-6.0, 4.0)
        return {
            "hia_logit": hia_logit,
            "hia_prob": hia_prob,
            "hia_continuous_pct": hia_cont_pct,
            "hob_20_prob": p_hob_20,
            "hob_50_prob": p_hob_50,
            "hob_continuous_pct": hob_cont_pct,
            "solubility_logs": self.solubility_head(h).squeeze(-1),
            "permeability_logpapp": self.permeability_head(h).squeeze(-1),
            "pgp_logit": self.pgp_logit_head(h).squeeze(-1),
            "pgp_prob": torch.sigmoid(self.pgp_logit_head(h).squeeze(-1)),
            "metabolism_logit": self.metabolism_logit_head(h).squeeze(-1),
            "metabolism_prob": torch.sigmoid(self.metabolism_logit_head(h).squeeze(-1)),
            "hia_log_var": hia_log_var,
            "hob_log_var": hob_log_var,
            "hia_aleatoric_std": torch.exp(0.5 * hia_log_var),
            "hob_aleatoric_std": torch.exp(0.5 * hob_log_var),
        }
