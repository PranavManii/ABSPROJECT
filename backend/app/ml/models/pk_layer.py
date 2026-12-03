"""Differentiable Mechanistic Pharmacokinetic Layer enforcing F = Fa * Fg * Fh."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


PK_FACTOR_DISCLAIMER = (
    "Fa, Fg, and Fh are constrained mechanistic latent factors satisfying F = Fa * Fg * Fh. "
    "Unless directly supervised with compartment-level experimental assays, individual Fa/Fg/Fh "
    "decompositions are uncertain latent estimates regularized by physiological priors."
)


class MechanisticPKLayer(nn.Module):
    """Computes bounded physiological PK factors Fa, Fg, Fh in (0, 1) and F = Fa * Fg * Fh.

    Optionally conditions on physiological/formulation covariates:
    [dose_mg_norm, formulation_solubility_enhancer, gastric_ph_norm, transit_time_norm, hepatic_qh_norm]
    """

    def __init__(self, d_model: int = 128, phys_dim: int = 5) -> None:
        super().__init__()
        self.phys_dim = phys_dim
        self.phys_proj = nn.Sequential(
            nn.Linear(phys_dim, 32),
            nn.SiLU(),
        )
        in_dim = d_model + 32

        self.fa_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.fg_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.fh_head = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        biomoe_repr: torch.Tensor,
        aux_outputs: dict[str, torch.Tensor] | None = None,
        phys_params: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        bsz = biomoe_repr.size(0)
        device = biomoe_repr.device
        if phys_params is None:
            # Default standard fasted human physiological reference vector (normalized)
            phys_params = torch.zeros((bsz, self.phys_dim), device=device)
        phys_emb = self.phys_proj(phys_params)
        x = torch.cat([biomoe_repr, phys_emb], dim=-1)

        # Incorporate mechanistic coupling from auxiliary solubility/permeability/metabolism signals
        fa_logit = self.fa_head(x).squeeze(-1)
        fg_logit = self.fg_head(x).squeeze(-1)
        fh_logit = self.fh_head(x).squeeze(-1)

        if aux_outputs is not None:
            if "intestinal_absorption" in aux_outputs:
                fa_logit = fa_logit + 0.25 * aux_outputs["intestinal_absorption"]
            if "metabolism" in aux_outputs:
                # Higher metabolic clearance decreases fraction escaping metabolism
                fg_logit = fg_logit - 0.15 * torch.sigmoid(aux_outputs["metabolism"])
                fh_logit = fh_logit - 0.25 * torch.sigmoid(aux_outputs["metabolism"])

        # Constrain strictly to (0.005, 0.995) for numerical stability & physical validity
        fa = 0.005 + 0.99 * torch.sigmoid(fa_logit)
        fg = 0.005 + 0.99 * torch.sigmoid(fg_logit)
        fh = 0.005 + 0.99 * torch.sigmoid(fh_logit)
        f_total = (fa * fg * fh).clamp(0.0, 1.0)

        return {
            "fa": fa,
            "fg": fg,
            "fh": fh,
            "f_total": f_total,
            "hob_mechanistic_pct": f_total * 100.0,
            "hia_mechanistic_pct": fa * 100.0,
            "disclaimer": PK_FACTOR_DISCLAIMER,
        }
