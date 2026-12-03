"""BioMoE: Biologically Specialized Mixture of Experts with adaptive routing and validation tracking."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

BIOLOGICAL_EXPERTS = (
    "solubility",
    "permeability",
    "transporter",
    "metabolism",
    "intestinal_absorption",
    "bioavailability",
)


class BiologicalExpert(nn.Module):
    """Single biological expert producing a specialized latent representation and auxiliary endpoint."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.aux_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.net(x)
        aux_pred = self.aux_head(latent).squeeze(-1)
        return latent, aux_pred


class BioMoELayer(nn.Module):
    """Biologically specialized Mixture-of-Experts layer.

    Explicitly tracks which experts have received experimental auxiliary supervision
    (`expert_validation_status`) so unvalidated latent experts are never misrepresented
    as experimentally established mechanisms.
    """

    def __init__(
        self,
        d_model: int = 128,
        dropout: float = 0.1,
        expert_validation_status: dict[str, bool] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.shared_trunk = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.router = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, len(BIOLOGICAL_EXPERTS)),
        )
        self.experts = nn.ModuleDict(
            {name: BiologicalExpert(d_model, dropout=dropout) for name in BIOLOGICAL_EXPERTS}
        )
        self.out_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.expert_validation_status: dict[str, bool] = expert_validation_status or {
            name: False for name in BIOLOGICAL_EXPERTS
        }

    def forward(self, fused_repr: torch.Tensor) -> dict[str, Any]:
        shared = self.shared_trunk(fused_repr)
        router_logits = self.router(fused_repr)
        routing_probs = torch.softmax(router_logits, dim=-1)  # (B, 6)

        expert_latents: list[torch.Tensor] = []
        aux_outputs: dict[str, torch.Tensor] = {}

        for name in BIOLOGICAL_EXPERTS:
            lat, aux = self.experts[name](fused_repr)
            expert_latents.append(lat)
            aux_outputs[name] = aux

        stacked_latents = torch.stack(expert_latents, dim=1)  # (B, 6, d_model)
        routed = (stacked_latents * routing_probs.unsqueeze(-1)).sum(dim=1)
        combined = self.out_proj(torch.cat([shared, routed], dim=-1))

        # Load-balancing loss (Switch Transformer / GShard style)
        num_experts = float(len(BIOLOGICAL_EXPERTS))
        mean_probs = routing_probs.mean(dim=0)  # (6,)
        top_expert = torch.argmax(routing_probs, dim=-1)
        fraction_routed = torch.stack(
            [(top_expert == i).float().mean() for i in range(len(BIOLOGICAL_EXPERTS))]
        )
        load_balance_loss = num_experts * torch.sum(mean_probs * fraction_routed)

        # Entropy regularization (prevents collapse while keeping specialization)
        entropy = -(routing_probs * torch.log(routing_probs.clamp(min=1e-8))).sum(dim=-1).mean()

        return {
            "representation": combined,
            "routing_probs": routing_probs,
            "aux_outputs": aux_outputs,
            "load_balance_loss": load_balance_loss,
            "routing_entropy": entropy,
            "expert_utilization": {
                name: round(float(mean_probs[idx].detach().cpu()), 4)
                for idx, name in enumerate(BIOLOGICAL_EXPERTS)
            },
            "expert_validation_status": dict(self.expert_validation_status),
        }
