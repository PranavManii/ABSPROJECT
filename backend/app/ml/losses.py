"""Mathematical loss functions: Focal, class-weighted BCE, Huber, PK consistency, ordinal, MoE, dynamic weighting."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Binary focal loss with optional positive class weighting."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, pos_weight: float | None = None) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        pw = torch.tensor(self.pos_weight, device=logits.device) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pw)
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * bce
        if mask is not None:
            loss = loss * mask.float()
            return loss.sum() / mask.float().sum().clamp(min=1.0)
        return loss.mean()


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: float | None = None,
) -> torch.Tensor:
    valid = mask.bool()
    if not bool(valid.any()):
        return torch.tensor(0.0, device=logits.device)
    pw = torch.tensor(pos_weight, device=logits.device) if pos_weight is not None else None
    return F.binary_cross_entropy_with_logits(logits[valid], targets[valid], pos_weight=pw)


def masked_huber_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    delta: float = 5.0,
) -> torch.Tensor:
    valid = mask.bool()
    if not bool(valid.any()):
        return torch.tensor(0.0, device=preds.device)
    return F.huber_loss(preds[valid], targets[valid], delta=delta)


def masked_heteroscedastic_loss(
    preds_scaled: torch.Tensor,
    log_var: torch.Tensor,
    targets_scaled: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Masked heteroscedastic Gaussian NLL: 0.5 * (exp(-s) * err^2 + s)."""
    valid = mask.bool()
    if not bool(valid.any()):
        return torch.tensor(0.0, device=preds_scaled.device)
    s = log_var[valid].clamp(-6.0, 4.0)
    err_sq = (preds_scaled[valid] - targets_scaled[valid]) ** 2
    return (0.5 * (torch.exp(-s) * err_sq + s)).mean()


def ordinal_consistency_loss(
    p_hob_20: torch.Tensor,
    p_hob_50: torch.Tensor,
    y_hob_20: torch.Tensor | None = None,
    y_hob_50: torch.Tensor | None = None,
    mask_20: torch.Tensor | None = None,
    mask_50: torch.Tensor | None = None,
    pos_weight_20: float | None = None,
    pos_weight_50: float | None = None,
) -> torch.Tensor:
    """Computes class-weighted ordinal BCE + explicit monotonicity hinge penalty max(0, P(>50%) - P(>20%))."""
    loss = F.relu(p_hob_50 - p_hob_20).mean() * 2.0
    eps = 1e-6
    if y_hob_20 is not None and mask_20 is not None and bool(mask_20.bool().any()):
        m = mask_20.bool()
        p20 = p_hob_20[m].clamp(eps, 1.0 - eps)
        y20 = y_hob_20[m]
        bce20 = F.binary_cross_entropy(p20, y20, reduction="none")
        if pos_weight_20 is not None:
            w = torch.where(y20 > 0.5, float(pos_weight_20), 1.0)
            bce20 = bce20 * w
        loss = loss + bce20.mean()
    if y_hob_50 is not None and mask_50 is not None and bool(mask_50.bool().any()):
        m = mask_50.bool()
        p50 = p_hob_50[m].clamp(eps, 1.0 - eps)
        y50 = y_hob_50[m]
        bce50 = F.binary_cross_entropy(p50, y50, reduction="none")
        if pos_weight_50 is not None:
            w50 = torch.where(y50 > 0.5, float(pos_weight_50), 1.0)
            bce50 = bce50 * w50
        loss = loss + bce50.mean()
    return loss


def pk_consistency_loss(
    pk_factors: dict[str, torch.Tensor],
    y_hob_cont: torch.Tensor | None = None,
    mask_hob: torch.Tensor | None = None,
    y_hia_bin: torch.Tensor | None = None,
    mask_hia: torch.Tensor | None = None,
) -> torch.Tensor:
    """Enforces mechanistic consistency between F = Fa * Fg * Fh and observed HIA/HOB."""
    device = pk_factors["f_total"].device
    loss = torch.tensor(0.0, device=device)

    # Structural identity F = Fa * Fg * Fh is exact in forward, check biological plausibility prior:
    # Weak physiological prior favoring moderate-to-high Fg when Fh is moderate (prevents degenerate zeroing)
    fa, fg, fh = pk_factors["fa"], pk_factors["fg"], pk_factors["fh"]
    f_reconstructed = fa * fg * fh
    loss = loss + F.mse_loss(pk_factors["f_total"], f_reconstructed)

    if y_hob_cont is not None and mask_hob is not None and bool(mask_hob.bool().any()):
        m = mask_hob.bool()
        loss = loss + F.huber_loss(pk_factors["hob_mechanistic_pct"][m], y_hob_cont[m], delta=10.0) / 100.0

    if y_hia_bin is not None and mask_hia is not None and bool(mask_hia.bool().any()):
        m = mask_hia.bool()
        # High HIA implies Fa should align with binary HIA label
        loss = loss + F.binary_cross_entropy(fa[m].clamp(1e-5, 1.0 - 1e-5), y_hia_bin[m])

    return loss


class DynamicTaskWeighting(nn.Module):
    """Homoscedastic task-uncertainty weighting (Kendall et al.) across multi-task losses."""

    def __init__(self, task_names: list[str]) -> None:
        super().__init__()
        self.log_vars = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(1)) for name in task_names}
        )

    def forward(self, losses: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        total = torch.tensor(0.0, device=next(self.parameters()).device)
        weights_out: dict[str, float] = {}
        for name, lval in losses.items():
            if name in self.log_vars:
                lv = self.log_vars[name].clamp(-4.0, 4.0)
                precision = torch.exp(-lv)
                total = total + 0.5 * precision * lval + 0.5 * lv
                weights_out[name] = round(float(precision.detach().cpu().item()), 4)
            else:
                total = total + lval
                weights_out[name] = 1.0
        return total, weights_out


class BioFusionMultiTaskLoss(nn.Module):
    """Combined masked multi-task, ordinal, PK-consistent, and BioMoE loss."""

    def __init__(
        self,
        use_focal: bool = False,
        use_dynamic_weighting: bool = True,
        pos_weights: dict[str, float] | None = None,
        task_weights: dict[str, float] | None = None,
        train_continuous_hia: bool = True,
        train_continuous_hob: bool = True,
    ) -> None:
        super().__init__()
        self.use_focal = use_focal
        self.use_dynamic_weighting = use_dynamic_weighting
        self.pos_weights = dict(pos_weights or {})
        self.task_weights = dict(task_weights or {})
        self.train_continuous_hia = train_continuous_hia
        self.train_continuous_hob = train_continuous_hob
        self.focal_hia = FocalLoss(pos_weight=self.pos_weights.get("hia_binary"))
        self.focal = self.focal_hia
        self.task_names = [
            "hia_binary",
            "hia_continuous",
            "hob_continuous",
            "hob_ordinal",
            "solubility",
            "permeability",
            "pgp",
            "metabolism",
            "pk_consistency",
        ]
        self.dynamic_weighter = DynamicTaskWeighting(self.task_names) if use_dynamic_weighting else None

    def forward(
        self,
        model_out: dict[str, Any],
        targets: dict[str, torch.Tensor],
        masks: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        preds = model_out["predictions"]
        pk_factors = model_out["pk_factors"]
        biomoe = model_out["biomoe"]
        device = preds["hia_logit"].device

        losses: dict[str, torch.Tensor] = {}

        if "hia_binary" in targets and bool(masks["hia_binary"].any()):
            if self.use_focal:
                losses["hia_binary"] = self.focal_hia(preds["hia_logit"], targets["hia_binary"], masks["hia_binary"])
            else:
                losses["hia_binary"] = masked_bce_loss(
                    preds["hia_logit"],
                    targets["hia_binary"],
                    masks["hia_binary"],
                    pos_weight=self.pos_weights.get("hia_binary"),
                )

        if self.train_continuous_hia and "hia_continuous" in targets and bool(masks["hia_continuous"].any()):
            huber = masked_huber_loss(
                preds["hia_continuous_pct"] / 100.0,
                targets["hia_continuous"] / 100.0,
                masks["hia_continuous"],
                delta=0.1,
            )
            if "hia_log_var" in preds:
                nll = masked_heteroscedastic_loss(
                    preds["hia_continuous_pct"] / 100.0,
                    preds["hia_log_var"],
                    targets["hia_continuous"] / 100.0,
                    masks["hia_continuous"],
                )
                losses["hia_continuous"] = huber + 0.1 * nll
            else:
                losses["hia_continuous"] = huber

        if self.train_continuous_hob and "hob_continuous" in targets and bool(masks["hob_continuous"].any()):
            huber = masked_huber_loss(
                preds["hob_continuous_pct"] / 100.0,
                targets["hob_continuous"] / 100.0,
                masks["hob_continuous"],
                delta=0.1,
            )
            if "hob_log_var" in preds:
                nll = masked_heteroscedastic_loss(
                    preds["hob_continuous_pct"] / 100.0,
                    preds["hob_log_var"],
                    targets["hob_continuous"] / 100.0,
                    masks["hob_continuous"],
                )
                losses["hob_continuous"] = huber + 0.1 * nll
            else:
                losses["hob_continuous"] = huber

        losses["hob_ordinal"] = ordinal_consistency_loss(
            preds["hob_20_prob"],
            preds["hob_50_prob"],
            targets.get("hob_20"),
            targets.get("hob_50"),
            masks.get("hob_20"),
            masks.get("hob_50"),
            pos_weight_20=self.pos_weights.get("hob_20"),
            pos_weight_50=self.pos_weights.get("hob_50"),
        )

        if "solubility" in targets and bool(masks["solubility"].any()):
            losses["solubility"] = masked_huber_loss(preds["solubility_logs"], targets["solubility"], masks["solubility"], delta=1.0)
            losses["solubility"] = losses["solubility"] + 0.3 * masked_huber_loss(
                biomoe["aux_outputs"]["solubility"], targets["solubility"], masks["solubility"], delta=1.0
            )

        if "permeability" in targets and bool(masks["permeability"].any()):
            losses["permeability"] = masked_huber_loss(preds["permeability_logpapp"], targets["permeability"], masks["permeability"], delta=0.5)
            losses["permeability"] = losses["permeability"] + 0.3 * masked_huber_loss(
                biomoe["aux_outputs"]["permeability"], targets["permeability"], masks["permeability"], delta=0.5
            )

        if "pgp" in targets and bool(masks["pgp"].any()):
            losses["pgp"] = masked_bce_loss(
                preds["pgp_logit"], targets["pgp"], masks["pgp"], pos_weight=self.pos_weights.get("pgp")
            )
            losses["pgp"] = losses["pgp"] + 0.3 * masked_bce_loss(
                biomoe["aux_outputs"]["transporter"], targets["pgp"], masks["pgp"], pos_weight=self.pos_weights.get("pgp")
            )

        if "metabolism" in targets and bool(masks["metabolism"].any()):
            losses["metabolism"] = masked_bce_loss(preds["metabolism_logit"], targets["metabolism"], masks["metabolism"])
            losses["metabolism"] = losses["metabolism"] + 0.3 * masked_bce_loss(
                biomoe["aux_outputs"]["metabolism"], targets["metabolism"], masks["metabolism"]
            )

        losses["pk_consistency"] = pk_consistency_loss(
            pk_factors,
            y_hob_cont=targets.get("hob_continuous") if self.train_continuous_hob else None,
            mask_hob=masks.get("hob_continuous") if self.train_continuous_hob else None,
            y_hia_bin=targets.get("hia_binary"),
            mask_hia=masks.get("hia_binary"),
        )

        if self.dynamic_weighter is not None:
            total, _ = self.dynamic_weighter(losses)
        else:
            weighted_terms = [
                float(self.task_weights.get(k, 1.0)) * v for k, v in losses.items()
            ]
            total = sum(weighted_terms, torch.tensor(0.0, device=device))

        total = total + 0.01 * biomoe["load_balance_loss"] - 0.005 * biomoe["routing_entropy"]

        breakdown = {k: round(float(v.detach().cpu().item()), 5) for k, v in losses.items()}
        breakdown["load_balance"] = round(float(biomoe["load_balance_loss"].detach().cpu().item()), 5)
        breakdown["total"] = round(float(total.detach().cpu().item()), 5)
        return total, breakdown
