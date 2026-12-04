"""Adaptive Cross-Attention Multimodal Fusion Engine with missing-modality masking & ablations."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

MODALITY_ORDER = ("sequence", "graph", "conformer_3d", "tabular")


class AdaptiveCrossAttentionFusion(nn.Module):
    """Fuses heterogeneous molecular modalities dynamically, tolerating missing modalities.

    Supports three fusion strategies for scientific ablation experiments:
    - `cross_attention`: Modality projections + Multi-head Cross-Attention + Gated Residual Fusion + Adaptive Weighting
    - `weighted_avg`: Learned masked softmax weights over projected modalities
    - `concat`: Masked concatenation + linear projection
    """

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        modality_dropout_prob: float = 0.1,
        fusion_mode: Literal["cross_attention", "weighted_avg", "concat"] = "cross_attention",
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.fusion_mode = fusion_mode
        self.modality_dropout_prob = modality_dropout_prob

        self.modality_norms = nn.ModuleDict({m: nn.LayerNorm(d_model) for m in MODALITY_ORDER})
        self.modality_projs = nn.ModuleDict({m: nn.Linear(d_model, d_model) for m in MODALITY_ORDER})
        self.modality_tokens = nn.ParameterDict(
            {m: nn.Parameter(torch.randn(1, 1, d_model) * 0.02) for m in MODALITY_ORDER}
        )

        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.attn_norm = nn.LayerNorm(d_model)

        # Gated residual fusion (GLU-style)
        self.gate_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Adaptive modality importance scorer
        self.weight_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1),
        )
        self.concat_proj = nn.Sequential(
            nn.Linear(d_model * len(MODALITY_ORDER), d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(
        self,
        modality_embeddings: dict[str, torch.Tensor | None],
        modality_mask: torch.Tensor | None = None,
        return_per_sample_weights: bool = False,
    ) -> tuple[torch.Tensor, dict[str, float]] | tuple[torch.Tensor, dict[str, float], list[dict[str, float]]]:
        """Fuse available modalities.

        Args:
            modality_embeddings: Mapping from modality name to (B, d_model) tensor or None.
            modality_mask: Optional bool tensor (B, 4) where True indicates modality is present.
        Returns:
            fused: (B, d_model)
            modality_weights_mean: dict mapping each modality name to mean batch attention weight.
        """
        first_tensor = next(t for t in modality_embeddings.values() if t is not None)
        bsz = first_tensor.size(0)
        device = first_tensor.device

        projected: list[torch.Tensor] = []
        present_flags: list[torch.Tensor] = []

        for idx, mod_name in enumerate(MODALITY_ORDER):
            emb = modality_embeddings.get(mod_name)
            if emb is None:
                projected.append(torch.zeros((bsz, self.d_model), device=device))
                present_flags.append(torch.zeros((bsz,), dtype=torch.bool, device=device))
            else:
                z = self.modality_projs[mod_name](self.modality_norms[mod_name](emb))
                z = z + self.modality_tokens[mod_name].squeeze(1)
                projected.append(z)
                if modality_mask is not None:
                    present_flags.append(modality_mask[:, idx].bool())
                else:
                    present_flags.append(torch.ones((bsz,), dtype=torch.bool, device=device))

        present_matrix = torch.stack(present_flags, dim=1)  # (B, 4)

        # Training-time modality dropout (ensuring at least 1 modality stays active per sample)
        if self.training and self.modality_dropout_prob > 0.0:
            drop_draw = torch.rand_like(present_matrix.float()) < self.modality_dropout_prob
            candidate_mask = present_matrix & (~drop_draw)
            # Keep original mask where all modalities would be dropped
            all_dropped = candidate_mask.sum(dim=1, keepdim=True) == 0
            present_matrix = torch.where(all_dropped, present_matrix, candidate_mask)

        # Guarantee at least one True if caller passed all False
        if not bool(present_matrix.any()):
            present_matrix[:, 0] = True

        tokens = torch.stack(projected, dim=1)  # (B, 4, d_model)
        tokens = tokens * present_matrix.unsqueeze(-1).float()

        # Adaptive modality weights (masked softmax)
        raw_scores = self.weight_scorer(tokens).squeeze(-1)  # (B, 4)
        raw_scores = raw_scores.masked_fill(~present_matrix, -1e9)
        adaptive_weights = torch.softmax(raw_scores, dim=-1)  # (B, 4)

        if self.fusion_mode == "concat":
            fused = self.concat_proj(tokens.reshape(bsz, -1))
        elif self.fusion_mode == "weighted_avg":
            fused = (tokens * adaptive_weights.unsqueeze(-1)).sum(dim=1)
            fused = self.out_norm(fused + self.ffn(fused))
        else:
            # Cross-attention fusion:
            # 1) Self-attention among available modality tokens
            key_padding_mask = ~present_matrix  # True = ignored by PyTorch MHA
            sa_out, _ = self.self_attn(
                tokens, tokens, tokens, key_padding_mask=key_padding_mask
            )
            tokens_ctx = self.attn_norm(tokens + sa_out)

            # 2) Global query cross-attending over contextualized modalities
            q = self.query_token.expand(bsz, -1, -1)
            ca_out, attn_probs = self.cross_attn(
                q, tokens_ctx, tokens_ctx, key_padding_mask=key_padding_mask
            )
            ca_vec = ca_out.squeeze(1)

            # Combine cross-attention weights with adaptive scorer
            ca_w = attn_probs.squeeze(1)  # (B, 4)
            adaptive_weights = 0.5 * adaptive_weights + 0.5 * ca_w

            weighted_sum = (tokens_ctx * adaptive_weights.unsqueeze(-1)).sum(dim=1)
            gate = self.gate_net(torch.cat([ca_vec, weighted_sum], dim=-1))
            gated = gate * ca_vec + (1.0 - gate) * weighted_sum
            fused = self.out_norm(gated + self.ffn(gated))

        weights_cpu = adaptive_weights.detach().cpu().tolist()
        mean_w = adaptive_weights.mean(dim=0).detach().cpu().tolist()
        weight_dict = {
            mod_name: round(float(mean_w[idx]), 4)
            for idx, mod_name in enumerate(MODALITY_ORDER)
        }
        if return_per_sample_weights:
            per_sample = [
                {mod_name: round(float(row[idx]), 4) for idx, mod_name in enumerate(MODALITY_ORDER)}
                for row in weights_cpu
            ]
            return fused, weight_dict, per_sample
        return fused, weight_dict
