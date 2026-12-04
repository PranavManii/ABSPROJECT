"""BioFusion-MoE: End-to-End Biologically Constrained Multimodal Molecular Mixture of Experts."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
from torch_geometric.data import Batch

from app.ml.models.biomoe import BioMoELayer
from app.ml.models.conformer_encoder import Conformer3DEncoder
from app.ml.models.fusion import AdaptiveCrossAttentionFusion
from app.ml.models.graph_encoder import GraphEncoder
from app.ml.models.multitask_heads import UnifiedMultiTaskHeads
from app.ml.models.pk_layer import MechanisticPKLayer
from app.ml.models.sequence_encoder import SequenceEncoder
from app.ml.models.tabular_encoder import TabularEncoder


class BioFusionMoE(nn.Module):
    """BioFusion-MoE architecture combining multimodal encoders, adaptive fusion, BioMoE, PK layer, and ordinal heads."""

    def __init__(
        self,
        tabular_dim: int,
        d_model: int = 128,
        fusion_mode: Literal["cross_attention", "weighted_avg", "concat"] = "cross_attention",
        graph_arch: str = "graph_transformer",
        use_pretrained_hf: bool = False,
        hf_model_name: str = "seyonec/ChemBERTa-zinc-base-v1",
        dropout: float = 0.1,
        expert_validation_status: dict[str, bool] | None = None,
        use_biomoe: bool = True,
        use_pk_layer: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.fusion_mode = fusion_mode
        self.use_biomoe = use_biomoe
        self.use_pk_layer = use_pk_layer

        self.sequence_encoder = SequenceEncoder(
            out_dim=d_model,
            hf_model_name=hf_model_name,
            use_pretrained_hf=use_pretrained_hf,
            dropout=dropout,
        )
        self.graph_encoder = GraphEncoder(
            out_dim=d_model,
            hidden_dim=d_model,
            arch=graph_arch,
            dropout=dropout,
        )
        self.conformer_encoder = Conformer3DEncoder(
            out_dim=d_model,
            dropout=dropout,
        )
        self.tabular_encoder = TabularEncoder(
            in_dim=tabular_dim,
            out_dim=d_model,
            dropout=dropout,
        )
        self.fusion = AdaptiveCrossAttentionFusion(
            d_model=d_model,
            dropout=dropout,
            fusion_mode=fusion_mode,
        )
        self.biomoe = BioMoELayer(
            d_model=d_model,
            dropout=dropout,
            expert_validation_status=expert_validation_status,
        )
        self.pk_layer = MechanisticPKLayer(d_model=d_model)
        self.heads = UnifiedMultiTaskHeads(d_model=d_model, dropout=dropout)

    def forward(
        self,
        smiles_list: list[str] | None = None,
        graph_batch: Batch | None = None,
        conformer_batches: list[list[tuple[torch.Tensor, torch.Tensor]]] | None = None,
        tabular_x: torch.Tensor | None = None,
        phys_params: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        # Determine device from model parameters
        device = next(self.parameters()).device

        seq_emb = (
            self.sequence_encoder.encode_smiles(smiles_list, device=device)
            if smiles_list is not None
            else None
        )

        if graph_batch is not None:
            gb = graph_batch.to(device)
            graph_emb = self.graph_encoder(gb.x, gb.edge_index, gb.edge_attr, gb.pe, gb.batch)
        else:
            graph_emb = None

        if conformer_batches is not None:
            conf_emb, conf_attn_weights = self.conformer_encoder(conformer_batches, device=device)
        else:
            conf_emb = None
            conf_attn_weights = []

        tab_emb = self.tabular_encoder(tabular_x.to(device)) if tabular_x is not None else None

        fused, modality_weights, modality_weights_per_sample = self.fusion(
            {
                "sequence": seq_emb,
                "graph": graph_emb,
                "conformer_3d": conf_emb,
                "tabular": tab_emb,
            },
            modality_mask=modality_mask.to(device) if modality_mask is not None else None,
            return_per_sample_weights=True,
        )

        if self.use_biomoe:
            biomoe_out = self.biomoe(fused)
        else:
            bsz = fused.size(0)
            zero_scalar = torch.tensor(0.0, device=device)
            neutral_probs = torch.full((bsz, len(self.biomoe.experts)), 1.0 / len(self.biomoe.experts), device=device)
            biomoe_out = {
                "representation": fused,
                "aux_outputs": {k: torch.zeros((bsz,), device=device) for k in self.biomoe.experts},
                "routing_probs": neutral_probs,
                "expert_utilization": {k: round(1.0 / len(self.biomoe.experts), 4) for k in self.biomoe.experts},
                "load_balance_loss": zero_scalar,
                "routing_entropy": zero_scalar,
                "expert_validation_status": {k: False for k in self.biomoe.experts},
            }

        if self.use_pk_layer:
            pk_out = self.pk_layer(
                biomoe_out["representation"],
                aux_outputs=biomoe_out["aux_outputs"],
                phys_params=phys_params.to(device) if phys_params is not None else None,
            )
        else:
            bsz = fused.size(0)
            neutral = torch.full((bsz,), 0.5, device=device)
            pk_out = {
                "fa": neutral,
                "fg": neutral,
                "fh": neutral,
                "f_total": neutral * neutral * neutral,
                "hob_mechanistic_pct": (neutral * neutral * neutral) * 100.0,
                "hia_mechanistic_pct": neutral * 100.0,
                "disclaimer": "Mechanistic PK layer bypassed (ablation mode).",
            }
        pred_out = self.heads(biomoe_out["representation"], pk_out)

        return {
            "predictions": pred_out,
            "pk_factors": pk_out,
            "biomoe": biomoe_out,
            "modality_weights": modality_weights,
            "modality_weights_per_sample": modality_weights_per_sample,
            "conformer_attention_weights": conf_attn_weights,
            "fused_embedding": fused,
        }
