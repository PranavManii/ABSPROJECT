"""Molecular Graph Intelligence: PyTorch Geometric Graph Transformer / GPS / GAT / MPNN."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, GINEConv, GlobalAttention, TransformerConv, global_mean_pool

from app.molecular.graph_builder import ATOM_FEATURE_DIM, EDGE_FEATURE_DIM, PE_DIM


class GraphEncoder(nn.Module):
    """Graph Transformer (GPS-style local + global attention) with RWPE and graph-level pooling."""

    def __init__(
        self,
        out_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 3,
        heads: int = 4,
        arch: str = "graph_transformer",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.out_dim = out_dim
        self.node_in = nn.Linear(ATOM_FEATURE_DIM + PE_DIM, hidden_dim)
        self.edge_in = nn.Linear(EDGE_FEATURE_DIM, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.local_mpnns = nn.ModuleList()

        for _ in range(num_layers):
            if arch == "gat":
                self.convs.append(
                    GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, edge_dim=hidden_dim, dropout=dropout)
                )
            elif arch == "mpnn":
                mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINEConv(mlp, edge_dim=hidden_dim))
            else:
                # GraphGPS-style hybrid: local GINE message passing + TransformerConv attention
                local_mlp = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.local_mpnns.append(GINEConv(local_mlp, edge_dim=hidden_dim))
                self.convs.append(
                    TransformerConv(
                        hidden_dim,
                        hidden_dim // heads,
                        heads=heads,
                        edge_dim=hidden_dim,
                        dropout=dropout,
                    )
                )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.attn_pool = GlobalAttention(gate_nn=self.gate_nn)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        pe: torch.Tensor,
        batch: torch.Tensor,
        return_node_embeddings: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        h = self.node_in(torch.cat([x, pe], dim=-1))
        e = self.edge_in(edge_attr) if edge_attr.numel() > 0 else torch.zeros((0, h.size(-1)), device=h.device)

        for idx, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            if edge_index.numel() == 0:
                h_next = h
            elif self.arch == "graph_transformer" and len(self.local_mpnns) > idx:
                h_local = self.local_mpnns[idx](h, edge_index, e)
                h_attn = conv(h, edge_index, e)
                h_next = h + self.dropout(h_local + h_attn)
            else:
                h_next = h + self.dropout(conv(h, edge_index, e))
            h = norm(h_next)

        pooled_attn = self.attn_pool(h, batch)
        pooled_mean = global_mean_pool(h, batch)
        graph_emb = self.out_proj(torch.cat([pooled_attn, pooled_mean], dim=-1))
        if return_node_embeddings:
            return graph_emb, h
        return graph_emb
