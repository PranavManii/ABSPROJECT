"""3D Molecular Intelligence: E(3)-invariant distance & angle network with multi-conformer attention pooling."""

from __future__ import annotations

import torch
import torch.nn as nn


class GaussianRBF(nn.Module):
    """Gaussian radial basis expansion for interatomic 3D distances (E(3)-invariant)."""

    def __init__(self, num_rbf: int = 32, cutoff: float = 10.0) -> None:
        super().__init__()
        centers = torch.linspace(0.0, cutoff, num_rbf)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / ((cutoff / num_rbf) ** 2 + 1e-6)

    def forward(self, dists: torch.Tensor) -> torch.Tensor:
        diff = dists.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * (diff ** 2))


class Conformer3DEncoder(nn.Module):
    """E(3)-invariant 3D conformer encoder with distance/angle geometry and conformer attention pooling."""

    def __init__(
        self,
        out_dim: int = 128,
        hidden_dim: int = 96,
        num_rbf: int = 32,
        cutoff: float = 10.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.cutoff = cutoff
        self.atom_embed = nn.Embedding(120, hidden_dim)
        self.rbf = GaussianRBF(num_rbf=num_rbf, cutoff=cutoff)
        self.dist_mlp = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.angle_proj = nn.Linear(4, hidden_dim)
        self.node_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.conf_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def encode_single_conformer(
        self, atomic_nums: torch.Tensor, coords: torch.Tensor
    ) -> torch.Tensor:
        """Encode one conformer (N_atoms,) and (N_atoms, 3) -> (hidden_dim,)."""
        n = coords.size(0)
        if n == 0:
            return torch.zeros(self.atom_embed.embedding_dim, device=coords.device)
        z = atomic_nums.clamp(0, 119)
        h = self.atom_embed(z)

        diff = coords.unsqueeze(1) - coords.unsqueeze(0)  # (N, N, 3)
        dists = torch.linalg.norm(diff, dim=-1)  # (N, N)
        mask = (dists > 1e-4) & (dists < self.cutoff)
        rbf_feat = self.rbf(dists)
        w = self.dist_mlp(rbf_feat) * mask.unsqueeze(-1).float()
        msg = torch.einsum("ijh,jh->ih", w, h) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        # Summary local angular geometry statistics per atom (mean/std cosine to 2 nearest neighbors)
        if n >= 3:
            dists_inf = dists + torch.eye(n, device=coords.device) * 1e6
            _, nn_idx = torch.topk(dists_inf, k=2, dim=-1, largest=False)
            v1 = coords[nn_idx[:, 0]] - coords
            v2 = coords[nn_idx[:, 1]] - coords
            cos_theta = (v1 * v2).sum(dim=-1) / (
                torch.linalg.norm(v1, dim=-1) * torch.linalg.norm(v2, dim=-1) + 1e-6
            )
            min_d = dists_inf.min(dim=-1).values
            max_d = dists.max(dim=-1).values
            geom = torch.stack(
                [cos_theta, torch.sin(torch.acos(cos_theta.clamp(-0.999, 0.999))), min_d / 10.0, max_d / 20.0],
                dim=-1,
            )
        else:
            geom = torch.zeros((n, 4), device=coords.device)

        h_out = self.node_update(torch.cat([h + msg, self.angle_proj(geom)], dim=-1))
        return h_out.mean(dim=0)

    def forward(
        self,
        conformer_batches: list[list[tuple[torch.Tensor, torch.Tensor]]],
        device: torch.device,
    ) -> tuple[torch.Tensor, list[list[float]]]:
        """Encode a batch of molecules, each with K conformers -> (B, out_dim) and attention weights."""
        mol_embs: list[torch.Tensor] = []
        attn_weights_out: list[list[float]] = []

        for mol_confs in conformer_batches:
            if not mol_confs:
                mol_embs.append(torch.zeros(self.atom_embed.embedding_dim, device=device))
                attn_weights_out.append([])
                continue
            conf_vecs = torch.stack(
                [self.encode_single_conformer(z.to(device), c.to(device)) for z, c in mol_confs],
                dim=0,
            )  # (K, hidden_dim)
            scores = self.conf_attn(conf_vecs).squeeze(-1)
            weights = torch.softmax(scores, dim=0)
            pooled = (conf_vecs * weights.unsqueeze(-1)).sum(dim=0)
            mol_embs.append(pooled)
            attn_weights_out.append([round(float(w), 4) for w in weights.detach().cpu().tolist()])

        return self.out_proj(torch.stack(mol_embs, dim=0)), attn_weights_out
