"""Paper-faithful Context-Conditioned Feature Refinement (CFCR) implementing Eqs. (7)-(9) of KSPR-Det."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import DBSCAN


class CFCRModule(nn.Module):
    """Exact implementation of Section 3.3 (Eqs. 7-9) of KSPR-Det.

    - Learned projections W_q, W_k for fine-level RoI-to-aspect attention (Eq. 7)
    - Cosine-distance DBSCAN (eps=0.35, min_samples=2) with noise aspects retained as singleton clusters
    - Group-level attention M_group and re-normalized modulated fine attention M' (Eq. 7)
    - Fine branch f_fine and group branch f_group aggregation (Eq. 8)
    - Scalar gate alpha_i = sigmoid(W_alpha [z_b; f_fine; f_group] + b_alpha) and LN(z_b + W_f f_i) (Eq. 9)
    """

    def __init__(
        self,
        dim: int = 512,
        tau_a: float = 0.1,
        tau_g: float = 0.1,
        dbscan_eps: float = 0.35,
        dbscan_min_samples: int = 2,
        max_aspects: int = 32,
    ):
        super().__init__()
        self.dim = dim
        self.tau_a = tau_a
        self.tau_g = tau_g
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.max_aspects = max_aspects

        self.w_q = nn.Linear(dim, dim, bias=False)
        self.w_k = nn.Linear(dim, dim, bias=False)
        self.gate = nn.Linear(dim * 3, 1, bias=True)
        self.w_f = nn.Linear(dim, dim, bias=True)
        self.layer_norm = nn.LayerNorm(dim)

    def _cluster_aspects(self, z_aspects: torch.Tensor) -> List[torch.Tensor]:
        """Group normalized aspect embeddings via cosine-distance DBSCAN; noise (-1) stays singleton."""
        n = z_aspects.shape[0]
        if n == 1:
            return [torch.tensor([0], device=z_aspects.device, dtype=torch.long)]

        normed = F.normalize(z_aspects, p=2, dim=-1)
        sim = torch.matmul(normed, normed.t()).clamp(-1.0, 1.0)
        dist = (1.0 - sim).clamp(min=0.0, max=2.0).detach().cpu().numpy().astype(np.float64)
        np.fill_diagonal(dist, 0.0)

        labels = DBSCAN(
            eps=self.dbscan_eps,
            min_samples=self.dbscan_min_samples,
            metric="precomputed",
        ).fit_predict(dist)

        groups: List[torch.Tensor] = []
        unique_non_noise = sorted(int(l) for l in set(labels.tolist()) if l >= 0)
        for lbl in unique_non_noise:
            idx = np.where(labels == lbl)[0]
            groups.append(torch.as_tensor(idx, device=z_aspects.device, dtype=torch.long))
        # Noise aspects (-1) remain singleton clusters (Section 3.3.1)
        for idx in np.where(labels == -1)[0]:
            groups.append(torch.tensor([int(idx)], device=z_aspects.device, dtype=torch.long))
        return groups

    def forward(self, z_b: torch.Tensor, z_aspects: Optional[torch.Tensor]) -> torch.Tensor:
        """Refine RoI features z_b (R, D) using current-image aspect embeddings z_aspects (n, D)."""
        if z_aspects is None or z_aspects.numel() == 0:
            return z_b

        if z_aspects.dim() == 1:
            z_aspects = z_aspects.unsqueeze(0)
        z_aspects = z_aspects[: self.max_aspects].to(device=z_b.device, dtype=z_b.dtype)
        r_count, dim = z_b.shape
        n_aspects = z_aspects.shape[0]
        if n_aspects == 0:
            return z_b

        # Eq. (7): Fine-level attention M(i, j)
        q = self.w_q(z_b)  # (R, D)
        k = self.w_k(z_aspects)  # (n, D)
        m_fine = F.softmax(torch.matmul(q, k.t()) / self.tau_a, dim=-1)  # (R, n)

        # DBSCAN clusters + group-level attention M_group(i, k)
        groups = self._cluster_aspects(z_aspects)
        num_groups = len(groups)
        m_bar = torch.zeros((r_count, num_groups), device=z_b.device, dtype=z_b.dtype)
        for g_idx, members in enumerate(groups):
            m_bar[:, g_idx] = m_fine[:, members].mean(dim=-1)
        m_group = F.softmax(m_bar / self.tau_g, dim=-1)  # (R, L)

        # Modulated and re-normalized fine attention M'(i, j)
        m_tilde = torch.zeros_like(m_fine)
        for g_idx, members in enumerate(groups):
            m_tilde[:, members] = m_fine[:, members] * m_group[:, g_idx : g_idx + 1]
        m_prime = m_tilde / m_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (R, n)

        # Eq. (8): Fine and group context features
        f_fine = torch.matmul(m_prime, z_aspects)  # (R, D)
        f_group = torch.zeros((r_count, dim), device=z_b.device, dtype=z_b.dtype)
        for g_idx, members in enumerate(groups):
            sub_w = m_prime[:, members]
            sub_w = sub_w / sub_w.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            f_group_k = torch.matmul(sub_w, z_aspects[members])  # (R, D)
            f_group = f_group + m_group[:, g_idx : g_idx + 1] * f_group_k

        # Eq. (9): Gated residual fusion + LayerNorm
        alpha = torch.sigmoid(self.gate(torch.cat([z_b, f_fine, f_group], dim=-1)))  # (R, 1)
        f_i = alpha * f_fine + (1.0 - alpha) * f_group
        z_b_refined = self.layer_norm(z_b + self.w_f(f_i))
        return z_b_refined
