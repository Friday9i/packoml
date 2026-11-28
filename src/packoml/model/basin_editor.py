"""BasinEditor: O(2)×S_N equivariant residual ΔU on a good packing basin."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from packoml.model.equivariant_gt import AdaLNZero, EquiMessageLayer, PackoFlow
from packoml.model.features import edge_invariants, hexatic_order, k_nn_graph, node_invariants, radial_ring_pool


class BasinEditor(nn.Module):
    """
    Predict a small collective displacement ΔU from a seed basin U.

    Architecture reuses PackoFlow-S message layers + k-NN / |ψ6| / wall features,
    but the output is a residual displacement (not a flow velocity), gated toward
    low-|ψ6| rattlers and L2-capped per-node / globally.
    """

    def __init__(
        self,
        c_s: int = 128,
        c_v: int = 32,
        n_layers: int = 6,
        n_heads: int = 4,
        k: int = 16,
        cond_dim: int = 64,
        edge_dim: int = 20,
        n_rings: int = 8,
        psi_threshold: float = 0.7,
        max_step: float = 0.08,
        name: str = "BasinEditor",
    ) -> None:
        super().__init__()
        self.name = name
        self.c_s = c_s
        self.c_v = c_v
        self.k = k
        self.n_rings = n_rings
        self.psi_threshold = psi_threshold
        self.max_step = max_step
        self.cond_dim = cond_dim

        self.node_embed = nn.Linear(5, c_s)
        self.vec_embed = nn.Linear(c_s, c_v)
        self.edge_embed = nn.Sequential(
            nn.Linear(4, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(2 + c_s, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.ring_proj = nn.Linear(c_s * n_rings, cond_dim)
        self.layers = nn.ModuleList(
            [EquiMessageLayer(c_s, c_v, edge_dim, n_heads) for _ in range(n_layers)]
        )
        self.ada = nn.ModuleList([AdaLNZero(cond_dim, c_s) for _ in range(n_layers)])
        self.ff = nn.ModuleList()
        for _ in range(n_layers):
            block = nn.Sequential(
                nn.LayerNorm(c_s),
                nn.Linear(c_s, c_s * 2),
                nn.SiLU(),
                nn.Linear(c_s * 2, c_s),
            )
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
            self.ff.append(block)
        self.out_h = nn.Linear(c_s, c_v)
        self.out_gamma = nn.Linear(c_s, 1)
        self.rattler_gate = nn.Sequential(
            nn.Linear(c_s + 1, c_s),
            nn.SiLU(),
            nn.Linear(c_s, 1),
        )
        # Start near-zero so early edits are tiny
        nn.init.zeros_(self.out_gamma.weight)
        nn.init.zeros_(self.out_gamma.bias)
        nn.init.normal_(self.out_h.weight, std=1e-3)
        nn.init.zeros_(self.out_h.bias)
        nn.init.zeros_(self.rattler_gate[-1].weight)
        nn.init.constant_(self.rattler_gate[-1].bias, -1.0)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        u: torch.Tensor,
        n_count: int,
        d_ref: float,
        q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        u: (B, N, 2) unit-container centers (Best/All frame).
        Returns ΔU (B, N, 2), L2-capped and rattler-gated.
        """
        u = u.to(dtype=torch.float32)
        b, n, _ = u.shape
        if q is None:
            q = torch.ones(b, device=u.device, dtype=u.dtype)
        else:
            q = q.reshape(b).to(dtype=u.dtype, device=u.device)
        log_n = torch.full((b,), math.log(max(n_count, 2)), device=u.device, dtype=u.dtype)
        h0 = node_invariants(u, d_ref, k=6).to(dtype=u.dtype)
        h = self.node_embed(h0)
        u_hat = u / (torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-8)
        v = self.vec_embed(h).view(b, n, self.c_v, 1) * u_hat.unsqueeze(2)
        edges = k_nn_graph(u, k=self.k)
        e_feat = self.edge_embed(edge_invariants(u, edges, d_ref))
        rings = radial_ring_pool(h, u, n_rings=self.n_rings)
        ring_ctx = self.ring_proj(rings.reshape(b, -1))
        g_mean = h.mean(dim=1)
        cond = self.cond_mlp(torch.cat([log_n.unsqueeze(-1), q.unsqueeze(-1), g_mean], dim=-1))
        cond = cond + ring_ctx
        cond_node = cond.unsqueeze(1).expand(b, n, self.cond_dim)
        for layer, ada, ff in zip(self.layers, self.ada, self.ff):
            h = ada(h, cond_node)
            h, v = layer(h, v, u, edges, e_feat)
            h = h + ff(h)
        gamma = self.out_gamma(h)
        w = self.out_h(h)
        delta = (v * w.unsqueeze(-1)).sum(dim=2) + gamma * u_hat

        psi = hexatic_order(u, k=6).unsqueeze(-1)  # (B,N,1)
        psi = torch.nan_to_num(psi, nan=0.0)
        gate = torch.sigmoid(self.rattler_gate(torch.cat([h, psi], dim=-1)))
        # Boost low-|ψ6| sites
        rattler = (psi < self.psi_threshold).to(dtype=u.dtype)
        gate = gate * (0.35 + 0.65 * rattler)
        delta = torch.nan_to_num(delta * gate, nan=0.0, posinf=0.0, neginf=0.0)

        # Per-node L2 cap
        norms = torch.linalg.norm(delta, dim=-1, keepdim=True).clamp(min=1e-8)
        delta = delta * torch.clamp(self.max_step / norms, max=1.0)
        # Global RMS cap (collective motion)
        rms = torch.sqrt((delta**2).mean(dim=(1, 2), keepdim=True)).clamp(min=1e-8)
        delta = delta * torch.clamp((0.5 * self.max_step) / rms, max=1.0)
        return torch.nan_to_num(delta, nan=0.0, posinf=0.0, neginf=0.0)

    def apply_edit(self, u: torch.Tensor, n_count: int, d_ref: float, q: torch.Tensor | None = None) -> torch.Tensor:
        """Return U' = project(U + ΔU) into the closed unit disk."""
        delta = self.forward(u, n_count, d_ref, q=q)
        return self.project_disk(u + delta)

    def sample_edit(
        self,
        u: torch.Tensor,
        n_count: int,
        d_ref: float,
        sigma: float = 0.01,
        q: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Stochastic ΔU for REINFORCE: a = clip(μ + σ ε), ε ~ N(0,I).

        Returns (u_edited, mu, action) where action is the pre-project ΔU used
        for the Gaussian log-prob (μ is the deterministic forward mean).
        Caps are applied to the sampled action so the policy stays a perturbation.
        """
        mu = self.forward(u, n_count, d_ref, q=q)
        eps = torch.randn_like(mu)
        raw = mu + float(sigma) * eps
        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        # Re-apply the same caps as forward (sample can exceed them).
        # Detach the executed action so log π(a|μ) has a non-zero score ∇_μ.
        norms = torch.linalg.norm(raw, dim=-1, keepdim=True).clamp(min=1e-8)
        capped = raw * torch.clamp(self.max_step / norms, max=1.0)
        rms = torch.sqrt((capped**2).mean(dim=(1, 2), keepdim=True)).clamp(min=1e-8)
        action = (capped * torch.clamp((0.5 * self.max_step) / rms, max=1.0)).detach()
        return self.project_disk(u + action), mu, action

    @staticmethod
    def project_disk(u2: torch.Tensor) -> torch.Tensor:
        rad = torch.linalg.norm(u2, dim=-1, keepdim=True)
        return torch.where(rad > 1.0, u2 / rad.clamp(min=1e-8) * 0.999, u2)

    @staticmethod
    def gaussian_log_prob(mu: torch.Tensor, action: torch.Tensor, sigma: float) -> torch.Tensor:
        """Per-batch log π(a|μ) for isotropic Gaussian (sum over N×2)."""
        inv = 1.0 / max(float(sigma) ** 2, 1e-12)
        diff = action - mu
        return -0.5 * inv * (diff**2).sum(dim=(1, 2))


def build_basin_editor(**kwargs) -> BasinEditor:
    return BasinEditor(**kwargs)
