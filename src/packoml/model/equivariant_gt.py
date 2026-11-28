"""PackoFlow-S: O(2) x S_N equivariant graph transformer (~2.8M params)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from packoml.model.features import edge_invariants, k_nn_graph, node_invariants, radial_ring_pool


class AdaLNZero(nn.Module):
    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.linear = nn.Linear(cond_dim, feat_dim * 2)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gb = self.linear(c)
        gamma, beta = gb.chunk(2, dim=-1)
        if h.dim() == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return h * (1 + gamma) + beta


def _gather_nbr(t: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Gather neighbor node features: (B, N, *) x (B, N, K) -> (B, N, K, *)."""
    b, n, k = edges.shape
    tail = t.shape[2:]
    flat = t.reshape(b, n, -1)
    d = flat.shape[-1]
    expanded = flat.unsqueeze(1).expand(b, n, n, d)
    gathered = torch.gather(expanded, 2, edges.unsqueeze(-1).expand(b, n, k, d))
    return gathered.reshape(b, n, k, *tail)


class EquiMessageLayer(nn.Module):
    def __init__(self, c_s: int, c_v: int, c_e: int, n_heads: int):
        super().__init__()
        self.c_s = c_s
        self.c_v = c_v
        self.n_heads = n_heads
        self.msg_s = nn.Linear(c_s * 2 + c_e, c_s)
        self.attn = nn.Sequential(nn.Linear(c_s * 2 + c_e, n_heads), nn.Softmax(dim=-1))
        self.vec_up = nn.Linear(c_s * 2 + c_e, c_v * 2)
        self.vec_gate = nn.Linear(c_s, c_v)
        self.node_mlp = nn.Sequential(
            nn.Linear(c_s, c_s),
            nn.SiLU(),
            nn.Linear(c_s, c_s),
        )

    def forward(
        self,
        h: torch.Tensor,
        v: torch.Tensor,
        u: torch.Tensor,
        edges: torch.Tensor,
        e_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = h.shape
        k = edges.shape[2]
        hi = h.unsqueeze(2).expand(b, n, k, self.c_s)
        hj = _gather_nbr(h, edges)
        cat = torch.cat([hi, hj, e_feat], dim=-1)
        alpha = self.attn(cat).mean(dim=-1, keepdim=True)
        m_s = alpha * self.msg_s(cat)
        h_new = h + m_s.sum(dim=2)
        h_new = h_new + self.node_mlp(h_new)
        ui = u.unsqueeze(2).expand(b, n, k, 2)
        uj = torch.gather(u.unsqueeze(1).expand(b, n, n, 2), 2, edges.unsqueeze(-1).expand(b, n, k, 2))
        e_hat = (uj - ui)
        e_hat = e_hat / (torch.linalg.norm(e_hat, dim=-1, keepdim=True) + 1e-8)
        coeff = self.vec_up(cat)
        c1, c2 = coeff.chunk(2, dim=-1)
        vj = _gather_nbr(v, edges)
        v_from_nbr = (c1.unsqueeze(-1) * vj).sum(dim=2)
        v_from_edge = (c2.unsqueeze(-1) * e_hat.unsqueeze(-2)).sum(dim=2)
        v_msg = v_from_nbr + v_from_edge
        gate = torch.sigmoid(self.vec_gate(h))
        v_new = v + gate.unsqueeze(-1) * v_msg
        wall_coeff = torch.tanh(h[..., :1])
        u_hat = u / (torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-8)
        v_new = v_new + wall_coeff.unsqueeze(2) * u_hat.unsqueeze(2)
        return h_new, v_new


class PackoFlowS(nn.Module):
    """
    PackoFlow-S profile: L=8, C_s=160, C_v=48, heads=4, k=16 ~2.8M params.
    """

    def __init__(
        self,
        c_s: int = 176,
        c_v: int = 48,
        n_layers: int = 8,
        n_heads: int = 4,
        k: int = 16,
        cond_dim: int = 72,
    ):
        super().__init__()
        self.c_s = c_s
        self.c_v = c_v
        self.k = k
        self.n_layers = n_layers
        in_dim = 5
        self.node_embed = nn.Linear(in_dim, c_s)
        self.vec_embed = nn.Linear(c_s, c_v)
        self.edge_embed = nn.Linear(4, 16)
        self.cond_mlp = nn.Sequential(
            nn.Linear(4, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.layers = nn.ModuleList(
            [EquiMessageLayer(c_s, c_v, 16, n_heads) for _ in range(n_layers)]
        )
        self.ada = nn.ModuleList([AdaLNZero(cond_dim, c_s) for _ in range(n_layers)])
        self.ff = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(c_s, c_s * 2),
                    nn.SiLU(),
                    nn.Linear(c_s * 2, c_s),
                )
                for _ in range(n_layers)
            ]
        )
        self.out_h = nn.Linear(c_s, c_v)
        self.out_gamma = nn.Linear(c_s, 1)
        nn.init.zeros_(self.out_gamma.weight)
        nn.init.zeros_(self.out_gamma.bias)
        nn.init.normal_(self.out_h.weight, std=1e-3)
        nn.init.zeros_(self.out_h.bias)
        self.n_rings = 8
        self.ring_proj = nn.Linear(c_s * self.n_rings, cond_dim)

    def global_cond(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        t: torch.Tensor,
        log_n: torch.Tensor,
        q: torch.Tensor,
    ) -> torch.Tensor:
        rings = radial_ring_pool(h, u, n_rings=self.n_rings)
        ring_ctx = self.ring_proj(rings.reshape(rings.shape[0], -1))
        g_mean = h.mean(dim=1)
        if t.ndim > 1:
            t = t.mean(dim=1)
        t = t.reshape(-1, 1)
        log_n = log_n.reshape(-1, 1)
        q = q.reshape(-1, 1)
        base = torch.cat([t, log_n, q, g_mean[..., :1]], dim=-1)
        return self.cond_mlp(base) + ring_ctx

    def forward(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        n_count: int,
        q: torch.Tensor,
        d_ref: float,
        t_node: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        u: (B, N, 2) unit disk coords.
        Returns velocity (B, N, 2) — O(2)-equivariant.
        """
        u = u.to(dtype=torch.float32)
        b, nv, _ = u.shape
        log_n = torch.full((b,), math.log(max(n_count, 2)), device=u.device, dtype=torch.float32)
        if t_node is None:
            t_node = t
        if t.ndim == 1:
            t = t.view(b, 1).expand(b, nv)
        h0 = node_invariants(u, d_ref, k=6).to(dtype=u.dtype)
        h = self.node_embed(h0)
        u_hat = u / (torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-8)
        v = self.vec_embed(h).view(b, nv, self.c_v, 1) * u_hat.unsqueeze(2)
        edges = k_nn_graph(u, k=self.k)
        e_feat = self.edge_embed(edge_invariants(u, edges, d_ref))
        t_glob = t_node if t_node.ndim == 1 else t_node.mean(dim=1)
        cond = self.global_cond(h, u, t_glob, log_n, q)
        for layer, ada, ff in zip(self.layers, self.ada, self.ff):
            h = ada(h, cond)
            h, v = layer(h, v, u, edges, e_feat)
            h = h + ff(h)
        gamma = self.out_gamma(h)
        w = self.out_h(h)
        v_vel = (v * w.unsqueeze(-1)).sum(dim=2) + gamma * u_hat
        return v_vel

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)