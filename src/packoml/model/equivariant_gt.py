"""PackoFlow-S/M: O(2) x S_N equivariant graph transformers with radial rings + per-node t_i."""

from __future__ import annotations

import math
from typing import Literal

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
            if gamma.dim() == 2:
                gamma = gamma.unsqueeze(1)
                beta = beta.unsqueeze(1)
            elif gamma.dim() == 3 and gamma.shape[1] == 1:
                pass
        return h * (1 + gamma) + beta


def gather_neighbors(t: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Memory-safe gather: (B, N, *) x (B, N, K) -> (B, N, K, *) without O(N^2) expand."""
    b, n, k = edges.shape
    tail = t.shape[2:]
    flat = t.reshape(b, n, -1)
    d = flat.shape[-1]
    batch_idx = torch.arange(b, device=t.device).view(b, 1, 1).expand(b, n, k)
    gathered = flat[batch_idx, edges]
    return gathered.reshape(b, n, k, *tail)


# Back-compat alias
_gather_nbr = gather_neighbors


def sinusoidal_time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t: (...,) in [0,1] -> (..., dim) sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half, 1)
    )
    args = t.unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class EquiMessageLayer(nn.Module):
    def __init__(self, c_s: int, c_v: int, c_e: int, n_heads: int):
        super().__init__()
        self.c_s = c_s
        self.c_v = c_v
        self.n_heads = n_heads
        self.norm_h = nn.LayerNorm(c_s)
        self.msg_s = nn.Linear(c_s * 2 + c_e, c_s)
        self.attn = nn.Sequential(nn.Linear(c_s * 2 + c_e, n_heads), nn.Softmax(dim=-1))
        self.vec_up = nn.Linear(c_s * 2 + c_e, c_v * 2)
        self.vec_gate = nn.Linear(c_s, c_v)
        # Compact PaiNN-style gated mix (keeps PackoFlow-M near ~6.4M with plan dims)
        self.u_lin = nn.Linear(c_v, c_v, bias=False)
        self.w_lin = nn.Linear(c_v, c_v, bias=False)
        self.painn_s = nn.Linear(c_s + 2, c_s + c_v)
        self.node_mlp = nn.Sequential(
            nn.Linear(c_s, c_s),
            nn.SiLU(),
            nn.Linear(c_s, c_s),
        )
        # Zero-init residual outputs (DiT / adaLN-Zero style) to keep deep stacks stable
        nn.init.zeros_(self.msg_s.weight)
        nn.init.zeros_(self.msg_s.bias)
        nn.init.zeros_(self.vec_up.weight)
        nn.init.zeros_(self.vec_up.bias)
        nn.init.zeros_(self.painn_s.weight)
        nn.init.zeros_(self.painn_s.bias)
        nn.init.zeros_(self.node_mlp[-1].weight)
        nn.init.zeros_(self.node_mlp[-1].bias)
        nn.init.zeros_(self.vec_gate.weight)
        nn.init.constant_(self.vec_gate.bias, -2.0)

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
        h_n = self.norm_h(h)
        hi = h_n.unsqueeze(2).expand(b, n, k, self.c_s)
        hj = gather_neighbors(h_n, edges)
        cat = torch.cat([hi, hj, e_feat], dim=-1)
        alpha = self.attn(cat).mean(dim=-1, keepdim=True)
        m_s = alpha * self.msg_s(cat)
        h_new = h + m_s.sum(dim=2)
        h_new = h_new + self.node_mlp(self.norm_h(h_new))
        ui = u.unsqueeze(2).expand(b, n, k, 2)
        uj = gather_neighbors(u, edges)
        e_hat = uj - ui
        e_hat = e_hat / (torch.linalg.norm(e_hat, dim=-1, keepdim=True) + 1e-8)
        coeff = self.vec_up(cat)
        c1, c2 = coeff.chunk(2, dim=-1)
        vj = gather_neighbors(v, edges)
        v_from_nbr = (c1.unsqueeze(-1) * vj).sum(dim=2)
        v_from_edge = (c2.unsqueeze(-1) * e_hat.unsqueeze(-2)).sum(dim=2)
        v_msg = v_from_nbr + v_from_edge
        gate = torch.sigmoid(self.vec_gate(h))
        v_new = v + gate.unsqueeze(-1) * v_msg
        # PaiNN gated update: mix vector channels + scalar coupling via ||WV||₂, ⟨UV,WV⟩
        uv = self.u_lin(v_new.transpose(-1, -2)).transpose(-1, -2)  # (B,N,Cv,2)
        wv = self.w_lin(v_new.transpose(-1, -2)).transpose(-1, -2)
        wv_norm = torch.linalg.norm(wv, dim=-1).mean(dim=-1, keepdim=True)
        uv_dot = (uv * wv).sum(dim=-1).mean(dim=-1, keepdim=True)
        painn_in = torch.cat([h_new, wv_norm, uv_dot], dim=-1)
        painn_out = self.painn_s(painn_in)
        ds, dv_scale = painn_out.split([self.c_s, self.c_v], dim=-1)
        h_new = h_new + ds
        v_new = v_new + dv_scale.unsqueeze(-1) * uv
        wall_coeff = torch.tanh(h[..., :1])
        u_hat = u / (torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-8)
        v_new = v_new + wall_coeff.unsqueeze(2) * u_hat.unsqueeze(2)
        return h_new, v_new


class PackoFlow(nn.Module):
    """
    Shared PackoFlow backbone with concentric radial-ring pooling and per-node t_i.

    Profiles (architecture plan §3.2):
      PackoFlow-S: L=8, C_s≈160–176, C_v=48, H=4, k=16 → ~2.8M
      PackoFlow-M: L=10, C_s=224–240, C_v=64, H=8, k=16 → ~6.4M
    """

    def __init__(
        self,
        c_s: int = 176,
        c_v: int = 48,
        n_layers: int = 8,
        n_heads: int = 4,
        k: int = 16,
        cond_dim: int = 96,
        edge_dim: int = 32,
        time_dim: int = 64,
        n_rings: int = 8,
        name: str = "PackoFlow",
    ):
        super().__init__()
        self.name = name
        self.c_s = c_s
        self.c_v = c_v
        self.k = k
        self.n_layers = n_layers
        self.n_rings = n_rings
        self.time_dim = time_dim
        self.cond_dim = cond_dim
        in_dim = 5
        self.node_embed = nn.Linear(in_dim, c_s)
        self.vec_embed = nn.Linear(c_s, c_v)
        self.edge_embed = nn.Sequential(
            nn.Linear(4, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(3 + c_s, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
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
        nn.init.zeros_(self.out_gamma.weight)
        nn.init.zeros_(self.out_gamma.bias)
        nn.init.normal_(self.out_h.weight, std=1e-3)
        nn.init.zeros_(self.out_h.bias)
        self.ring_proj = nn.Linear(c_s * n_rings, cond_dim)
        # Per-node time residual injected into scalars
        self.t_node_proj = nn.Linear(cond_dim, c_s)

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
            t_g = t.mean(dim=1)
        else:
            t_g = t
        t_g = t_g.reshape(-1, 1)
        log_n = log_n.reshape(-1, 1)
        q = q.reshape(-1, 1)
        base = torch.cat([t_g, log_n, q, g_mean], dim=-1)
        return self.cond_mlp(base) + ring_ctx

    def _node_time_cond(self, t_node: torch.Tensor) -> torch.Tensor:
        """t_node: (B,) or (B, N) -> (B, N, cond_dim) time embeddings."""
        if t_node.ndim == 1:
            t_node = t_node.unsqueeze(1).expand(-1, 1)
            # caller expands further
        emb = sinusoidal_time_embed(t_node, self.time_dim)
        return self.time_mlp(emb)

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
        t / t_node: global or per-node timesteps in [0, 1].
        Returns velocity (B, N, 2) — O(2)-equivariant.
        """
        u = u.to(dtype=torch.float32)
        b, nv, _ = u.shape
        log_n = torch.full((b,), math.log(max(n_count, 2)), device=u.device, dtype=torch.float32)
        if t_node is None:
            t_node = t
        if t_node.ndim == 1:
            t_node = t_node.view(b, 1).expand(b, nv)
        elif t_node.ndim == 2 and t_node.shape[1] == 1:
            t_node = t_node.expand(b, nv)
        h0 = node_invariants(u, d_ref, k=6).to(dtype=u.dtype)
        h = self.node_embed(h0)
        # Add per-node time embedding into scalars
        t_emb = self._node_time_cond(t_node)  # (B, N, cond_dim)
        h = h + self.t_node_proj(t_emb)
        u_hat = u / (torch.linalg.norm(u, dim=-1, keepdim=True) + 1e-8)
        v = self.vec_embed(h).view(b, nv, self.c_v, 1) * u_hat.unsqueeze(2)
        edges = k_nn_graph(u, k=self.k)
        e_feat = self.edge_embed(edge_invariants(u, edges, d_ref))
        t_glob = t_node.mean(dim=1)
        cond = self.global_cond(h, u, t_glob, log_n, q)  # (B, cond_dim)
        # Broadcast global cond + residual per-node time for adaLN
        cond_node = cond.unsqueeze(1) + 0.1 * t_emb  # (B, N, cond_dim)
        for layer, ada, ff in zip(self.layers, self.ada, self.ff):
            h = ada(h, cond_node)
            h, v = layer(h, v, u, edges, e_feat)
            h = h + ff(h)
        gamma = self.out_gamma(h)
        w = self.out_h(h)
        v_vel = (v * w.unsqueeze(-1)).sum(dim=2) + gamma * u_hat
        return v_vel

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def PackoFlowS(**kwargs) -> PackoFlow:
    """PackoFlow-S (~2.8M): vertical-slice profile for N≈50..200."""
    defaults = dict(
        c_s=160,
        c_v=48,
        n_layers=8,
        n_heads=4,
        k=16,
        cond_dim=72,
        edge_dim=20,
        time_dim=32,
        n_rings=8,
        name="PackoFlow-S",
    )
    defaults.update(kwargs)
    return PackoFlow(**defaults)


def PackoFlowM(**kwargs) -> PackoFlow:
    """
    PackoFlow-M (~6.4M): production profile for N=100..1200.
    Plan dims L=10, C_s=224, C_v=64, H=8, k=16 (§3.2).
    """
    defaults = dict(
        c_s=224,
        c_v=64,
        n_layers=10,
        n_heads=8,
        k=16,
        cond_dim=96,
        edge_dim=32,
        time_dim=48,
        n_rings=8,
        name="PackoFlow-M",
    )
    defaults.update(kwargs)
    return PackoFlow(**defaults)


ProfileName = Literal["small", "medium", "S", "M", "PackoFlow-S", "PackoFlow-M"]


def build_packoflow(profile: ProfileName | str = "medium", **kwargs) -> PackoFlow:
    key = profile.lower().replace("packoflow-", "").replace("packoflow_", "")
    if key in ("s", "small"):
        return PackoFlowS(**kwargs)
    if key in ("m", "medium"):
        return PackoFlowM(**kwargs)
    raise ValueError(f"Unknown PackoFlow profile: {profile}")
