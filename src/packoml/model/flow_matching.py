"""Conditional Flow Matching loss, CFG, Heun sampler (Mode A from-scratch & Mode B partial)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from packoml.data.coupling import ot_permutation, sample_prior_vogel
from packoml.data.normalize import reference_pair_distance
from packoml.model.equivariant_gt import PackoFlow, PackoFlowS
from packoml.model.features import hexatic_order, largest_cavity_point


def sample_logit_normal_t(batch: int, device: torch.device) -> torch.Tensor:
    z = torch.randn(batch, device=device) * 1.0 + 0.3
    return torch.sigmoid(z)


def sample_per_node_timesteps(
    batch: int,
    n: int,
    device: torch.device,
    patch_frac: float = 0.20,
) -> torch.Tensor:
    """
    Training schedule for per-node t_i (plan §3.4):
      80% uniform t across nodes, 20% spatially correlated patches.
    Returns (B, N).
    """
    t_glob = sample_logit_normal_t(batch, device)
    t = t_glob.view(batch, 1).expand(batch, n).clone()
    n_patch = max(1, int(round(batch * patch_frac)))
    if n_patch == 0 or n < 4:
        return t
    # Spatially correlated: pick a center and lower/raise a disk neighborhood
    for bi in range(n_patch):
        center = torch.randint(0, n, (1,), device=device).item()
        # Fake spatial correlation via index-neighborhood + random offset
        idx = torch.arange(n, device=device)
        # circular wrap neighborhood of ~N/5 nodes
        width = max(2, n // 5)
        dist = torch.minimum((idx - center).abs(), n - (idx - center).abs())
        mask = dist <= width
        offset = (torch.rand(1, device=device) - 0.5) * 0.4
        t[bi] = torch.where(mask, (t[bi] + offset).clamp(0.05, 0.95), t[bi])
    return t


@dataclass
class FlowTrainConfig:
    cfg_dropout: float = 0.15
    cfg_weight: float = 2.0
    lambda_overlap: float = 0.05
    target_q: float = 4.5
    ode_steps: int = 24
    device: str = "cpu"
    # Mode B defaults
    t_start_min: float = 0.4
    t_start_max: float = 0.8
    psi_threshold: float = 0.7
    defect_t_lo: float = 0.35
    defect_t_hi: float = 0.55
    crystal_t_lo: float = 0.80
    crystal_t_hi: float = 0.95
    # Training: fraction of batches with spatially correlated per-node t
    patch_t_frac: float = 0.20


class FlowMatchingLoss(nn.Module):
    def __init__(self, model: PackoFlow | PackoFlowS, cfg: FlowTrainConfig | None = None):
        super().__init__()
        self.model = model
        self.cfg = cfg or FlowTrainConfig()

    def forward(
        self,
        u0: torch.Tensor,
        u1: torch.Tensor,
        n: int,
        q: torch.Tensor,
        d_ref: float,
        use_per_node_t: bool = True,
    ) -> torch.Tensor:
        b = u0.shape[0]
        device = u0.device
        n_nodes = u0.shape[1]
        if use_per_node_t:
            t_node = sample_per_node_timesteps(b, n_nodes, device, self.cfg.patch_t_frac)
            t = t_node.unsqueeze(-1)  # (B, N, 1)
        else:
            t_scalar = sample_logit_normal_t(b, device).view(b, 1, 1)
            t = t_scalar.expand(b, n_nodes, 1)
            t_node = t_scalar.view(b, 1).expand(b, n_nodes)
        # OT coupling on CPU numpy for exactness
        u1p = []
        for bi in range(b):
            u1p.append(
                torch.tensor(
                    ot_permutation(u0[bi].detach().cpu().numpy(), u1[bi].detach().cpu().numpy()),
                    device=device,
                    dtype=u0.dtype,
                )
            )
        u1p = torch.stack(u1p, dim=0)
        ut = (1 - t) * u0 + t * u1p
        v_tgt = u1p - u0
        q_in = q.clone()
        if self.training and self.cfg.cfg_dropout > 0:
            mask = torch.rand(b, device=device) < self.cfg.cfg_dropout
            q_in[mask] = 0.0
        v_pred = self.model(ut, t_node.mean(dim=1), n, q_in, d_ref, t_node=t_node)
        scale = max(float(d_ref) ** 2, 1e-6)
        loss_fm = F.mse_loss(v_pred, v_tgt) / scale
        mask_late = (t.mean(dim=(1, 2)) > 0.7).float().view(b, 1, 1)
        u_hat = ut + (1 - t) * v_pred
        # Cheap overlap proxy without full N^2 when possible: use kNN min distances
        if n_nodes <= 256:
            overlap = torch.relu(1.0 - torch.cdist(u_hat, u_hat)).mean()
        else:
            from packoml.model.features import k_nn_graph, _gather_points

            knn = k_nn_graph(u_hat, k=min(8, n_nodes - 1))
            nbr = _gather_points(u_hat, knn)
            dmin = torch.linalg.norm(nbr - u_hat.unsqueeze(2), dim=-1).min(dim=-1).values
            overlap = torch.relu(1.0 - dmin).mean()
        loss = loss_fm + self.cfg.lambda_overlap * overlap * mask_late.mean()
        return loss


def ot_align_to_seed(u0: torch.Tensor, u_seed: torch.Tensor) -> torch.Tensor:
    """OT-permute each seed toward prior sample so U_t stays on training marginal."""
    device = u0.device
    out = []
    for bi in range(u0.shape[0]):
        out.append(
            torch.tensor(
                ot_permutation(u0[bi].detach().cpu().numpy(), u_seed[bi].detach().cpu().numpy()),
                device=device,
                dtype=u0.dtype,
            )
        )
    return torch.stack(out, dim=0)


def build_mode_b_state(
    u_seed: torch.Tensor,
    t_start: float,
    cfg: FlowTrainConfig,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Build OT-aligned U_{t_start} with per-node t_i for grain-boundary annealing.
    Defects (|ψ6| < threshold) get lower t_i ∈ [0.35, 0.55]; crystals keep high t_i.
    Returns (u_t, t_node) with shapes (B, N, 2) and (B, N).
    """
    device = u_seed.device
    batch, n, _ = u_seed.shape
    u0 = sample_prior_vogel(n, batch=batch, device=device, seed=seed)
    u1 = ot_align_to_seed(u0, u_seed)
    psi = hexatic_order(u1, k=6)
    # Base t_start, then anneal defects
    t_node = torch.full((batch, n), t_start, device=device, dtype=u_seed.dtype)
    defect = psi < cfg.psi_threshold
    # Sample defect / crystal bands
    t_def = cfg.defect_t_lo + (cfg.defect_t_hi - cfg.defect_t_lo) * torch.rand(
        batch, n, device=device
    )
    t_xtal = cfg.crystal_t_lo + (cfg.crystal_t_hi - cfg.crystal_t_lo) * torch.rand(
        batch, n, device=device
    )
    # Blend: if t_start provided, clamp defect toward lower band, crystal toward max(t_start, crystal_lo)
    t_node = torch.where(defect, torch.minimum(t_def, torch.full_like(t_def, t_start)), t_xtal)
    # Ensure non-defect nodes are at least t_start when t_start is high
    t_node = torch.where(~defect, torch.maximum(t_node, torch.full_like(t_node, t_start)), t_node)
    t_node = t_node.clamp(0.05, 0.98)
    u_t = (1.0 - t_node.unsqueeze(-1)) * u0 + t_node.unsqueeze(-1) * u1
    return u_t, t_node


def surgery_n_minus_1(u_seed: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """
    N+1 → N surgery: drop the lowest-|ψ6| grain-boundary circle.
    u_seed: (B, N+1, 2) -> (B, N, 2)
    """
    psi = hexatic_order(u_seed, k=6)
    drop = psi.argmin(dim=1)  # (B,)
    b, np1, _ = u_seed.shape
    n = np1 - 1
    out = []
    for bi in range(b):
        mask = torch.ones(np1, dtype=torch.bool, device=u_seed.device)
        mask[int(drop[bi])] = False
        out.append(u_seed[bi, mask])
    return torch.stack(out, dim=0)


def surgery_n_plus_1(u_seed: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """
    N-1 → N surgery: insert a circle into the largest cavity.
    u_seed: (B, N-1, 2) -> (B, N, 2)
    """
    b, nm1, _ = u_seed.shape
    out = []
    for bi in range(b):
        site = largest_cavity_point(u_seed[bi], seed=seed + bi)
        out.append(torch.cat([u_seed[bi], site.view(1, 2)], dim=0))
    return torch.stack(out, dim=0)


class PackoFlowSampler:
    def __init__(self, model: PackoFlow | nn.Module, cfg: FlowTrainConfig | None = None):
        self.model = model
        self.cfg = cfg or FlowTrainConfig()

    def _cfg_velocity(
        self,
        u: torch.Tensor,
        t: torch.Tensor,
        n: int,
        q_t: torch.Tensor,
        d_ref: float,
        t_node: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v0 = self.model(u, t, n, torch.zeros_like(q_t), d_ref, t_node=t_node)
        v1 = self.model(u, t, n, q_t, d_ref, t_node=t_node)
        return v0 + self.cfg.cfg_weight * (v1 - v0)

    def _project_disk(self, u: torch.Tensor) -> torch.Tensor:
        rad = torch.linalg.norm(u, dim=-1, keepdim=True)
        return torch.where(rad > 1, u / rad.clamp(min=1e-8), u)

    @torch.no_grad()
    def sample(
        self,
        n: int,
        batch: int = 1,
        q: float | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Mode A: from scratch t=0→1 with CFG (Heun / RK2)."""
        device = torch.device(device)
        self.model.eval()
        q_val = self.cfg.target_q if q is None else q
        u = sample_prior_vogel(n, batch=batch, device=device, seed=seed)
        t_grid = torch.linspace(0, 1, self.cfg.ode_steps + 1, device=device)
        q_t = torch.full((batch,), q_val, device=device)
        d_ref = reference_pair_distance(n)
        for i in range(self.cfg.ode_steps):
            t = torch.full((batch,), float(t_grid[i]), device=device)
            dt = float(t_grid[i + 1] - t_grid[i])
            v = self._cfg_velocity(u, t, n, q_t, d_ref)
            u_euler = u + dt * v
            t2 = torch.full((batch,), float(t_grid[i + 1]), device=device)
            vb = self._cfg_velocity(u_euler, t2, n, q_t, d_ref)
            u = u + 0.5 * dt * (v + vb)
        return self._project_disk(u)

    @torch.no_grad()
    def sample_partial(
        self,
        u_seed: torch.Tensor,
        n: int | None = None,
        t_start: float = 0.6,
        psi_threshold: float | None = None,
        q: float | None = None,
        device: str | torch.device | None = None,
        seed: int = 1,
        heun: bool = True,
    ) -> torch.Tensor:
        """
        Mode B: OT-aligned partial flow editing (t_start ∈ [0.4, 0.8] → 1)
        with targeted grain-boundary annealing via per-node t_i.
        """
        if device is None:
            device = u_seed.device
        device = torch.device(device)
        self.model.eval()
        u_seed = u_seed.to(device=device, dtype=torch.float32)
        if n is None:
            n = u_seed.shape[1]
        cfg = self.cfg
        if psi_threshold is not None:
            # temporary override
            old = cfg.psi_threshold
            cfg.psi_threshold = psi_threshold
        else:
            old = None
        t_start = float(np.clip(t_start, cfg.t_start_min, cfg.t_start_max))
        u, t_node0 = build_mode_b_state(u_seed, t_start, cfg, seed=seed)
        if old is not None:
            cfg.psi_threshold = old
        batch = u.shape[0]
        q_t = torch.full((batch,), q if q is not None else cfg.target_q, device=device)
        d_ref = reference_pair_distance(n)
        # Integrate from mean(t_node) toward 1; keep relative node offsets decaying
        t0 = float(t_node0.mean())
        steps = max(8, cfg.ode_steps // 2)
        for si in range(steps):
            alpha = (si + 1) / steps
            # Advance each node's time toward 1, preserving defect lag early on
            t_node = t_node0 + alpha * (1.0 - t_node0)
            t_glob = t_node.mean(dim=1)
            dt_scale = (1.0 - t0) / steps
            v = self._cfg_velocity(u, t_glob, n, q_t, d_ref, t_node=t_node)
            if heun:
                u_euler = u + dt_scale * v
                t_node2 = t_node0 + min(1.0, alpha + 1.0 / steps) * (1.0 - t_node0)
                vb = self._cfg_velocity(
                    u_euler, t_node2.mean(dim=1), n, q_t, d_ref, t_node=t_node2
                )
                u = u + 0.5 * dt_scale * (v + vb)
            else:
                u = u + dt_scale * v
        return self._project_disk(u)

    @torch.no_grad()
    def sample_mode_b_surgery(
        self,
        u_neighbor: torch.Tensor,
        target_n: int,
        t_start: float = 0.6,
        q: float | None = None,
        device: str | torch.device | None = None,
        seed: int = 2,
    ) -> torch.Tensor:
        """
        Mode B with N±1 surgery:
          - if neighbor has N+1 points, drop a grain-boundary circle then edit
          - if neighbor has N-1 points, insert into largest cavity then edit
        """
        if device is None:
            device = u_neighbor.device
        device = torch.device(device)
        u_neighbor = u_neighbor.to(device=device, dtype=torch.float32)
        n_src = u_neighbor.shape[1]
        if n_src == target_n + 1:
            u_seed = surgery_n_minus_1(u_neighbor, seed=seed)
        elif n_src == target_n - 1:
            u_seed = surgery_n_plus_1(u_neighbor, seed=seed)
        elif n_src == target_n:
            u_seed = u_neighbor
        else:
            raise ValueError(f"surgery expects N±1 or N (got {n_src}, target {target_n})")
        return self.sample_partial(
            u_seed, n=target_n, t_start=t_start, q=q, device=device, seed=seed
        )


# Re-export for model.__init__
from packoml.data.coupling import sample_prior_vogel as sample_prior_vogel  # noqa: E402,F401
