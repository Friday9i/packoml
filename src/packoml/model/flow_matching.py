"""Conditional Flow Matching loss, CFG, Heun sampler (mode A/B)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from packoml.data.coupling import ot_permutation, sample_prior_vogel
from packoml.data.normalize import project_to_closed_unit_disk, reference_pair_distance
from packoml.model.equivariant_gt import PackoFlowS


def sample_logit_normal_t(batch: int, device: torch.device) -> torch.Tensor:
    z = torch.randn(batch, device=device) * 1.0 + 0.3
    return torch.sigmoid(z)


@dataclass
class FlowTrainConfig:
    cfg_dropout: float = 0.15
    cfg_weight: float = 2.0
    lambda_overlap: float = 0.05
    target_q: float = 4.5
    ode_steps: int = 24
    device: str = "cpu"


class FlowMatchingLoss(nn.Module):
    def __init__(self, model: PackoFlowS, cfg: FlowTrainConfig | None = None):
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
    ) -> torch.Tensor:
        b = u0.shape[0]
        device = u0.device
        t = sample_logit_normal_t(b, device).view(b, 1, 1)
        # OT coupling on CPU numpy for exactness
        u1p = []
        for bi in range(b):
            u1p.append(torch.tensor(ot_permutation(u0[bi].cpu().numpy(), u1[bi].cpu().numpy()), device=device))
        u1p = torch.stack(u1p, dim=0)
        ut = (1 - t) * u0 + t * u1p
        v_tgt = u1p - u0
        q_in = q.clone()
        if self.training and self.cfg.cfg_dropout > 0:
            mask = torch.rand(b, device=device) < self.cfg.cfg_dropout
            q_in[mask] = 0.0
        v_pred = self.model(ut, t.squeeze(-1).squeeze(-1), n, q_in, d_ref)
        scale = max(float(d_ref) ** 2, 1e-6)
        loss_fm = F.mse_loss(v_pred, v_tgt) / scale
        mask_late = (t.squeeze() > 0.7).float().view(b, 1, 1)
        u_hat = ut + (1 - t) * v_pred
        overlap = torch.relu(1.0 - torch.cdist(u_hat, u_hat)).mean()
        loss = loss_fm + self.cfg.lambda_overlap * overlap * mask_late.mean()
        return loss


class PackoFlowSampler:
    def __init__(self, model: PackoFlowS, cfg: FlowTrainConfig | None = None):
        self.model = model
        self.cfg = cfg or FlowTrainConfig()

    @torch.no_grad()
    def sample(
        self,
        n: int,
        batch: int = 1,
        q: float | None = None,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Mode A: from scratch t=0->1 with CFG."""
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
            v0 = self.model(u, t, n, torch.zeros_like(q_t), d_ref)
            v1 = self.model(u, t, n, q_t, d_ref)
            v = v0 + self.cfg.cfg_weight * (v1 - v0)
            u_euler = u + dt * v
            t2 = torch.full((batch,), float(t_grid[i + 1]), device=device)
            v0b = self.model(u_euler, t2, n, torch.zeros_like(q_t), d_ref)
            v1b = self.model(u_euler, t2, n, q_t, d_ref)
            vb = v0b + self.cfg.cfg_weight * (v1b - v0b)
            u = u + 0.5 * dt * (v + vb)
        rad = torch.linalg.norm(u, dim=-1, keepdim=True)
        u = torch.where(rad > 1, u / rad.clamp(min=1e-8), u)
        return u

    @torch.no_grad()
    def sample_partial(
        self,
        u_seed: torch.Tensor,
        n: int,
        t_start: float = 0.6,
        psi_threshold: float = 0.7,
        q: float | None = None,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Mode B: partial flow with per-node t_i (low psi_6 = more noise)."""
        from packoml.model.features import hexatic_order

        device = torch.device(device)
        batch = u_seed.shape[0]
        u0 = sample_prior_vogel(n, batch=batch, device=device, seed=1)
        u_seed_a = []
        for bi in range(batch):
            u_seed_a.append(
                torch.tensor(
                    ot_permutation(u0[bi].cpu().numpy(), u_seed[bi].cpu().numpy()),
                    device=device,
                )
            )
        u1 = torch.stack(u_seed_a, dim=0)
        psi = hexatic_order(u1, k=6)
        t_i = torch.full((batch, n), t_start, device=device)
        t_i = torch.where(psi < psi_threshold, torch.full_like(t_i, t_start * 0.75), t_i * 0.95 + 0.05)
        u = (1 - t_i.unsqueeze(-1)) * u0 + t_i.unsqueeze(-1) * u1
        q_t = torch.full((batch,), q or self.cfg.target_q, device=device)
        d_ref = reference_pair_distance(n)
        steps = max(8, self.cfg.ode_steps // 2)
        for si in range(steps):
            t_frac = t_start + (1 - t_start) * (si + 1) / steps
            t = torch.full((batch, n), t_frac, device=device)
            v0 = self.model(u, t.mean(dim=1), n, torch.zeros_like(q_t), d_ref, t_node=t)
            v1 = self.model(u, t.mean(dim=1), n, q_t, d_ref, t_node=t)
            v = v0 + self.cfg.cfg_weight * (v1 - v0)
            dt = (1 - t_start) / steps
            u = u + dt * v
        rad = torch.linalg.norm(u, dim=-1, keepdim=True)
        u = torch.where(rad > 1, u / rad.clamp(min=1e-8), u)
        return u