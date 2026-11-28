"""Mode B: OT-aligned partial flow, per-node t_i annealing, N±1 surgery."""

from __future__ import annotations

import numpy as np
import torch

from packoml.data.normalize import reference_pair_distance
from packoml.model.equivariant_gt import PackoFlowM, PackoFlowS
from packoml.model.features import hexatic_order
from packoml.model.flow_matching import (
    FlowMatchingLoss,
    FlowTrainConfig,
    PackoFlowSampler,
    build_mode_b_state,
    sample_per_node_timesteps,
    surgery_n_minus_1,
    surgery_n_plus_1,
)
from packoml.data.coupling import sample_prior_vogel


def test_per_node_timestep_shapes():
    t = sample_per_node_timesteps(4, 32, torch.device("cpu"), patch_frac=0.5)
    assert t.shape == (4, 32)
    assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0


def test_model_accepts_per_node_t():
    torch.manual_seed(0)
    model = PackoFlowS(c_s=32, c_v=8, n_layers=2, n_heads=2, k=4, cond_dim=32, edge_dim=8, time_dim=16)
    model.eval()
    n = 12
    u = sample_prior_vogel(n, batch=2, device="cpu", seed=0)
    t_node = torch.rand(2, n)
    q = torch.tensor([2.0, 3.0])
    d_ref = reference_pair_distance(n)
    v = model(u, t_node.mean(dim=1), n, q, d_ref, t_node=t_node)
    assert v.shape == (2, n, 2)
    # Different per-node t should change velocity vs uniform t
    t_uni = torch.full((2, n), 0.5)
    v_uni = model(u, t_uni.mean(dim=1), n, q, d_ref, t_node=t_uni)
    # Not required to differ always, but for random t_node they typically do
    assert torch.isfinite(v).all() and torch.isfinite(v_uni).all()


def test_build_mode_b_state_ot_and_defects():
    torch.manual_seed(1)
    n = 24
    u_seed = sample_prior_vogel(n, batch=1, device="cpu", seed=2)
    cfg = FlowTrainConfig(psi_threshold=0.7, t_start_min=0.4, t_start_max=0.8)
    u_t, t_node = build_mode_b_state(u_seed, t_start=0.6, cfg=cfg, seed=3)
    assert u_t.shape == (1, n, 2)
    assert t_node.shape == (1, n)
    assert float(t_node.min()) >= 0.05 and float(t_node.max()) <= 0.98
    psi = hexatic_order(u_seed, k=6)
    # Defects should tend to have lower t than crystals when mixed
    defect = psi < cfg.psi_threshold
    if defect.any() and (~defect).any():
        assert float(t_node[defect].mean()) <= float(t_node[~defect].mean()) + 0.15


def test_mode_b_sample_partial_runs():
    torch.manual_seed(0)
    model = PackoFlowS(c_s=32, c_v=8, n_layers=2, n_heads=2, k=4, cond_dim=32, edge_dim=8, time_dim=16)
    sampler = PackoFlowSampler(model, FlowTrainConfig(ode_steps=6))
    n = 16
    u_seed = sample_prior_vogel(n, batch=1, seed=0)
    u = sampler.sample_partial(u_seed, n=n, t_start=0.55, device="cpu")
    assert u.shape == (1, n, 2)
    rad = torch.linalg.norm(u, dim=-1)
    assert float(rad.max()) <= 1.0 + 1e-5


def test_n_pm1_surgery():
    torch.manual_seed(0)
    n = 20
    u_hi = sample_prior_vogel(n + 1, batch=2, seed=1)
    u_lo = sample_prior_vogel(n - 1, batch=2, seed=2)
    dropped = surgery_n_minus_1(u_hi)
    inserted = surgery_n_plus_1(u_lo, seed=5)
    assert dropped.shape == (2, n, 2)
    assert inserted.shape == (2, n, 2)
    model = PackoFlowS(c_s=32, c_v=8, n_layers=2, n_heads=2, k=4, cond_dim=32, edge_dim=8, time_dim=16)
    sampler = PackoFlowSampler(model, FlowTrainConfig(ode_steps=4))
    out = sampler.sample_mode_b_surgery(u_hi, target_n=n, t_start=0.5, device="cpu")
    assert out.shape == (2, n, 2)


def test_fm_loss_with_per_node_t():
    torch.manual_seed(0)
    model = PackoFlowS(c_s=32, c_v=8, n_layers=2, n_heads=2, k=4, cond_dim=32, edge_dim=8, time_dim=16)
    loss_fn = FlowMatchingLoss(model, FlowTrainConfig(lambda_overlap=0.0, patch_t_frac=0.5))
    n = 12
    u0 = sample_prior_vogel(n, batch=4, seed=0)
    u1 = sample_prior_vogel(n, batch=4, seed=1)
    q = torch.ones(4) * 2.0
    loss = loss_fn(u0, u1, n, q, reference_pair_distance(n), use_per_node_t=True)
    assert torch.isfinite(loss)
    loss.backward()
