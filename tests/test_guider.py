"""Smoke tests for refiner guider score + force hook."""

from __future__ import annotations

import numpy as np
import torch

from packoml.model.guider import GuiderMLP, make_guider_force, ranking_loss
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1


def test_guider_score_shape_and_ranking_loss():
    m = GuiderMLP(hidden=16)
    x = torch.randn(2, 12, 2) * 0.3
    s = m.score(x)
    assert s.shape == (2,)
    loss = ranking_loss(s[:1], s[1:])
    assert loss.ndim == 0
    loss.backward()


def test_guider_force_runs_in_fire():
    m = GuiderMLP(hidden=16)
    force = make_guider_force(m, lam=0.01)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20, 2)) * 0.25
    cfg = RefineConfig(device="cpu", steps_per_phase=2, n_phases=2)
    x1, r1 = refine_batch_stage1(x, 20, cfg=cfg, extra_force_fn=force, guider_every=1)
    assert x1.shape == (20, 2)
    assert np.isfinite(r1)
