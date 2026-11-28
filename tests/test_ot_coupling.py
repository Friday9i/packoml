import numpy as np

from packoml.data.coupling import ot_permutation, o2_procrustes_align, vogel_spiral
from packoml.data.coupling import sinkhorn_ot_gpu
import torch


def test_ot_bijective():
    u0 = vogel_spiral(30, jitter=0.01)
    perm = np.random.default_rng(0).permutation(30)
    u1 = u0[perm] + np.random.normal(scale=0.02, size=u0.shape)
    u1p = ot_permutation(u0, u1)
    # should recover ordering up to noise
    # identity matching is poor when u1 is a permutation
    dist_before = np.linalg.norm(u0 - u1, axis=1).sum()
    dist_after = np.linalg.norm(u0 - u1p, axis=1).sum()
    assert dist_after < dist_before * 0.5


def test_procrustes_reduces_cost():
    u0 = vogel_spiral(25)
    u1 = u0 + 0.05
    u1a, _ = o2_procrustes_align(u0, u1)
    assert np.linalg.norm(u0 - u1a) <= np.linalg.norm(u0 - u1) + 1e-5


def test_sinkhorn_gpu_cpu_fallback():
    u0 = torch.tensor(vogel_spiral(20), dtype=torch.float32)
    u1 = torch.roll(u0, 3, dims=0)
    u1s = sinkhorn_ot_gpu(u0, u1)
    assert u1s.shape == u1.shape