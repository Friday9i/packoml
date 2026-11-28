import math

import numpy as np
import torch

from packoml.data.normalize import reference_pair_distance
from packoml.model.equivariant_gt import PackoFlowS


def _rand_rotation() -> np.ndarray:
    th = np.random.uniform(0, 2 * math.pi)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _rand_reflection() -> np.ndarray:
    th = np.random.uniform(0, 2 * math.pi)
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, s], [s, -c]], dtype=np.float64)


def test_o2_equivariance():
    torch.manual_seed(0)
    model = PackoFlowS(c_s=64, c_v=16, n_layers=2, n_heads=2, k=8, cond_dim=48, edge_dim=16, time_dim=32)
    model.eval()
    n = 20
    u = torch.randn(1, n, 2) * 0.4
    u = u / (torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-8) * 1.1)
    t = torch.tensor([0.5])
    q = torch.tensor([3.0])
    d_ref = reference_pair_distance(n)
    v = model(u, t, n, q, d_ref)
    for gen in (_rand_rotation, _rand_reflection):
        qm = torch.tensor(gen(), dtype=torch.float32)
        u2 = u @ qm.T
        v2 = model(u2, t, n, q, d_ref)
        v_expected = v @ qm.T
        err = (v2 - v_expected).abs().max().item()
        assert err < 1e-4, f"O(2) equivariance error {err}"


def test_sn_equivariance():
    torch.manual_seed(1)
    model = PackoFlowS(c_s=64, c_v=16, n_layers=2, n_heads=2, k=8, cond_dim=48, edge_dim=16, time_dim=32)
    model.eval()
    n = 16
    u = torch.randn(1, n, 2) * 0.3
    u = u / (torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-8) * 1.2)
    perm = torch.randperm(n)
    t = torch.tensor([0.3])
    q = torch.tensor([2.0])
    d_ref = reference_pair_distance(n)
    v = model(u, t, n, q, d_ref)
    v_p = model(u[:, perm], t, n, q, d_ref)
    inv = torch.argsort(perm)
    err = (v_p[:, inv] - v).abs().max().item()
    assert err < 1e-4, f"S_N equivariance error {err}"


def test_o2_equivariance_with_per_node_t():
    torch.manual_seed(2)
    model = PackoFlowS(c_s=48, c_v=12, n_layers=2, n_heads=2, k=6, cond_dim=32, edge_dim=12, time_dim=24)
    model.eval()
    n = 14
    u = torch.randn(1, n, 2) * 0.35
    u = u / (torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-8) * 1.15)
    t_node = torch.linspace(0.3, 0.8, n).unsqueeze(0)
    q = torch.tensor([2.5])
    d_ref = reference_pair_distance(n)
    v = model(u, t_node.mean(1), n, q, d_ref, t_node=t_node)
    qm = torch.tensor(_rand_rotation(), dtype=torch.float32)
    v2 = model(u @ qm.T, t_node.mean(1), n, q, d_ref, t_node=t_node)
    err = (v2 - v @ qm.T).abs().max().item()
    assert err < 1e-4, f"O(2)+t_i equivariance error {err}"