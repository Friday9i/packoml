"""PackoFlow-M param count, radial rings, large-N forward without O(N^2) gather blowups."""

from __future__ import annotations

import torch

from packoml.data.coupling import sample_prior_vogel
from packoml.data.normalize import reference_pair_distance
from packoml.model.equivariant_gt import PackoFlowM, PackoFlowS, build_packoflow, gather_neighbors
from packoml.model.features import radial_ring_pool
from packoml.refiner.neighbors import (
    batched_cell_forces_soft_sphere,
    choose_neighbor_mode,
    estimate_force_memory_bytes,
)


def test_packoflow_m_param_count_near_6_4m():
    model = PackoFlowM()
    n = model.count_parameters()
    # Plan target ~6.4M; allow ±15% for implementation details
    assert 5.4e6 <= n <= 7.4e6, f"PackoFlow-M params {n/1e6:.2f}M outside ~6.4M band"
    assert model.name == "PackoFlow-M"
    assert model.n_layers == 10
    assert model.n_rings == 8


def test_packoflow_s_still_near_2_8m():
    model = PackoFlowS()
    n = model.count_parameters()
    assert 2.0e6 <= n <= 3.6e6, f"PackoFlow-S params {n/1e6:.2f}M outside ~2.8M band"


def test_build_packoflow_profiles():
    assert build_packoflow("small").name == "PackoFlow-S"
    assert build_packoflow("medium").name == "PackoFlow-M"
    assert build_packoflow("M").n_layers == 10


def test_radial_ring_pool_shape():
    b, n, c = 2, 40, 16
    h = torch.randn(b, n, c)
    u = sample_prior_vogel(n, batch=b, seed=0)
    rings = radial_ring_pool(h, u, n_rings=8)
    assert rings.shape == (b, 8, c)


def test_gather_neighbors_memory_safe_matches_expand():
    torch.manual_seed(0)
    b, n, k, d = 2, 30, 5, 8
    t = torch.randn(b, n, d)
    edges = torch.randint(0, n, (b, n, k))
    got = gather_neighbors(t, edges)
    # Reference expand-gather
    flat = t.reshape(b, n, -1)
    expanded = flat.unsqueeze(1).expand(b, n, n, d)
    ref = torch.gather(expanded, 2, edges.unsqueeze(-1).expand(b, n, k, d))
    assert torch.allclose(got, ref)


def test_large_n_forward_cpu_smoke():
    """Forward at N=256 with tiny model — exercises kNN + memory-safe gather path."""
    torch.manual_seed(0)
    model = PackoFlowM(c_s=32, c_v=8, n_layers=2, n_heads=2, k=8, cond_dim=32, edge_dim=8, time_dim=16)
    model.eval()
    n = 256
    u = sample_prior_vogel(n, batch=1, seed=0)
    t = torch.tensor([0.4])
    t_node = torch.linspace(0.35, 0.9, n).unsqueeze(0)
    q = torch.tensor([3.0])
    with torch.no_grad():
        v = model(u, t, n, q, reference_pair_distance(n), t_node=t_node)
    assert v.shape == (1, n, 2)
    assert torch.isfinite(v).all()


def test_memory_estimate_cell_beats_dense_at_large_n():
    n = 1000
    dense = estimate_force_memory_bytes(8, n, "dense")
    cell = estimate_force_memory_bytes(8, n, "cell")
    assert choose_neighbor_mode(n) == "cell"
    assert cell < dense
    # Dense B=8 N=1000 float32 diffs ~ 64 MB+; cell list far smaller
    assert dense > 50_000_000
    assert cell < 10_000_000


def test_cell_forces_large_n_path():
    torch.manual_seed(0)
    n = 120
    # Random packing-like points in disk
    ang = torch.rand(1, n) * 6.28
    rad = torch.sqrt(torch.rand(1, n)) * 0.9
    x = torch.stack([rad * torch.cos(ang), rad * torch.sin(ang)], dim=-1)
    r = torch.tensor([0.04])
    f = batched_cell_forces_soft_sphere(x, r, max_neighbors=24)
    assert f.shape == (1, n, 2)
    assert torch.isfinite(f).all()
