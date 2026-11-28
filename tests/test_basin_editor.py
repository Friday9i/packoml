import torch
from packoml.model.basin_editor import build_basin_editor

def test_basin_editor_forward_shape_and_cap():
    m = build_basin_editor(max_step=0.05)
    u = torch.randn(2, 40, 2) * 0.3
    d_ref = 0.2
    du = m(u, 40, d_ref)
    assert du.shape == u.shape
    assert torch.isfinite(du).all()
    assert float(du.norm(dim=-1).max()) <= 0.05 + 1e-5
