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


def test_basin_editor_sample_edit_log_prob():
    m = build_basin_editor(max_step=0.05)
    u = torch.randn(2, 40, 2) * 0.3
    u2, mu, action = m.sample_edit(u, 40, 0.2, sigma=0.01)
    assert u2.shape == u.shape
    assert mu.shape == u.shape
    assert action.shape == u.shape
    lp = m.gaussian_log_prob(mu, action, sigma=0.01)
    assert lp.shape == (2,)
    assert torch.isfinite(lp).all()
    # REINFORCE path: loss must backprop into mu
    loss = -(lp.mean())
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
