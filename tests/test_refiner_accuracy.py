import numpy as np
import torch

from packoml.data.packomania import parse_cci_file
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.neighbors import CellList2D, cell_forces_soft_sphere, dense_forces_soft_sphere, choose_neighbor_mode
from packoml.refiner.polish_f64 import polish_stage2
from packoml.refiner.certify import effective_radius_from_coords

FIXTURE = __import__("pathlib").Path(__file__).parent / "fixtures" / "cci10.txt"


def test_dense_vs_cell_forces():
    rec = parse_cci_file(FIXTURE)
    x = torch.tensor(rec.x, dtype=torch.float32).unsqueeze(0)
    r = torch.tensor([rec.r], dtype=torch.float32)
    fd = dense_forces_soft_sphere(x, r)
    cell = CellList2D()
    fc = cell_forces_soft_sphere(x, r, cell)
    assert (fd - fc).abs().max() < 5e-2


def test_refine_improves_or_maintains():
    rec = parse_cci_file(FIXTURE)
    x0 = rec.x + np.random.normal(scale=1e-3, size=rec.x.shape)
    cfg = RefineConfig(device="cpu", steps_per_phase=20, n_phases=4)
    x1, r1 = refine_batch_stage1(x0, rec.n, cfg=cfg)
    r0 = effective_radius_from_coords(x0)
    assert r1 >= r0 - 1e-4


def test_polish_f64():
    rec = parse_cci_file(FIXTURE)
    x2, r2 = polish_stage2(rec.x, rec.r)
    assert r2 >= effective_radius_from_coords(rec.x) - 1e-12


def test_neighbor_mode_threshold():
    assert choose_neighbor_mode(200) == "dense"
    assert choose_neighbor_mode(400) == "cell"