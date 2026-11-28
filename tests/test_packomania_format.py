from pathlib import Path

import numpy as np
import pytest

from packoml.data.normalize import (
    cantrell_inverse_radius,
    list_cantrell_violations,
    radius_from_unit_disk,
    unit_disk_from_coords,
)
from packoml.data.packomania import parse_cci_file
from packoml.refiner.certify import certify_radius_f64, certify_radius_mpmath, effective_radius_from_coords


FIXTURE = Path(__file__).parent / "fixtures" / "cci10.txt"


def test_parse_cci10():
    rec = parse_cci_file(FIXTURE, n_expected=10)
    assert rec.n == 10
    assert rec.x.shape == (10, 2)
    assert abs(rec.r - rec.x[0, 0] * 0 - 0.142857142857) < 1e-9 or abs(rec.r - 0.142857142857) < 1e-6


def test_unit_disk_roundtrip():
    rec = parse_cci_file(FIXTURE)
    u = unit_disk_from_coords(rec.x, rec.r)
    r2 = radius_from_unit_disk(u)
    assert np.all(np.linalg.norm(u, axis=1) <= 1.0 + 1e-9)
    x2, r3 = __import__("packoml.data.normalize", fromlist=["coords_from_unit_disk"]).coords_from_unit_disk(u, r2)
    assert abs(r3 - r2) < 1e-12


def test_certify_formula():
    rec = parse_cci_file(FIXTURE)
    r_eff = effective_radius_from_coords(rec.x)
    cert = certify_radius_f64(rec.x, rec.r)
    assert r_eff <= rec.r + 1e-9
    assert cert["r_eff_coords"] == pytest.approx(r_eff, rel=0, abs=1e-15)


def test_mpmath_smoke():
    rec = parse_cci_file(FIXTURE)
    r_mp = certify_radius_mpmath(rec.x, dps=30)
    r_f = effective_radius_from_coords(rec.x)
    assert abs(r_mp - r_f) < 1e-12


def test_cantrell_listing():
    viol = list_cantrell_violations({10: cantrell_inverse_radius(10) + 1e-6})
    assert len(viol) == 1