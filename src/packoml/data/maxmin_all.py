"""Loader for Karl's maxmin-disk ``Best/All/<n>.npz`` store.

Format (verified 2026-11-28 on DESKTOP-HOAPU7Q):

* ``best`` ``(n, 2)`` float64 — incumbent centers in the unit container
* ``packo`` ``(n, 2)`` float64 — Packomania centers (same frame)
* ``bassins`` ``(k, n, 2)`` — multi-quality local optima
* ``d`` ``(k,)`` — ``geom.min_dist`` of each bassin (pairwise min distance,
  **not** Packomania radius). Radius ``r = d / (2 + d)``.
* ``meta`` — JSON string (nbassins, stems, families, …)

``geom.py`` measures ``d``; the asymptotic **theoretical** ``d_min`` / upper
envelope live in maxmin-disk ``packomania_ref.eval_dmin`` / ``eval_dmax``.
We mirror those coefficients here so PackoML does not import maxmin-disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from packoml.data.normalize import (
    project_to_closed_unit_disk,
    quality_score,
    unit_disk_from_coords,
)

# Asymptotic fit from maxmin-disk packomania_ref (2026-11)
_EVAL_DMIN_C, _EVAL_DMIN_A, _EVAL_DMIN_B = 1.901310, 0.26398, 1.66708
_EVAL_DMAX_C, _EVAL_DMAX_A, _EVAL_DMAX_B = 1.90285034, 0.60830833, 3.69637681

DEFAULT_ALL_CANDIDATES = (
    Path(r"C:\Users\karld\maxmin-disk\Best\All"),
    Path(r"P:\maxmin-disk\Best\All"),
)


def resolve_all_dir(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if p.is_dir():
            return p
        raise FileNotFoundError(f"Best/All dir not found: {p}")
    for c in DEFAULT_ALL_CANDIDATES:
        if c.is_dir():
            return c
    raise FileNotFoundError(
        "Best/All not found; tried "
        + ", ".join(str(c) for c in DEFAULT_ALL_CANDIDATES)
    )


def eval_dmin(n: int) -> float:
    """Theoretical mid-cloud ``d_min(n)`` asymptotic (packomania_ref.eval_dmin)."""
    t = 1.0 / np.sqrt(float(n))
    return float(t * (_EVAL_DMIN_C + _EVAL_DMIN_A * t + _EVAL_DMIN_B * t * t))


def eval_dmax(n: int) -> float:
    """Theoretical upper envelope above Packo+nous records (eval_dmax)."""
    t = 1.0 / np.sqrt(float(n))
    return float(t * (_EVAL_DMAX_C + _EVAL_DMAX_A * t + _EVAL_DMAX_B * t * t))


def radius_from_d(d: float) -> float:
    """Packomania circle radius in unit container: ``r = d / (2 + d)``."""
    d = float(d)
    if d <= 0:
        return 0.0
    return d / (2.0 + d)


def quality_from_d(n: int, d: float, g0: float = 5e-3) -> float:
    """
    CFG quality in [0, 5] from gap of ``d`` to theoretical upper envelope.

    ``g = (eval_dmax(n) - d) / eval_dmax(n)``; high ``d`` → high ``q``.
    Falls back to Cantrell radius quality if ``d`` is non-finite.
    """
    if not np.isfinite(d) or d <= 0:
        return 0.0
    d_star = eval_dmax(n)
    g = (d_star - float(d)) / d_star
    inner = max(g + g0, 1e-5)
    q = -np.log10(inner)
    return float(np.clip(q, 0.0, 5.0))


def centers_to_unit_disk(x: np.ndarray, d: float) -> tuple[np.ndarray, float]:
    """Unit-container centers + min-dist → PackoML unit-disk ``u`` and radius ``r``."""
    x = np.asarray(x, dtype=np.float64)
    r = radius_from_d(d)
    if not (0.0 < r < 1.0):
        # degenerate — soft-project and re-estimate from geometry
        x = project_to_closed_unit_disk(x)
        from packoml.data.normalize import min_pairwise_distance

        d = min(min_pairwise_distance(x), float(1.0 - np.max(np.linalg.norm(x, axis=1))))
        r = radius_from_d(d)
    u = unit_disk_from_coords(x, r)
    u = project_to_closed_unit_disk(u)
    return u.astype(np.float32), float(r)


def _pairwise_min_dist(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return float("inf")
    dmin = float("inf")
    for i in range(n - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return dmin


def load_npz_n(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    best = np.asarray(z["best"], dtype=np.float64)
    packo = np.asarray(z["packo"], dtype=np.float64) if "packo" in z.files else None
    bassins = np.asarray(z["bassins"], dtype=np.float64) if "bassins" in z.files else None
    d_arr = np.asarray(z["d"], dtype=np.float64) if "d" in z.files else None
    meta_raw = z["meta"].item() if "meta" in z.files else "{}"
    try:
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else {}
    except json.JSONDecodeError:
        meta = {"raw": str(meta_raw)[:200]}
    n = int(best.shape[0])
    return {
        "n": n,
        "best": best,
        "packo": packo,
        "bassins": bassins,
        "d": d_arr,
        "meta": meta,
        "path": str(path),
    }


def records_from_all(
    n_min: int,
    n_max: int,
    *,
    all_dir: Path | str | None = None,
    include_bassins: bool = True,
    include_best: bool = True,
    include_packo: bool = True,
    max_bassins_per_n: int | None = None,
    stride: int = 1,
) -> list[dict]:
    """
    Build PackoFlow training records from ``Best/All``.

    Each record: ``{n, u, r, d, q, g, source}`` with ``u`` in PackoML unit-disk.
    Quality ``q`` uses theoretical ``eval_dmax`` gap (and is comparable to CFG).
    """
    root = resolve_all_dir(all_dir)
    records: list[dict] = []
    for n in range(n_min, n_max + 1, stride):
        path = root / f"{n}.npz"
        if not path.exists():
            continue
        blob = load_npz_n(path)
        d_th = eval_dmax(n)
        d_mid = eval_dmin(n)

        def _add(x: np.ndarray, d: float, source: str) -> None:
            if not np.isfinite(d) or d <= 0:
                d = _pairwise_min_dist(x)
            if not np.isfinite(d) or d <= 0:
                return
            try:
                u, r = centers_to_unit_disk(x, d)
            except Exception:
                return
            q = quality_from_d(n, d)
            # also keep Cantrell-style q as secondary check
            q_c = quality_score(r, n)
            g = (d_th - d) / d_th
            records.append(
                {
                    "n": n,
                    "u": u,
                    "r": r,
                    "d": float(d),
                    "q": float(q),
                    "q_cantrell": float(q_c),
                    "g": float(g),
                    "d_eval_dmin": d_mid,
                    "d_eval_dmax": d_th,
                    "source": source,
                }
            )

        if include_best:
            d_best = float(blob["meta"].get("best_d", _pairwise_min_dist(blob["best"])))
            _add(blob["best"], d_best, "best")
        if include_packo and blob["packo"] is not None:
            d_p = _pairwise_min_dist(blob["packo"])
            _add(blob["packo"], d_p, "packo")
        if include_bassins and blob["bassins"] is not None and blob["d"] is not None:
            k = blob["bassins"].shape[0]
            order = np.argsort(-blob["d"])  # best d first
            if max_bassins_per_n is not None:
                order = order[: max_bassins_per_n]
            for i in order:
                _add(blob["bassins"][int(i)], float(blob["d"][int(i)]), "bassin")
    return records


def summarize_all(n_min: int, n_max: int, all_dir: Path | str | None = None) -> dict:
    root = resolve_all_dir(all_dir)
    ns, counts = [], []
    for n in range(n_min, n_max + 1):
        p = root / f"{n}.npz"
        if not p.exists():
            continue
        z = np.load(p, allow_pickle=True)
        k = int(z["bassins"].shape[0]) if "bassins" in z.files else 0
        ns.append(n)
        counts.append(k)
    return {
        "all_dir": str(root),
        "n_files": len(ns),
        "n_min": min(ns) if ns else None,
        "n_max": max(ns) if ns else None,
        "bassins_total": int(sum(counts)),
        "bassins_mean": float(np.mean(counts)) if counts else 0.0,
        "bassins_min": int(min(counts)) if counts else 0,
        "bassins_max": int(max(counts)) if counts else 0,
    }
