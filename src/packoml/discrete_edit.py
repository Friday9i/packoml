"""Heuristic discrete packing edits (v0): flips, void/rattler N±1, local swaps.

Policy: enumerate top-k candidates by void clearance / low |ψ₆| / long diagonal,
apply op, then polish with ``basin_edit_polish``. No trained NN required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy.spatial import Delaunay, cKDTree


@dataclass(frozen=True)
class DiscreteCandidate:
    """One discrete edit proposal."""

    op: str
    x: np.ndarray
    n: int
    score: float  # higher = try first
    meta: dict


def _project_disk(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).copy()
    rad = np.linalg.norm(x, axis=1)
    over = rad > 1.0 - eps
    if np.any(over):
        x[over] = x[over] / rad[over, None] * (1.0 - eps)
    return x


def _min_dist(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return float("inf")
    dmin = float("inf")
    for i in range(n - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return float(dmin)


def _psi6_numpy(x: np.ndarray, k: int = 6) -> np.ndarray:
    """Per-node |ψ₆| via k-NN angles (numpy)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return np.ones(n, dtype=np.float64)
    k_eff = min(k, n - 1)
    tree = cKDTree(x)
    _, idx = tree.query(x, k=k_eff + 1)
    nbr = idx[:, 1:]
    psi = np.zeros(n, dtype=np.float64)
    for i in range(n):
        diff = x[nbr[i]] - x[i]
        theta = np.arctan2(diff[:, 1], diff[:, 0])
        phase = np.exp(1j * 6.0 * theta)
        psi[i] = float(np.abs(phase.mean()))
    return psi


def _segments_cross(a, b, c, d) -> bool:
    def cross(u, v):
        return float(u[0] * v[1] - u[1] * v[0])

    ab, ac, ad = b - a, c - a, d - a
    cd, ca, cb = d - c, a - c, b - c
    d1, d2 = cross(ab, ac), cross(ab, ad)
    d3, d4 = cross(cd, ca), cross(cd, cb)
    if d1 * d2 >= 0 or d3 * d4 >= 0:
        return False
    return True


def _pull_together(y: np.ndarray, i: int, j: int, step: float) -> None:
    mid = 0.5 * (y[i] + y[j])
    for idx in (i, j):
        v = mid - y[idx]
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-12:
            y[idx] = y[idx] + step * v / nrm


def _contact_pairs(x: np.ndarray, d: float) -> list[tuple[int, int]]:
    thr = float(d) * (1.0 + 1e-3)
    tree = cKDTree(x)
    raw = list(tree.query_pairs(thr))
    out: list[tuple[int, int]] = []
    thr2 = thr * thr
    for i, j in raw:
        diff = x[i] - x[j]
        if float(diff @ diff) < thr2:
            a, b = (i, j) if i < j else (j, i)
            out.append((a, b))
    out.sort()
    return out


def iter_flip_candidates(x: np.ndarray, top_k: int = 8) -> Iterator[DiscreteCandidate]:
    """Delaunay long-diagonal + contact 4-cycle / crossing flips."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 4:
        return
    d0 = _min_dist(x)
    if not np.isfinite(d0) or d0 <= 0:
        return
    step = 0.12 * d0
    scored: list[DiscreteCandidate] = []

    # --- Delaunay near-square quads: shorten the longer diagonal ---
    try:
        tri = Delaunay(x)
    except Exception:
        tri = None
    if tri is not None:
        # Build undirected edge -> opposite vertices map from simplices
        edge_opp: dict[tuple[int, int], list[int]] = {}
        for a, b, c in tri.simplices:
            for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
                e = (u, v) if u < v else (v, u)
                edge_opp.setdefault(e, []).append(int(w))
        for (i, j), opps in edge_opp.items():
            if len(opps) < 2:
                continue
            p, q = opps[0], opps[1]
            if len({i, j, p, q}) < 4:
                continue
            # Current Delaunay edge is i-j; alternate diagonal is p-q
            dij = float(np.linalg.norm(x[i] - x[j]))
            dpq = float(np.linalg.norm(x[p] - x[q]))
            # Prefer flipping when i-j is the longer diagonal (near-square)
            if dij < dpq * 0.98:
                continue
            y = x.copy()
            _pull_together(y, p, q, step)
            score = dij - dpq  # longer surplus
            scored.append(
                DiscreteCandidate(
                    op="flip_delaunay",
                    x=_project_disk(y),
                    n=n,
                    score=float(score),
                    meta={"edge": (i, j), "alt": (p, q), "dij": dij, "dpq": dpq},
                )
            )

    # --- Contact-graph 4-cycles (maxmin-disk style) ---
    pairs = _contact_pairs(x, d0)
    adj = [set() for _ in range(n)]
    for a, b in pairs:
        adj[a].add(b)
        adj[b].add(a)
    seen_cycles: set[tuple[int, ...]] = set()
    for a in range(n):
        for b in adj[a]:
            if b <= a:
                continue
            for c in adj[b]:
                if c == a or c <= a:
                    continue
                for e in adj[c]:
                    if e in (a, b) or e <= a:
                        continue
                    if a not in adj[e]:
                        continue
                    key = tuple(sorted((a, b, c, e)))
                    if key in seen_cycles:
                        continue
                    seen_cycles.add(key)
                    y = x.copy()
                    ac = c in adj[a]
                    be = e in adj[b]
                    dac = float(np.linalg.norm(x[a] - x[c]))
                    dbe = float(np.linalg.norm(x[b] - x[e]))
                    if ac and not be:
                        _pull_together(y, b, e, step)
                        score = dbe
                    elif be and not ac:
                        _pull_together(y, a, c, step)
                        score = dac
                    else:
                        if dac >= dbe:
                            _pull_together(y, a, c, step)
                            score = dac - dbe
                        else:
                            _pull_together(y, b, e, step)
                            score = dbe - dac
                    scored.append(
                        DiscreteCandidate(
                            op="flip_contact",
                            x=_project_disk(y),
                            n=n,
                            score=float(score),
                            meta={"cycle": (a, b, c, e)},
                        )
                    )

    # Crossing near-pairs (cap enumeration)
    max_cross = min(len(pairs), 80)
    for p in range(max_cross):
        i, j = pairs[p]
        for q in range(p + 1, max_cross):
            k, l = pairs[q]
            if len({i, j, k, l}) < 4:
                continue
            if not _segments_cross(x[i], x[j], x[k], x[l]):
                continue
            y = x.copy()
            d_ik = float(np.linalg.norm(x[i] - x[k]))
            d_jl = float(np.linalg.norm(x[j] - x[l]))
            d_il = float(np.linalg.norm(x[i] - x[l]))
            d_jk = float(np.linalg.norm(x[j] - x[k]))
            if d_ik + d_jl <= d_il + d_jk:
                _pull_together(y, i, k, step)
                _pull_together(y, j, l, step)
                score = (d_il + d_jk) - (d_ik + d_jl)
            else:
                _pull_together(y, i, l, step)
                _pull_together(y, j, k, step)
                score = (d_ik + d_jl) - (d_il + d_jk)
            scored.append(
                DiscreteCandidate(
                    op="flip_cross",
                    x=_project_disk(y),
                    n=n,
                    score=float(score),
                    meta={"pairs": ((i, j), (k, l))},
                )
            )

    scored.sort(key=lambda c: c.score, reverse=True)
    for c in scored[:top_k]:
        yield c


def _void_sites(x: np.ndarray, k: int = 8, n_probe: int = 2000) -> list[tuple[np.ndarray, float]]:
    """Top-k void sites by clearance to points and wall (Delaunay circum + probes)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    cands: list[np.ndarray] = []
    try:
        tri = Delaunay(x)
        for a, b, c in tri.simplices:
            A, B, C = x[a], x[b], x[c]
            # circumcenter
            D = 2.0 * (
                A[0] * (B[1] - C[1]) + B[0] * (C[1] - A[1]) + C[0] * (A[1] - B[1])
            )
            if abs(D) < 1e-14:
                continue
            ux = (
                (A[0] ** 2 + A[1] ** 2) * (B[1] - C[1])
                + (B[0] ** 2 + B[1] ** 2) * (C[1] - A[1])
                + (C[0] ** 2 + C[1] ** 2) * (A[1] - B[1])
            ) / D
            uy = (
                (A[0] ** 2 + A[1] ** 2) * (C[0] - B[0])
                + (B[0] ** 2 + B[1] ** 2) * (A[0] - C[0])
                + (C[0] ** 2 + C[1] ** 2) * (B[0] - A[0])
            ) / D
            cands.append(np.array([ux, uy], dtype=np.float64))
    except Exception:
        pass
    rng = np.random.default_rng(0)
    r = np.sqrt(rng.random(n_probe))
    a = rng.uniform(0.0, 2.0 * np.pi, n_probe)
    probes = np.column_stack([r * np.cos(a), r * np.sin(a)])
    cands.extend(list(probes))
    if not cands:
        return []
    P = np.vstack(cands)
    # keep inside disk
    rad = np.linalg.norm(P, axis=1)
    P = P[rad < 0.98]
    if P.size == 0:
        return []
    tree = cKDTree(x)
    clear_pts = tree.query(P, k=1)[0]
    clear_wall = 1.0 - np.linalg.norm(P, axis=1)
    clear = np.minimum(clear_pts, clear_wall)
    order = np.argsort(-clear)
    d0 = _min_dist(x)
    sep = 0.5 * d0 if np.isfinite(d0) else 0.05
    keep: list[tuple[np.ndarray, float]] = []
    for idx in order:
        if len(keep) >= k:
            break
        pt = P[int(idx)]
        if any(float(np.linalg.norm(pt - q)) < sep for q, _ in keep):
            continue
        keep.append((pt.copy(), float(clear[int(idx)])))
    return keep


def iter_void_insert_candidates(x: np.ndarray, top_k: int = 4) -> Iterator[DiscreteCandidate]:
    """Insert a circle at a large void → N+1."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    for pt, clear in _void_sites(x, k=top_k):
        y = np.vstack([x, pt.reshape(1, 2)])
        yield DiscreteCandidate(
            op="void_insert",
            x=_project_disk(y),
            n=n + 1,
            score=float(clear),
            meta={"site": pt.tolist(), "clear": clear},
        )


def iter_rattler_remove_candidates(x: np.ndarray, top_k: int = 4) -> Iterator[DiscreteCandidate]:
    """Remove lowest-|ψ₆| / least-constrained points → N−1."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return
    psi = _psi6_numpy(x)
    tree = cKDTree(x)
    dd, _ = tree.query(x, k=2)
    nn_gap = dd[:, 1]
    # Score: prefer low ψ6 and large nearest-neighbor gap (rattlers)
    score = (1.0 - psi) + 0.5 * (nn_gap / (nn_gap.max() + 1e-12))
    order = np.argsort(-score)
    for idx in order[:top_k]:
        i = int(idx)
        y = np.delete(x, i, axis=0)
        yield DiscreteCandidate(
            op="rattler_remove",
            x=_project_disk(y),
            n=n - 1,
            score=float(score[i]),
            meta={"drop": i, "psi6": float(psi[i]), "nn_gap": float(nn_gap[i])},
        )


def iter_relocate_candidates(x: np.ndarray, top_k: int = 4) -> Iterator[DiscreteCandidate]:
    """Same-N: drop a rattler and re-insert at a large void."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return
    removes = list(iter_rattler_remove_candidates(x, top_k=max(2, top_k // 2 + 1)))
    voids = _void_sites(x, k=max(2, top_k // 2 + 1))
    scored: list[DiscreteCandidate] = []
    for rem in removes:
        drop = int(rem.meta["drop"])
        for pt, clear in voids:
            # skip void too close to the dropped site's original neighborhood
            y = rem.x.copy()
            # rem.x is already N-1; append void
            y2 = np.vstack([y, pt.reshape(1, 2)])
            scored.append(
                DiscreteCandidate(
                    op="relocate",
                    x=_project_disk(y2),
                    n=n,
                    score=float(rem.score + clear),
                    meta={"drop": drop, "site": pt.tolist(), "clear": clear},
                )
            )
    scored.sort(key=lambda c: c.score, reverse=True)
    for c in scored[:top_k]:
        yield c


def iter_local_swap_candidates(x: np.ndarray, top_k: int = 6) -> Iterator[DiscreteCandidate]:
    """Exchange two nearby centers among low-|ψ₆| sites."""
    if top_k <= 0:
        return
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 4:
        return
    psi = _psi6_numpy(x)
    # candidate sites: lowest ψ6
    low = np.argsort(psi)[: max(6, min(n, 12))]
    d0 = _min_dist(x)
    thr = 2.5 * d0 if np.isfinite(d0) else 0.3
    scored: list[DiscreteCandidate] = []
    for a_i in range(len(low)):
        i = int(low[a_i])
        for a_j in range(a_i + 1, len(low)):
            j = int(low[a_j])
            dist = float(np.linalg.norm(x[i] - x[j]))
            if dist > thr or dist < 1e-12:
                continue
            y = x.copy()
            y[i], y[j] = x[j].copy(), x[i].copy()
            # Prefer swapping when ψ6 mismatch is large
            score = abs(float(psi[i] - psi[j])) + (1.0 - 0.5 * (psi[i] + psi[j]))
            scored.append(
                DiscreteCandidate(
                    op="local_swap",
                    x=_project_disk(y),
                    n=n,
                    score=float(score),
                    meta={"i": i, "j": j, "psi_i": float(psi[i]), "psi_j": float(psi[j])},
                )
            )
    scored.sort(key=lambda c: c.score, reverse=True)
    for c in scored[:top_k]:
        yield c


def enumerate_candidates(
    x: np.ndarray,
    *,
    top_flip: int = 6,
    top_void: int = 3,
    top_remove: int = 3,
    top_relocate: int = 4,
    top_swap: int = 4,
    include_n_pm1: bool = True,
) -> list[DiscreteCandidate]:
    """Collect and globally re-rank discrete candidates for one parent."""
    x = np.asarray(x, dtype=np.float64)
    out: list[DiscreteCandidate] = []
    out.extend(iter_flip_candidates(x, top_k=top_flip))
    out.extend(iter_local_swap_candidates(x, top_k=top_swap))
    out.extend(iter_relocate_candidates(x, top_k=top_relocate))
    if include_n_pm1:
        out.extend(iter_void_insert_candidates(x, top_k=top_void))
        out.extend(iter_rattler_remove_candidates(x, top_k=top_remove))
    # Same-N first for fair Δd, then N±1; within group by score
    out.sort(key=lambda c: (0 if c.n == x.shape[0] else 1, -c.score))
    return out


def edit_rms(parent: np.ndarray, edit: np.ndarray) -> float:
    """RMS displacement; N±1 → inf (always material)."""
    p = np.asarray(parent, dtype=np.float64)
    e = np.asarray(edit, dtype=np.float64)
    if p.shape != e.shape:
        return float("inf")
    return float(np.sqrt(((e - p) ** 2).mean()))


def pick_best_after_polish(
    parent: np.ndarray,
    n: int,
    candidates: list[DiscreteCandidate],
    polish_fn,
    *,
    max_try: int = 6,
    same_n_only: bool = True,
    min_edit_rms: float = 0.0,
) -> tuple[DiscreteCandidate | None, float | None, bool, np.ndarray | None, float | None]:
    """
    Polish up to ``max_try`` candidates; return the best by polished d.

    ``polish_fn(x, n) -> (d, valid, x_out)`` — typically wrapping polish_d.
    ``min_edit_rms`` skips near-identity proposals (e.g. local_swap that polish undoes).
    Returns ``(..., pre_polish_rms)``.
    """
    best_c: DiscreteCandidate | None = None
    best_d: float | None = None
    best_valid = False
    best_x: np.ndarray | None = None
    best_rms: float | None = None
    tried = 0
    for c in candidates:
        if same_n_only and c.n != n:
            continue
        rms = edit_rms(parent, c.x)
        if rms < min_edit_rms:
            continue
        if tried >= max_try:
            break
        tried += 1
        d, valid, x_out = polish_fn(c.x, c.n)
        if d is None:
            continue
        if best_d is None or float(d) > best_d:
            best_d = float(d)
            best_c = c
            best_valid = bool(valid)
            best_x = x_out
            best_rms = rms
    return best_c, best_d, best_valid, best_x, best_rms
