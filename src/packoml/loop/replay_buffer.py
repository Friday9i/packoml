"""MAP-Elites quality-diversity archive per N + UCB bandit over N."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from packoml.data.normalize import (
    cantrell_inverse_radius,
    packing_density,
    quality_score,
)


@dataclass
class ArchiveEntry:
    """One packing stored in the QD archive."""

    n: int
    x: np.ndarray  # (N, 2) container coords, float64
    r: float
    q: float
    density: float
    fingerprint: np.ndarray  # O(2)×S_N invariant descriptor
    elite: bool = True
    source: str = "unknown"
    iteration: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "x": self.x.tolist(),
            "r": float(self.r),
            "q": float(self.q),
            "density": float(self.density),
            "fingerprint": self.fingerprint.tolist(),
            "elite": bool(self.elite),
            "source": self.source,
            "iteration": int(self.iteration),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArchiveEntry":
        return cls(
            n=int(d["n"]),
            x=np.asarray(d["x"], dtype=np.float64),
            r=float(d["r"]),
            q=float(d["q"]),
            density=float(d["density"]),
            fingerprint=np.asarray(d["fingerprint"], dtype=np.float64),
            elite=bool(d.get("elite", True)),
            source=str(d.get("source", "unknown")),
            iteration=int(d.get("iteration", 0)),
        )


def _coordination_and_boundary(
    x: np.ndarray,
    r: float,
    contact_tol: float = 1.05,
) -> tuple[np.ndarray, int]:
    """
    Coordination counts z∈{0..6} and boundary circle count.
    Contact if ||xi-xj|| <= contact_tol * 2r; boundary if ||xi|| + r >= 1 - 0.05*r.
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    z = np.zeros(n, dtype=np.int32)
    thresh = contact_tol * 2.0 * r
    for i in range(n - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        hit = np.where(d <= thresh)[0]
        for j_off in hit:
            j = i + 1 + int(j_off)
            z[i] += 1
            z[j] += 1
    z = np.clip(z, 0, 6)
    rad = np.linalg.norm(x, axis=1)
    n_boundary = int(np.sum(rad + r >= 1.0 - 0.05 * r))
    return z, n_boundary


def _mean_psi6_numpy(x: np.ndarray, k: int = 6) -> float:
    """Mean |ψ6| from container coords (scale-invariant angles)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 3:
        return 0.0
    k_eff = min(k, n - 1)
    psi_vals = []
    for i in range(n):
        d = np.linalg.norm(x - x[i], axis=1)
        d[i] = np.inf
        nbr = np.argpartition(d, k_eff)[:k_eff]
        diff = x[nbr] - x[i]
        theta = np.arctan2(diff[:, 1], diff[:, 0])
        phase = np.exp(1j * 6.0 * theta)
        psi_vals.append(float(np.abs(np.mean(phase))))
    return float(np.mean(psi_vals))


def structural_fingerprint(
    x: np.ndarray,
    r: float,
    n_rings: int = 16,
) -> np.ndarray:
    """
    Fast O(2)×S_N-invariant descriptor for MAP-Elites dedup:
      - 16-bin radial histogram of ||x_i||
      - coordination histogram z∈{0..6} (7 bins)
      - boundary fraction
      - mean |ψ6|
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    rad = np.linalg.norm(x, axis=1)
    hist, _ = np.histogram(rad, bins=n_rings, range=(0.0, 1.0), density=False)
    hist = hist.astype(np.float64) / max(n, 1)

    z, n_boundary = _coordination_and_boundary(x, r)
    z_hist = np.bincount(z, minlength=7).astype(np.float64)[:7] / max(n, 1)
    boundary_frac = float(n_boundary) / max(n, 1)
    mean_psi = _mean_psi6_numpy(x)

    return np.concatenate(
        [hist, z_hist, np.array([boundary_frac, mean_psi], dtype=np.float64)]
    )


def fingerprint_distance(a: np.ndarray, b: np.ndarray) -> float:
    """L2 distance between fingerprints (same length)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b))


@dataclass
class NArchive:
    """Per-N MAP-Elites niche: elites + suboptimal CFG contrast pool."""

    n: int
    max_elites: int = 128
    max_suboptimal: int = 32
    suboptimal_frac_target: float = 0.20
    dedup_threshold: float = 0.08
    elites: list[ArchiveEntry] = field(default_factory=list)
    suboptimal: list[ArchiveEntry] = field(default_factory=list)

    def all_entries(self) -> list[ArchiveEntry]:
        return list(self.elites) + list(self.suboptimal)

    def best_r(self) -> float:
        if not self.elites:
            return 0.0
        return max(e.r for e in self.elites)

    def mean_density(self) -> float:
        entries = self.elites or self.suboptimal
        if not entries:
            return 0.0
        return float(np.mean([e.density for e in entries]))

    def diversity(self) -> float:
        """Mean pairwise fingerprint distance among elites (0 if <2)."""
        if len(self.elites) < 2:
            return 0.0
        fps = [e.fingerprint for e in self.elites]
        dists = []
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                dists.append(fingerprint_distance(fps[i], fps[j]))
        return float(np.mean(dists)) if dists else 0.0

    def _is_duplicate(self, fp: np.ndarray, pool: list[ArchiveEntry]) -> int | None:
        """Return index of nearest duplicate within threshold, else None."""
        best_i, best_d = None, float("inf")
        for i, e in enumerate(pool):
            d = fingerprint_distance(fp, e.fingerprint)
            if d < self.dedup_threshold and d < best_d:
                best_i, best_d = i, d
        return best_i

    def insert(self, entry: ArchiveEntry) -> str:
        """
        Insert into elite or suboptimal pool.
        Returns: 'elite_new' | 'elite_replace' | 'suboptimal' | 'rejected' | 'dup_better'
        """
        entry.n = self.n
        if entry.fingerprint is None or entry.fingerprint.size == 0:
            entry.fingerprint = structural_fingerprint(entry.x, entry.r)

        # Route: elite if among top quality for this N, else suboptimal contrast
        best = self.best_r()
        is_competitive = entry.r >= best * 0.995 if best > 0 else True
        # Also treat high-q as elite candidates
        if entry.q >= 2.5 or is_competitive:
            return self._insert_elite(entry)
        return self._insert_suboptimal(entry)

    def _insert_elite(self, entry: ArchiveEntry) -> str:
        entry.elite = True
        dup = self._is_duplicate(entry.fingerprint, self.elites)
        if dup is not None:
            if entry.r > self.elites[dup].r + 1e-15:
                self.elites[dup] = entry
                return "dup_better"
            return "rejected"
        if len(self.elites) < self.max_elites:
            self.elites.append(entry)
            return "elite_new"
        # Replace weakest if better
        worst_i = int(np.argmin([e.r for e in self.elites]))
        if entry.r > self.elites[worst_i].r:
            self.elites[worst_i] = entry
            return "elite_replace"
        # Spill competitive-but-weaker into suboptimal for CFG contrast
        return self._insert_suboptimal(entry)

    def _insert_suboptimal(self, entry: ArchiveEntry) -> str:
        entry.elite = False
        dup = self._is_duplicate(entry.fingerprint, self.suboptimal)
        if dup is not None:
            if entry.r > self.suboptimal[dup].r + 1e-15:
                self.suboptimal[dup] = entry
                return "suboptimal"
            return "rejected"
        if len(self.suboptimal) < self.max_suboptimal:
            self.suboptimal.append(entry)
            return "suboptimal"
        worst_i = int(np.argmin([e.r for e in self.suboptimal]))
        if entry.r > self.suboptimal[worst_i].r:
            self.suboptimal[worst_i] = entry
            return "suboptimal"
        return "rejected"

    def sample_training_mix(
        self,
        n_samples: int,
        rng: np.random.Generator,
        tau: float = 0.02,
        suboptimal_frac: float | None = None,
    ) -> list[ArchiveEntry]:
        """
        Reward-weighted elite mix + ~20% suboptimal for CFG contrast.
        Elite draw ∝ exp((φ - φ̄) / τ).
        """
        if n_samples <= 0:
            return []
        frac = (
            self.suboptimal_frac_target if suboptimal_frac is None else suboptimal_frac
        )
        n_sub = int(round(n_samples * frac)) if self.suboptimal else 0
        n_elite = n_samples - n_sub
        out: list[ArchiveEntry] = []

        if self.elites and n_elite > 0:
            dens = np.array([e.density for e in self.elites], dtype=np.float64)
            mean_d = float(np.mean(dens))
            logits = (dens - mean_d) / max(tau, 1e-8)
            logits = np.clip(logits, -20.0, 20.0)
            w = np.exp(logits)
            w = w / w.sum()
            idx = rng.choice(len(self.elites), size=n_elite, replace=True, p=w)
            out.extend(self.elites[int(i)] for i in idx)

        if self.suboptimal and n_sub > 0:
            idx = rng.choice(len(self.suboptimal), size=n_sub, replace=True)
            out.extend(self.suboptimal[int(i)] for i in idx)
        elif n_sub > 0 and self.elites:
            # Fallback: pad from elites if no suboptimal yet
            idx = rng.choice(len(self.elites), size=n_sub, replace=True)
            out.extend(self.elites[int(i)] for i in idx)

        return out


class UCBBandit:
    """
    UCB1 bandit over N values.
    Prioritizes Cantrell-bound violations in [500, 1000], density troughs,
    and recent improvement rate.
    """

    def __init__(
        self,
        n_values: Iterable[int],
        cantrell_bonus: float = 2.0,
        violation_range: tuple[int, int] = (500, 1000),
        known_violations: Iterable[int] | None = None,
        c: float = 1.5,
        seed: int = 0,
    ) -> None:
        self.n_values = sorted(set(int(n) for n in n_values))
        if not self.n_values:
            raise ValueError("n_values must be non-empty")
        self.c = c
        self.cantrell_bonus = cantrell_bonus
        self.violation_range = violation_range
        lo, hi = violation_range
        viol = set(int(n) for n in (known_violations or []))
        # Always mark N in violation range as priority candidates when listed
        self.priority = {
            n: (n in viol) or (lo <= n <= hi and n in viol)
            for n in self.n_values
        }
        # Soft priority for all N in [500,1000] even without known table
        for n in self.n_values:
            if lo <= n <= hi:
                self.priority[n] = True
        self.counts = {n: 0 for n in self.n_values}
        self.values = {n: 0.0 for n in self.n_values}  # mean reward
        self.best_r = {n: 0.0 for n in self.n_values}
        self.total_pulls = 0
        self.rng = np.random.default_rng(seed)

    def mark_cantrell_violations(self, records: dict[int, float]) -> list[int]:
        """Update priority from Packomania radii vs Cantrell bound."""
        marked = []
        lo, hi = self.violation_range
        for n, r in records.items():
            if n not in self.counts:
                continue
            r_c = cantrell_inverse_radius(n)
            if r > r_c + 1e-15 and lo <= n <= hi:
                self.priority[n] = True
                marked.append(n)
        return marked

    def select(self) -> int:
        """Select next N via UCB1 with Cantrell priority bias."""
        # Force explore unpulled arms first (priority first)
        unpulled = [n for n in self.n_values if self.counts[n] == 0]
        if unpulled:
            pri = [n for n in unpulled if self.priority.get(n)]
            pool = pri or unpulled
            return int(self.rng.choice(pool))

        t = max(self.total_pulls, 1)
        best_n, best_ucb = self.n_values[0], -1e18
        for n in self.n_values:
            mean = self.values[n]
            bonus = self.cantrell_bonus if self.priority.get(n) else 0.0
            # Density trough proxy: if best_r far below Cantrell, boost
            r_c = cantrell_inverse_radius(n)
            gap = max(0.0, (r_c - self.best_r[n]) / max(r_c, 1e-12))
            trough = 0.5 * gap
            explore = self.c * math.sqrt(math.log(t + 1) / max(self.counts[n], 1))
            ucb = mean + explore + bonus + trough
            if ucb > best_ucb:
                best_ucb, best_n = ucb, n
        return int(best_n)

    def update(self, n: int, reward: float, r: float | None = None) -> None:
        """Update running mean reward and optional best radius."""
        if n not in self.counts:
            return
        self.total_pulls += 1
        self.counts[n] += 1
        c = self.counts[n]
        self.values[n] += (float(reward) - self.values[n]) / c
        if r is not None and r > self.best_r[n]:
            self.best_r[n] = float(r)

    def state_dict(self) -> dict[str, Any]:
        return {
            "n_values": self.n_values,
            "counts": self.counts,
            "values": self.values,
            "best_r": self.best_r,
            "priority": {str(k): v for k, v in self.priority.items()},
            "total_pulls": self.total_pulls,
            "c": self.c,
            "cantrell_bonus": self.cantrell_bonus,
            "violation_range": list(self.violation_range),
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self.counts = {int(k): int(v) for k, v in d["counts"].items()}
        self.values = {int(k): float(v) for k, v in d["values"].items()}
        self.best_r = {int(k): float(v) for k, v in d.get("best_r", {}).items()}
        self.priority = {int(k): bool(v) for k, v in d.get("priority", {}).items()}
        self.total_pulls = int(d.get("total_pulls", 0))


class MAPElitesBuffer:
    """Global QD replay buffer: one NArchive per N + shared UCB bandit."""

    def __init__(
        self,
        n_values: Iterable[int],
        max_elites_per_n: int = 128,
        max_suboptimal_per_n: int = 32,
        suboptimal_frac: float = 0.20,
        dedup_threshold: float = 0.08,
        bandit: UCBBandit | None = None,
        seed: int = 0,
    ) -> None:
        self.n_values = sorted(set(int(n) for n in n_values))
        self.suboptimal_frac = suboptimal_frac
        self.archives: dict[int, NArchive] = {
            n: NArchive(
                n=n,
                max_elites=max_elites_per_n,
                max_suboptimal=max_suboptimal_per_n,
                suboptimal_frac_target=suboptimal_frac,
                dedup_threshold=dedup_threshold,
            )
            for n in self.n_values
        }
        self.bandit = bandit or UCBBandit(self.n_values, seed=seed)
        self.rng = np.random.default_rng(seed)
        self.iteration = 0
        self.insert_stats: dict[str, int] = {}

    def ensure_n(self, n: int) -> NArchive:
        if n not in self.archives:
            self.archives[n] = NArchive(
                n=n,
                suboptimal_frac_target=self.suboptimal_frac,
            )
            if n not in self.bandit.counts:
                self.bandit.n_values = sorted(set(self.bandit.n_values + [n]))
                self.bandit.counts[n] = 0
                self.bandit.values[n] = 0.0
                self.bandit.best_r[n] = 0.0
                lo, hi = self.bandit.violation_range
                self.bandit.priority[n] = lo <= n <= hi
            if n not in self.n_values:
                self.n_values = sorted(self.n_values + [n])
        return self.archives[n]

    def insert(
        self,
        n: int,
        x: np.ndarray,
        r: float,
        source: str = "discovery",
        iteration: int | None = None,
        force_suboptimal: bool = False,
    ) -> str:
        """Insert a certified packing; updates UCB with density-improvement reward."""
        arch = self.ensure_n(n)
        x = np.asarray(x, dtype=np.float64)
        r = float(r)
        dens = packing_density(n, r)
        q = quality_score(r, n)
        fp = structural_fingerprint(x, r)
        entry = ArchiveEntry(
            n=n,
            x=x,
            r=r,
            q=q,
            density=dens,
            fingerprint=fp,
            elite=not force_suboptimal,
            source=source,
            iteration=self.iteration if iteration is None else int(iteration),
        )
        if force_suboptimal:
            status = arch._insert_suboptimal(entry)
        else:
            prev_best = arch.best_r()
            status = arch.insert(entry)
            # Reward: relative improvement vs previous best (or absolute density)
            if status in ("elite_new", "elite_replace", "dup_better"):
                if prev_best > 0:
                    reward = max(0.0, (r - prev_best) / prev_best) * 100.0 + dens
                else:
                    reward = dens
            else:
                reward = 0.1 * dens
            self.bandit.update(n, reward, r=r)

        self.insert_stats[status] = self.insert_stats.get(status, 0) + 1
        return status

    def select_n(self) -> int:
        return self.bandit.select()

    def sample_batch(
        self,
        batch_size: int,
        n: int | None = None,
        tau: float = 0.02,
    ) -> list[ArchiveEntry]:
        """Sample reward-weighted training mix (50% elite buffer style via weights)."""
        if n is None:
            # Prefer N with content
            nonempty = [k for k, a in self.archives.items() if a.all_entries()]
            if not nonempty:
                return []
            n = int(self.rng.choice(nonempty))
        arch = self.ensure_n(n)
        return arch.sample_training_mix(batch_size, self.rng, tau=tau)

    def best_entry(self, n: int) -> ArchiveEntry | None:
        arch = self.archives.get(n)
        if not arch or not arch.elites:
            return None
        return max(arch.elites, key=lambda e: e.r)

    def density_front(self) -> dict[int, float]:
        return {n: arch.best_r() for n, arch in self.archives.items() if arch.elites}

    def diversity_stats(self) -> dict[int, float]:
        return {n: arch.diversity() for n, arch in self.archives.items() if arch.elites}

    def suboptimal_fraction(self, n: int | None = None) -> float:
        if n is not None:
            arch = self.archives[n]
            total = len(arch.elites) + len(arch.suboptimal)
            return len(arch.suboptimal) / total if total else 0.0
        te = sum(len(a.elites) for a in self.archives.values())
        ts = sum(len(a.suboptimal) for a in self.archives.values())
        return ts / (te + ts) if (te + ts) else 0.0

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "iteration": self.iteration,
            "suboptimal_frac": self.suboptimal_frac,
            "n_values": self.n_values,
            "insert_stats": self.insert_stats,
            "bandit": self.bandit.state_dict(),
            "archives": {
                str(n): {
                    "elites": [e.to_dict() for e in arch.elites],
                    "suboptimal": [e.to_dict() for e in arch.suboptimal],
                    "max_elites": arch.max_elites,
                    "max_suboptimal": arch.max_suboptimal,
                    "dedup_threshold": arch.dedup_threshold,
                }
                for n, arch in self.archives.items()
            },
        }
        path.write_text(json.dumps(payload))

    @classmethod
    def load(cls, path: Path | str) -> "MAPElitesBuffer":
        data = json.loads(Path(path).read_text())
        n_values = data.get("n_values") or [int(k) for k in data["archives"]]
        buf = cls(
            n_values=n_values,
            suboptimal_frac=float(data.get("suboptimal_frac", 0.20)),
        )
        buf.iteration = int(data.get("iteration", 0))
        buf.insert_stats = {k: int(v) for k, v in data.get("insert_stats", {}).items()}
        if "bandit" in data:
            buf.bandit.load_state_dict(data["bandit"])
        for nk, ad in data["archives"].items():
            n = int(nk)
            arch = buf.ensure_n(n)
            arch.max_elites = int(ad.get("max_elites", 128))
            arch.max_suboptimal = int(ad.get("max_suboptimal", 32))
            arch.dedup_threshold = float(ad.get("dedup_threshold", 0.08))
            arch.elites = [ArchiveEntry.from_dict(e) for e in ad.get("elites", [])]
            arch.suboptimal = [ArchiveEntry.from_dict(e) for e in ad.get("suboptimal", [])]
        return buf
