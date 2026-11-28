"""Expert Iteration orchestration: sample → refine → certify → buffer → retrain."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from packoml.data.coupling import sample_prior_vogel, vogel_spiral
from packoml.data.normalize import (
    cantrell_inverse_radius,
    coords_from_unit_disk,
    quality_score,
    radius_from_unit_disk,
    reference_pair_distance,
    unit_disk_from_coords,
)
from packoml.loop.replay_buffer import ArchiveEntry, MAPElitesBuffer
from packoml.model.flow_matching import FlowMatchingLoss, FlowTrainConfig, PackoFlowSampler
from packoml.refiner.certify import (
    certify_radius_f64,
    certify_radius_mpmath,
    check_no_overlaps,
)
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def export_cci_file(
    path: Path | str,
    x: np.ndarray,
    r: float,
    n: int | None = None,
    header_tag: str | None = None,
) -> Path:
    """
    Write Packomania-like ``cci{N}.txt``:
      # coordinates of cci{N}
      #        x-coord          y-coord          radius
      # -----------------------------------------------------
         i  x  y  r   (%.12f)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(x, dtype=np.float64)
    n = int(n if n is not None else x.shape[0])
    tag = header_tag or f"cci{n}"
    lines = [
        f"# coordinates of {tag}",
        "#        x-coord          y-coord          radius",
        "# -----------------------------------------------------",
    ]
    for i in range(n):
        lines.append(
            f"{i + 1:4d}  {x[i, 0]:16.12f}  {x[i, 1]:16.12f}  {r:16.12f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@dataclass
class DiscoveryConfig:
    """Smokeable discovery defaults; scale up for full Packomania hunts."""

    n_list: list[int] = field(default_factory=lambda: [10, 12, 16])
    iterations: int = 3
    batch_size: int = 2
    mode_a_frac: float = 0.5
    mode_b_frac: float = 0.5
    t_start: float = 0.6
    profile: str = "small"
    device: str = "cpu"
    ode_steps: int = 8
    refine_phases: int = 4
    refine_steps: int = 15
    retrain_every: int = 2
    retrain_steps: int = 5
    retrain_batch: int = 4
    lr: float = 2e-3
    use_mpmath_on_record: bool = True
    mpmath_dps: int = 50
    record_margin: float = 1e-13
    export_dir: str = "artifacts/discovery"
    buffer_path: str = "artifacts/discovery/buffer.json"
    max_elites_per_n: int = 32
    max_suboptimal_per_n: int = 8
    suboptimal_frac: float = 0.20
    dedup_threshold: float = 0.08
    cantrell_bonus: float = 2.0
    seed: int = 0
    # Baselines: published / float64 re-polished radii per N (optional)
    baselines: dict[int, float] = field(default_factory=dict)
    plot_best: bool = False


@dataclass
class DiscoveryStats:
    iterations: int = 0
    candidates: int = 0
    inserted: int = 0
    records: int = 0
    retrain_steps: int = 0
    best_r: dict[int, float] = field(default_factory=dict)
    last_losses: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "candidates": self.candidates,
            "inserted": self.inserted,
            "records": self.records,
            "retrain_steps": self.retrain_steps,
            "best_r": {str(k): v for k, v in self.best_r.items()},
            "last_losses": self.last_losses,
        }


class ExpertIterationLoop:
    """
    One Expert Iteration cycle:
      UCB pick N → Mode A/B sample → Stage1/2 refine → certify → MAP-Elites insert
      → optional reward-weighted FM retrain hook.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: DiscoveryConfig | None = None,
        buffer: MAPElitesBuffer | None = None,
        sampler: PackoFlowSampler | None = None,
        seed_loader: Callable[[int], np.ndarray | None] | None = None,
    ) -> None:
        self.cfg = cfg or DiscoveryConfig()
        self.model = model
        self.device = torch.device(
            self.cfg.device
            if self.cfg.device != "cuda" or torch.cuda.is_available()
            else "cpu"
        )
        self.model.to(self.device)
        flow_cfg = FlowTrainConfig(
            device=str(self.device),
            ode_steps=self.cfg.ode_steps,
            lambda_overlap=0.0,
            cfg_dropout=0.15,
        )
        self.sampler = sampler or PackoFlowSampler(model, flow_cfg)
        self.buffer = buffer or MAPElitesBuffer(
            n_values=self.cfg.n_list,
            max_elites_per_n=self.cfg.max_elites_per_n,
            max_suboptimal_per_n=self.cfg.max_suboptimal_per_n,
            suboptimal_frac=self.cfg.suboptimal_frac,
            dedup_threshold=self.cfg.dedup_threshold,
            seed=self.cfg.seed,
        )
        # Soft-prioritize Cantrell range when N list overlaps [500,1000]
        for n in self.cfg.n_list:
            if 500 <= n <= 1000:
                self.buffer.bandit.priority[n] = True
                self.buffer.bandit.cantrell_bonus = self.cfg.cantrell_bonus
        self.seed_loader = seed_loader
        self.stats = DiscoveryStats()
        self.rng = np.random.default_rng(self.cfg.seed)
        self._opt: torch.optim.Optimizer | None = None

    def _get_seed_u(self, n: int, batch: int) -> torch.Tensor:
        """Elite / Packomania / Vogel seed in unit-disk coords (B, N, 2)."""
        seeds = []
        for b in range(batch):
            u = None
            best = self.buffer.best_entry(n)
            if best is not None and self.rng.random() < 0.7:
                u = unit_disk_from_coords(best.x, best.r)
            elif self.seed_loader is not None:
                loaded = self.seed_loader(n)
                if loaded is not None:
                    u = np.asarray(loaded, dtype=np.float64)
            if u is None:
                u = vogel_spiral(n, jitter=0.2 * cantrell_inverse_radius(n), rng=self.rng)
            seeds.append(torch.tensor(u, dtype=torch.float32, device=self.device))
        return torch.stack(seeds, dim=0)

    def sample_candidates(self, n: int, batch: int) -> tuple[torch.Tensor, list[str]]:
        """Mode A / Mode B mix → unit-disk tensors (B, N, 2)."""
        modes = []
        outs = []
        for bi in range(batch):
            use_b = self.rng.random() < self.cfg.mode_b_frac
            if use_b:
                u_seed = self._get_seed_u(n, 1)
                u = self.sampler.sample_partial(
                    u_seed,
                    n=n,
                    t_start=self.cfg.t_start,
                    device=self.device,
                    seed=self.cfg.seed + self.buffer.iteration * 100 + bi,
                )
                modes.append("mode_b")
            else:
                u = self.sampler.sample(
                    n,
                    batch=1,
                    device=self.device,
                    seed=self.cfg.seed + self.buffer.iteration * 100 + bi,
                )
                modes.append("mode_a")
            outs.append(u[0])
        return torch.stack(outs, dim=0), modes

    def refine_and_certify(
        self, u: torch.Tensor, n: int
    ) -> tuple[np.ndarray, float, dict]:
        """Unit-disk → Stage1 FIRE → Stage2 polish → float64 certify."""
        u_np = u.detach().cpu().numpy().astype(np.float64)
        r_u = radius_from_unit_disk(u_np)
        x, r0 = coords_from_unit_disk(u_np, r_u)
        if not (0 < r0 < 0.5):
            x, r0 = coords_from_unit_disk(
                vogel_spiral(n, rng=self.rng), cantrell_inverse_radius(n) * 0.9
            )
        refine_cfg = RefineConfig(
            device=str(self.device),
            steps_per_phase=self.cfg.refine_steps,
            n_phases=self.cfg.refine_phases,
        )
        x, r1 = refine_batch_stage1(x, n, cfg=refine_cfg)
        x, r2 = polish_stage2(x, r1)
        if not np.isfinite(r2) or not (0.0 < float(r2) < 1.0):
            # Retry from Vogel prior when Stage-1/2 collapses
            x, r0 = coords_from_unit_disk(
                vogel_spiral(n, rng=self.rng), cantrell_inverse_radius(n) * 0.9
            )
            x, r1 = refine_batch_stage1(x, n, cfg=refine_cfg)
            x, r2 = polish_stage2(x, r1)
        cert = certify_radius_f64(x, r2 if np.isfinite(r2) and 0.0 < float(r2) < 1.0 else None)
        r_cert = float(cert["r_eff_coords"])
        ok = bool(r_cert > 0) and check_no_overlaps(x, r_cert, tol=1e-10)
        cert["overlap_free"] = bool(ok)
        cert["r_polished"] = float(r2) if np.isfinite(r2) else 0.0
        return x, r_cert, cert

    def is_new_record(self, n: int, r_cert: float) -> bool:
        base = self.cfg.baselines.get(n, 0.0)
        buf_best = self.buffer.best_entry(n)
        best_known = max(base, buf_best.r if buf_best else 0.0)
        return r_cert > best_known + self.cfg.record_margin

    def maybe_mpmath(self, x: np.ndarray, r_cert: float) -> float | None:
        if not self.cfg.use_mpmath_on_record:
            return None
        return certify_radius_mpmath(x, dps=self.cfg.mpmath_dps)

    def export_record(
        self,
        n: int,
        x: np.ndarray,
        r: float,
        mp_r: float | None = None,
        tag: str | None = None,
    ) -> Path:
        out_dir = Path(self.cfg.export_dir) / "records"
        suffix = tag or f"iter{self.buffer.iteration}"
        path = out_dir / f"cci{n}_{suffix}.txt"
        export_cci_file(path, x, r, n=n, header_tag=f"cci{n} packoml-{suffix}")
        meta = out_dir / f"cci{n}_{suffix}.meta.json"
        import json

        meta.write_text(
            json.dumps(
                {
                    "n": n,
                    "r_cert_f64": float(r),
                    "r_mpmath": None if mp_r is None else float(mp_r),
                    "density": float(n) * float(r) ** 2,
                    "q": quality_score(r, n),
                    "iteration": self.buffer.iteration,
                },
                indent=2,
            )
        )
        return path

    def retrain_step(self) -> list[float]:
        """
        Reward-weighted / Expert Iteration FM hook on buffer elites (+20% suboptimal).
        No-op if buffer empty; returns per-step losses.
        """
        entries = []
        # Mix across N with content
        nonempty = [n for n, a in self.buffer.archives.items() if a.all_entries()]
        if not nonempty:
            return []
        per_n = max(1, self.cfg.retrain_batch // max(len(nonempty), 1))
        for n in nonempty:
            entries.extend(self.buffer.sample_batch(per_n, n=n))
        if not entries:
            return []

        # Group by N (FM loss expects fixed N per call)
        by_n: dict[int, list[ArchiveEntry]] = {}
        for e in entries:
            by_n.setdefault(e.n, []).append(e)

        if self._opt is None:
            self._opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        loss_fn = FlowMatchingLoss(
            self.model,
            FlowTrainConfig(
                device=str(self.device),
                lambda_overlap=0.0,
                cfg_dropout=0.15,
                patch_t_frac=0.0,
            ),
        )
        self.model.train()
        losses: list[float] = []
        for _ in range(self.cfg.retrain_steps):
            n = int(self.rng.choice(list(by_n.keys())))
            group = by_n[n]
            # Build mini-batch from archive + Vogel prior
            u1_list = []
            q_list = []
            for e in group[: self.cfg.retrain_batch]:
                u1_list.append(unit_disk_from_coords(e.x, e.r).astype(np.float32))
                q_list.append(e.q)
            while len(u1_list) < 2:
                u1_list.append(u1_list[0])
                q_list.append(q_list[0])
            b = len(u1_list)
            u1 = torch.tensor(np.stack(u1_list), device=self.device)
            u0 = sample_prior_vogel(n, batch=b, device=self.device, seed=int(self.rng.integers(0, 1e9)))
            q = torch.tensor(q_list, dtype=torch.float32, device=self.device)
            d_ref = reference_pair_distance(n)
            loss = loss_fn(u0, u1, n, q, d_ref, use_per_node_t=False)
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
            losses.append(float(loss.detach()))
            self.stats.retrain_steps += 1
        self.model.eval()
        self.stats.last_losses = losses[-5:]
        return losses

    def run_iteration(self) -> dict[str, Any]:
        """One discovery iteration over UCB-selected N."""
        n = self.buffer.select_n()
        batch = self.cfg.batch_size
        u_batch, modes = self.sample_candidates(n, batch)
        results = []
        for bi in range(batch):
            x, r_cert, cert = self.refine_and_certify(u_batch[bi], n)
            self.stats.candidates += 1
            # Snapshot baselines / buffer best BEFORE insert (else self-compare fails)
            is_record = bool(cert.get("overlap_free")) and self.is_new_record(n, r_cert)
            force_sub = self.rng.random() < 0.15 and not is_record
            status = self.buffer.insert(
                n,
                x,
                r_cert,
                source=modes[bi],
                force_suboptimal=force_sub,
            )
            if status != "rejected":
                self.stats.inserted += 1

            record_path = None
            mp_r = None
            if is_record:
                mp_r = self.maybe_mpmath(x, r_cert)
                r_export = float(mp_r) if mp_r is not None else r_cert
                # Accept only if mpmath agrees within loose tolerance (or skipped)
                if mp_r is None or abs(mp_r - r_cert) < 1e-10:
                    record_path = str(self.export_record(n, x, r_export, mp_r=mp_r))
                    self.stats.records += 1
                    # Update baseline so subsequent iters compare correctly
                    self.cfg.baselines[n] = max(self.cfg.baselines.get(n, 0.0), r_export)

            results.append(
                {
                    "n": n,
                    "mode": modes[bi],
                    "r_cert": r_cert,
                    "status": status,
                    "overlap_free": cert.get("overlap_free"),
                    "record": record_path,
                    "q": quality_score(r_cert, n),
                }
            )

        self.buffer.iteration += 1
        self.stats.iterations += 1
        self.stats.best_r = {
            k: float(v) for k, v in self.buffer.density_front().items()
        }

        retrain_losses: list[float] = []
        if (
            self.cfg.retrain_every > 0
            and self.buffer.iteration % self.cfg.retrain_every == 0
        ):
            retrain_losses = self.retrain_step()

        return {
            "n": n,
            "results": results,
            "retrain_losses": retrain_losses,
            "front": dict(self.stats.best_r),
            "diversity": self.buffer.diversity_stats(),
        }

    def run(self, iterations: int | None = None) -> DiscoveryStats:
        """Run the smokeable / full discovery loop."""
        n_iters = self.cfg.iterations if iterations is None else iterations
        Path(self.cfg.export_dir).mkdir(parents=True, exist_ok=True)
        for _ in range(n_iters):
            summary = self.run_iteration()
            print(
                f"[iter {self.buffer.iteration}] N={summary['n']} "
                f"best_r={summary['front'].get(summary['n'], 0):.8f} "
                f"records_total={self.stats.records} "
                f"retrain={len(summary['retrain_losses'])}"
            )
        self.buffer.save(self.cfg.buffer_path)
        if self.cfg.plot_best:
            self._plot_best()
        return self.stats

    def _plot_best(self) -> None:
        try:
            from packoml.viz.plot_packing import save_packing_png
        except Exception:
            return
        out = Path(self.cfg.export_dir) / "plots"
        for n, arch in self.buffer.archives.items():
            best = self.buffer.best_entry(n)
            if best is None:
                continue
            save_packing_png(best.x, best.r, out / f"best_n{n}.png", title=f"N={n} r={best.r:.8f}")
