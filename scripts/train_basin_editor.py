#!/usr/bin/env python3
"""Train BasinEditor on Best/All basin pairs (worse→better) + jitter self-supervision."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.maxmin_all import resolve_all_dir
from packoml.model.basin_editor import build_basin_editor


def _mind(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    dmin = float("inf")
    for i in range(x.shape[0] - 1):
        d = np.linalg.norm(x[i + 1 :] - x[i], axis=1)
        if d.size:
            dmin = min(dmin, float(np.min(d)))
    return float(dmin)


class BasinPairDataset(Dataset):
    """
    Each item: parent U (worse), target U (better), ΔU* = target - parent (clipped).
    Built from Best/All bassins sorted by d, plus jittered copies of best.
    """

    def __init__(
        self,
        all_dir: Path,
        n_min: int = 50,
        n_max: int = 200,
        max_pairs_per_n: int = 64,
        jitter: float = 0.03,
        seed: int = 0,
    ) -> None:
        self.samples: list[dict] = []
        rng = np.random.default_rng(seed)
        for n in range(n_min, n_max + 1):
            path = all_dir / f"{n}.npz"
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            bassins = np.asarray(z["bassins"], dtype=np.float64)
            d = np.asarray(z["d"], dtype=np.float64)
            best = np.asarray(z["best"], dtype=np.float64)
            order = np.argsort(d)  # ascending: worst → best
            # pairs: lower-d → higher-d neighbor in sorted list
            pairs = []
            for i in range(len(order) - 1):
                a, b = int(order[i]), int(order[i + 1])
                if d[b] <= d[a]:
                    continue
                pairs.append((bassins[a], bassins[b], float(d[a]), float(d[b])))
            # also worst few → best
            for i in order[: min(8, len(order) - 1)]:
                pairs.append((bassins[int(i)], best, float(d[int(i)]), float(_mind(best))))
            rng.shuffle(pairs)
            pairs = pairs[:max_pairs_per_n]
            for u_w, u_b, dw, db in pairs:
                if not (np.isfinite(u_w).all() and np.isfinite(u_b).all()):
                    continue
                if not (np.isfinite(dw) and np.isfinite(db) and db > dw):
                    continue
                self.samples.append(
                    {
                        "n": n,
                        "u_parent": u_w.astype(np.float32),
                        "u_target": u_b.astype(np.float32),
                        "d_parent": dw,
                        "d_target": db,
                    }
                )
            # jitter self-sup: noisy best → best
            for _ in range(min(16, max_pairs_per_n // 2)):
                noise = rng.normal(scale=jitter, size=best.shape).astype(np.float32)
                u_j = best.astype(np.float32) + noise
                rad = np.linalg.norm(u_j, axis=1, keepdims=True)
                u_j = np.where(rad > 1, u_j / np.maximum(rad, 1e-8) * 0.999, u_j)
                self.samples.append(
                    {
                        "n": n,
                        "u_parent": u_j,
                        "u_target": best.astype(np.float32),
                        "d_parent": float(_mind(u_j)),
                        "d_target": float(_mind(best)),
                    }
                )
        if not self.samples:
            raise FileNotFoundError(f"no pairs in {all_dir} for N∈[{n_min},{n_max}]")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "n": s["n"],
            "u_parent": torch.tensor(s["u_parent"]),
            "u_target": torch.tensor(s["u_target"]),
            "d_parent": torch.tensor(s["d_parent"], dtype=torch.float32),
            "d_target": torch.tensor(s["d_target"], dtype=torch.float32),
        }


def collate_fixed_n(batch: list[dict]) -> dict:
    ns = {b["n"] for b in batch}
    if len(ns) != 1:
        # pad rare mixed — drop to first n
        n0 = batch[0]["n"]
        batch = [b for b in batch if b["n"] == n0]
    return {
        "n": batch[0]["n"],
        "u_parent": torch.stack([b["u_parent"] for b in batch]),
        "u_target": torch.stack([b["u_target"] for b in batch]),
        "d_parent": torch.stack([b["d_parent"] for b in batch]),
        "d_target": torch.stack([b["d_target"] for b in batch]),
    }


class FixedNSampler:
    def __init__(self, ds: BasinPairDataset, batch_size: int):
        self.by_n: dict[int, list[int]] = {}
        for i, s in enumerate(ds.samples):
            self.by_n.setdefault(int(s["n"]), []).append(i)
        self.batch_size = batch_size

    def __iter__(self):
        keys = list(self.by_n.keys())
        rng = np.random.default_rng()
        rng.shuffle(keys)
        for n in keys:
            idxs = list(self.by_n[n])
            rng.shuffle(idxs)
            # oversample if needed
            while len(idxs) < self.batch_size:
                idxs = idxs + idxs
            for start in range(0, len(idxs) - self.batch_size + 1, self.batch_size):
                yield idxs[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(max(1, len(v) // self.batch_size) for v in self.by_n.values())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-min", type=int, default=50)
    p.add_argument("--n-max", type=int, default=200)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-step", type=float, default=0.08)
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "basin_editor.pt")
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    all_dir = resolve_all_dir(args.all_dir)
    ds = BasinPairDataset(all_dir, args.n_min, args.n_max, max_pairs_per_n=48)
    sampler = FixedNSampler(ds, args.batch)
    dl = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_fixed_n)
    model = build_basin_editor(max_step=args.max_step).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    print(
        f"BasinEditor params={model.count_parameters()/1e6:.2f}M device={device} "
        f"pairs={len(ds)} all={all_dir}",
        flush=True,
    )

    losses: list[float] = []
    last_good = None
    t0 = time.time()
    step = 0
    model.train()
    while step < args.steps:
        for batch in dl:
            n = int(batch["n"])
            u_p = batch["u_parent"].to(device)
            u_t = batch["u_target"].to(device)
            if not (torch.isfinite(u_p).all() and torch.isfinite(u_t).all()):
                continue
            d_ref = float(max(2.0 / np.sqrt(n), 1e-3))
            target_delta = u_t - u_p
            target_delta = torch.nan_to_num(target_delta, nan=0.0, posinf=0.0, neginf=0.0)
            tn = torch.linalg.norm(target_delta, dim=-1, keepdim=True).clamp(min=1e-8)
            target_delta = target_delta * torch.clamp(args.max_step / tn, max=1.0)
            pred = model(u_p, n, d_ref)
            if not torch.isfinite(pred).all():
                # reset bad step — skip without updating
                continue
            loss = ((pred - target_delta) ** 2).mean()
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            # NaN guard on weights
            bad = False
            for p_ in model.parameters():
                if p_.data is not None and not torch.isfinite(p_.data).all():
                    bad = True
                    break
            if bad:
                print(f"NaN weights at step {step+1} N={n} — restoring last good", flush=True)
                if last_good is not None:
                    model.load_state_dict(last_good)
                continue
            last_good = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            losses.append(float(loss.detach()))
            step += 1
            if step % args.log_every == 0 or step == 1:
                print(
                    f"step {step}/{args.steps} loss={losses[-1]:.5f} "
                    f"avg={np.mean(losses[-args.log_every:]):.5f} N={n}",
                    flush=True,
                )
            if step >= args.steps:
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "losses": losses,
            "n_params": model.count_parameters(),
            "max_step": args.max_step,
            "steps": step,
            "wall_s": time.time() - t0,
            "all_dir": str(all_dir),
            "n_pairs": len(ds),
        },
        args.out,
    )
    metrics = {
        "steps": step,
        "loss_start": losses[0] if losses else None,
        "loss_end": losses[-1] if losses else None,
        "loss_mean_last100": float(np.mean(losses[-100:])) if losses else None,
        "wall_s": time.time() - t0,
        "checkpoint": str(args.out),
        "n_pairs": len(ds),
    }
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"saved {args.out} final_loss={losses[-1]:.5f} start={losses[0]:.5f}", flush=True)


if __name__ == "__main__":
    main()
