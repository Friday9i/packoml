#!/usr/bin/env python3
"""Train GuiderMLP by ranking better vs worse Best/All bassins (contrastive)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.maxmin_all import resolve_all_dir
from packoml.model.guider import GuiderMLP, ranking_loss


def _sample_pair(bassins: np.ndarray, d_arr: np.ndarray, rng: np.random.Generator):
    order = np.argsort(d_arr)
    # pick from upper vs lower half
    hi = order[len(order) // 2 :]
    lo = order[: max(1, len(order) // 2)]
    i = int(rng.choice(hi))
    j = int(rng.choice(lo))
    if d_arr[i] < d_arr[j]:
        i, j = j, i
    return bassins[i], bassins[j], float(d_arr[i]), float(d_arr[j])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--n-list", default="50,100,200,400")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "guider_proto.pt")
    args = p.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("WARNING: CUDA unavailable — cpu", flush=True)

    all_dir = resolve_all_dir(args.all_dir)
    ns = [int(x) for x in args.n_list.split(",") if x.strip()]
    packs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n in ns:
        path = all_dir / f"{n}.npz"
        if not path.exists():
            print(f"skip missing {path}", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        packs[n] = (
            np.asarray(z["bassins"], dtype=np.float64),
            np.asarray(z["d"], dtype=np.float64),
        )
    if not packs:
        raise SystemExit("no packs loaded")

    rng = np.random.default_rng(args.seed)
    model = GuiderMLP(hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    t0 = time.perf_counter()
    losses: list[float] = []
    n_keys = list(packs.keys())

    for step in range(args.steps):
        model.train()
        better_list = []
        worse_list = []
        # pad to common N by sampling one N per batch item
        n_pick = int(rng.choice(n_keys))
        bassins, d_arr = packs[n_pick]
        for _ in range(args.batch):
            xb, xw, _, _ = _sample_pair(bassins, d_arr, rng)
            better_list.append(xb)
            worse_list.append(xw)
        tb = torch.tensor(np.stack(better_list), dtype=torch.float32, device=device)
        tw = torch.tensor(np.stack(worse_list), dtype=torch.float32, device=device)
        sb = model.score(tb)
        sw = model.score(tw)
        loss = ranking_loss(sb, sw, margin=args.margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 50 == 0 or step + 1 == args.steps:
            # quick accuracy on this batch
            acc = float((sb > sw).float().mean().cpu())
            print(
                f"step={step} n={n_pick} loss={losses[-1]:.4f} batch_acc={acc:.2f}",
                flush=True,
            )

    wall = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "hidden": args.hidden,
        "n_list": n_keys,
        "steps": args.steps,
        "margin": args.margin,
        "mean_loss_last50": float(np.mean(losses[-50:])),
        "wall_s": wall,
        "all_dir": str(all_dir),
    }
    torch.save(ckpt, args.out)
    meta = args.out.with_suffix(".json")
    meta.write_text(json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"}, indent=2))
    print(f"wrote {args.out} wall={wall:.1f}s mean_loss_last50={ckpt['mean_loss_last50']:.4f}", flush=True)


if __name__ == "__main__":
    main()
