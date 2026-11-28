#!/usr/bin/env python3
"""REINFORCE BasinEditor: reward = d_after − d_parent after FIRE+float64 polish."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.basin_edit_polish import polish_d, refine_cfg_for_n
from packoml.data.maxmin_all import resolve_all_dir
from packoml.model.basin_editor import build_basin_editor


class ParentSeedDataset(Dataset):
    """Mid-tier Best/All bassins as REINFORCE parents (room to improve)."""

    def __init__(
        self,
        all_dir: Path,
        n_min: int = 50,
        n_max: int = 200,
        per_n: int = 24,
        seed: int = 0,
        n_list: list[int] | None = None,
    ) -> None:
        self.samples: list[dict] = []
        rng = np.random.default_rng(seed)
        if n_list:
            ns = sorted({int(n) for n in n_list})
        else:
            ns = list(range(n_min, n_max + 1))
        for n in ns:
            path = all_dir / f"{n}.npz"
            if not path.exists():
                continue
            z = np.load(path, allow_pickle=True)
            bassins = np.asarray(z["bassins"], dtype=np.float64)
            d = np.asarray(z["d"], dtype=np.float64)
            order = np.argsort(d)
            mid = len(order) // 2
            # band around median — not the absolute worst (noise) nor best
            half = max(per_n // 2, 4)
            lo = max(0, mid - half)
            hi = min(len(order), mid + half)
            picks = list(order[lo:hi])
            rng.shuffle(picks)
            for idx in picks[:per_n]:
                u = bassins[int(idx)]
                if not np.isfinite(u).all():
                    continue
                self.samples.append(
                    {
                        "n": n,
                        "u": u.astype(np.float32),
                        "d_raw": float(d[int(idx)]),
                    }
                )
        if not self.samples:
            raise FileNotFoundError(f"no parents in {all_dir} for ns={ns}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--all-dir", type=Path, default=None)
    p.add_argument("--ckpt-in", type=Path, default=ROOT / "checkpoints" / "basin_editor.pt")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "basin_editor_rl.pt")
    p.add_argument("--n-min", type=int, default=50)
    p.add_argument("--n-max", type=int, default=200)
    p.add_argument(
        "--n-list",
        default="",
        help="comma N list (overrides n-min/max when set), e.g. 50,100,200,400,600,800,1000",
    )
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-parents", type=int, default=1, help="parents per step (serial polish)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--sigma", type=float, default=0.012)
    p.add_argument("--max-step", type=float, default=0.06)
    p.add_argument("--baseline-beta", type=float, default=0.9)
    p.add_argument("--fail-penalty", type=float, default=0.02, help="reward if polish fails")
    p.add_argument("--device", default="cuda")
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--n-focus", default="50,100,150,200", help="oversample these N")
    p.add_argument("--per-n", type=int, default=32)
    args = p.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    all_dir = resolve_all_dir(args.all_dir)
    n_list = [int(x) for x in args.n_list.split(",") if x.strip()] or None
    ds = ParentSeedDataset(
        all_dir, args.n_min, args.n_max, per_n=args.per_n, n_list=n_list
    )
    focus = {int(x) for x in args.n_focus.split(",") if x.strip()}
    if n_list:
        # default focus = the discrete band list when provided
        if args.n_focus == "50,100,150,200":
            focus = set(n_list)
    # index pools: focus N + everything
    by_n: dict[int, list[int]] = {}
    for i, s in enumerate(ds.samples):
        by_n.setdefault(int(s["n"]), []).append(i)
    focus_idxs = [i for n in focus for i in by_n.get(n, [])]
    all_idxs = list(range(len(ds)))

    model = build_basin_editor(max_step=args.max_step).to(device)
    if args.ckpt_in.exists():
        state = torch.load(args.ckpt_in, map_location=device, weights_only=False)
        model.load_state_dict(state["model"], strict=False)
        print(f"loaded {args.ckpt_in}", flush=True)
    else:
        print("WARNING: no ckpt-in — random init", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(
        f"REINFORCE BasinEditor params={model.count_parameters()/1e6:.2f}M "
        f"device={device} parents={len(ds)} sigma={args.sigma} "
        f"fail_penalty={args.fail_penalty}",
        flush=True,
    )

    baseline = 0.0
    baseline_init = False
    rewards: list[float] = []
    deltas: list[float] = []
    improved = 0
    fair_ok = 0
    t0 = time.time()
    rng = np.random.default_rng(0)
    parent_cache: dict[tuple[int, int], float | None] = {}

    model.train()
    for step in range(1, args.steps + 1):
        # mix focus N and random
        if focus_idxs and rng.random() < 0.7:
            pool = focus_idxs
        else:
            pool = all_idxs
        picks = [int(rng.choice(pool)) for _ in range(args.batch_parents)]

        log_probs = []
        advantages = []
        step_rewards = []
        step_dds = []

        for pi in picks:
            s = ds[pi]
            n = int(s["n"])
            parent = np.asarray(s["u"], dtype=np.float64)
            d_ref = float(max(2.0 / np.sqrt(n), 1e-3))
            cfg = refine_cfg_for_n(n, device=str(device), train_fast=True)

            cache_key = (n, pi)
            if cache_key in parent_cache:
                d_parent = parent_cache[cache_key]
                valid_p = d_parent is not None
            else:
                d_parent, valid_p, _ = polish_d(
                    parent, n, cfg=cfg, device=str(device), train_fast=True
                )
                parent_cache[cache_key] = d_parent if valid_p else None
                if not valid_p:
                    d_parent = None

            u = torch.tensor(parent[None], dtype=torch.float32, device=device)
            u_edit, mu, action = model.sample_edit(u, n, d_ref, sigma=args.sigma)
            x_edit = u_edit[0].detach().cpu().numpy().astype(np.float64)
            d_edit, valid_e, _ = polish_d(
                x_edit, n, cfg=cfg, device=str(device), train_fast=True
            )

            if d_parent is not None and d_edit is not None and valid_p and valid_e:
                reward = float(d_edit - d_parent)
                fair_ok += 1
                if reward > 0:
                    improved += 1
            elif d_edit is not None and valid_e and d_parent is None:
                # parent failed but edit succeeded — small positive exploration bonus
                reward = 0.5 * float(args.fail_penalty)
            else:
                reward = -float(args.fail_penalty)

            lp = model.gaussian_log_prob(mu, action, args.sigma)
            if not baseline_init:
                baseline = reward
                baseline_init = True
            else:
                baseline = args.baseline_beta * baseline + (1.0 - args.baseline_beta) * reward
            adv = reward - baseline
            log_probs.append(lp)
            advantages.append(adv)
            step_rewards.append(reward)
            step_dds.append(reward if (d_parent is not None and d_edit is not None) else float("nan"))

        if not log_probs:
            continue
        lp_t = torch.cat(log_probs)
        adv_t = torch.tensor(advantages, device=device, dtype=lp_t.dtype)
        # REINFORCE: maximize E[A * log π] → minimize -(A * log π)
        loss = -(adv_t.detach() * lp_t).mean()
        # tiny entropy bonus via encouraging ||action-mu|| (already in sampling)
        if not torch.isfinite(loss):
            print(f"step {step}: non-finite loss — skip", flush=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        mean_r = float(np.mean(step_rewards))
        rewards.append(mean_r)
        finite_dd = [x for x in step_dds if np.isfinite(x)]
        if finite_dd:
            deltas.append(float(np.mean(finite_dd)))

        if step % args.log_every == 0 or step == 1:
            ns_step = ",".join(str(int(ds[pi]["n"])) for pi in picks)
            print(
                f"step {step}/{args.steps} N=[{ns_step}] loss={float(loss.detach()):.4f} "
                f"reward={mean_r:+.4e} baseline={baseline:+.4e} "
                f"fair_ok={fair_ok} improved={improved} "
                f"mean_Δd={np.mean(deltas[-20:]) if deltas else float('nan'):+.3e}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "n_params": model.count_parameters(),
        "max_step": args.max_step,
        "sigma": args.sigma,
        "steps": args.steps,
        "wall_s": time.time() - t0,
        "rewards": rewards,
        "deltas": deltas,
        "fair_ok": fair_ok,
        "improved": improved,
        "all_dir": str(all_dir),
        "ckpt_in": str(args.ckpt_in),
        "mode": "reinforce",
    }
    torch.save(payload, args.out)
    metrics = {
        "steps": args.steps,
        "wall_s": payload["wall_s"],
        "reward_start": rewards[0] if rewards else None,
        "reward_end": rewards[-1] if rewards else None,
        "reward_mean_last20": float(np.mean(rewards[-20:])) if rewards else None,
        "delta_mean_last20": float(np.mean(deltas[-20:])) if deltas else None,
        "fair_ok": fair_ok,
        "improved": improved,
        "checkpoint": str(args.out),
    }
    args.out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"saved {args.out} reward_end={metrics['reward_end']} "
        f"improved={improved} fair_ok={fair_ok} wall={payload['wall_s']:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
