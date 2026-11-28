#!/usr/bin/env python3
"""Train PackoFlow-S/M on synthetic or cached optima (CPU/GPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.dataset import (
    FixedNBatchSampler,
    MultiNSyntheticDataset,
    SyntheticPackingDataset,
    collate_pad,
    recommended_batch_size,
)
from packoml.model.equivariant_gt import build_packoflow
from packoml.model.flow_matching import FlowMatchingLoss, FlowTrainConfig


def load_yaml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    p = argparse.ArgumentParser(description="Train PackoFlow-S or PackoFlow-M")
    p.add_argument("--profile", choices=["small", "medium"], default="small")
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--n", type=int, default=None, help="Fixed N (overrides multi-N)")
    p.add_argument("--n-min", type=int, default=None)
    p.add_argument("--n-max", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg_path = args.config
    if cfg_path is None:
        cfg_path = ROOT / "configs" / (
            "model_medium.yaml" if args.profile == "medium" else "model_small.yaml"
        )
    y = load_yaml(cfg_path)
    train_y = y.get("train", {})
    model_y = y.get("model", {})
    mode_b_y = y.get("mode_b", {})

    profile = args.profile
    n_min = args.n_min or train_y.get("n_min", 50 if profile == "small" else 100)
    n_max = args.n_max or train_y.get("n_max", 200 if profile == "small" else 1200)
    steps = args.steps if args.steps is not None else int(train_y.get("steps", 80))
    lr = args.lr if args.lr is not None else float(train_y.get("lr", 2e-4))
    device_s = args.device or train_y.get("device", "cpu")
    out = args.out or ROOT / "checkpoints" / (
        "packoflow_m.pt" if profile == "medium" else "packoflow_s.pt"
    )

    device = torch.device(
        device_s if device_s != "cuda" or torch.cuda.is_available() else "cpu"
    )
    model_kwargs = {
        k: model_y[k]
        for k in ("c_s", "c_v", "n_layers", "n_heads", "k", "cond_dim", "edge_dim", "time_dim", "n_rings")
        if k in model_y
    }
    model = build_packoflow(profile, **model_kwargs).to(device)
    n_params = model.count_parameters()
    print(f"{model.name} parameters: {n_params / 1e6:.2f}M  device={device}")

    flow_cfg = FlowTrainConfig(
        device=str(device),
        lambda_overlap=0.0 if device.type == "cpu" else 0.05,
        cfg_dropout=float(train_y.get("cfg_dropout", 0.15)),
        cfg_weight=float(train_y.get("cfg_weight", 2.0)),
        ode_steps=int(train_y.get("ode_steps", 24)),
        patch_t_frac=float(train_y.get("patch_t_frac", 0.20)),
        t_start_min=float(mode_b_y.get("t_start_min", 0.4)),
        t_start_max=float(mode_b_y.get("t_start_max", 0.8)),
        psi_threshold=float(mode_b_y.get("psi_threshold", 0.7)),
    )
    loss_fn = FlowMatchingLoss(model, flow_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    if args.n is not None:
        batch = args.batch or recommended_batch_size(args.n, profile)
        ds = SyntheticPackingDataset(args.n, size=max(64, batch * 8))
        dl = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate_pad)
        print(f"fixed-N training N={args.n} batch={batch}")
    else:
        # Multi-N: for CPU smoke use a sparse N list
        if device.type == "cpu" and profile == "medium":
            n_list = [100, 150, 200, 300]
            batch = args.batch or 2
        else:
            n_list = None
            batch = args.batch or int(train_y.get("batch_size", 8))
        ds = MultiNSyntheticDataset(n_min, n_max, size=max(128, batch * 32), n_list=n_list)
        sampler = FixedNBatchSampler(ds, batch_size=batch, drop_last=True)
        dl = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pad)
        print(f"multi-N training N∈[{n_min},{n_max}] batch={batch} choices={ds.n_choices[:12]}...")

    losses = []
    step = 0
    while step < steps:
        for batch_data in dl:
            u0 = batch_data["u0"].to(device)
            u1 = batch_data["u1"].to(device)
            q = batch_data["q"].to(device)
            loss = loss_fn(u0, u1, batch_data["n"], q, batch_data["d_ref"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
            if step % 20 == 0 or step == 1:
                print(f"step {step}/{steps} loss={losses[-1]:.4f} N={batch_data['n']}")
            if step >= steps:
                break

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "losses": losses,
            "profile": profile,
            "n_params": n_params,
            "config": y,
        },
        out,
    )
    print(f"final loss={losses[-1]:.4f} (start={losses[0]:.4f})")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
