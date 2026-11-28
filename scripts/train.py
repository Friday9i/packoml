#!/usr/bin/env python3
"""Train PackoFlow-S on synthetic or cached optima (CPU/GPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.dataset import SyntheticPackingDataset, collate_pad
from packoml.model.equivariant_gt import PackoFlowS
from packoml.model.flow_matching import FlowMatchingLoss, FlowTrainConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "packoflow_s.pt")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = PackoFlowS().to(device)
    print(f"PackoFlow-S parameters: {model.count_parameters() / 1e6:.2f}M")

    ds = SyntheticPackingDataset(args.n, size=max(64, args.batch * 8))
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate_pad)
    loss_fn = FlowMatchingLoss(
        model, FlowTrainConfig(device=str(device), lambda_overlap=0.0)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    losses = []
    step = 0
    while step < args.steps:
        for batch in dl:
            u0 = batch["u0"].to(device)
            u1 = batch["u1"].to(device)
            q = batch["q"].to(device)
            loss = loss_fn(u0, u1, batch["n"], q, batch["d_ref"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            step += 1
            if step >= args.steps:
                break

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "losses": losses, "n": args.n}, args.out)
    print(f"final loss={losses[-1]:.4f} (start={losses[0]:.4f})")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()