#!/usr/bin/env python3
"""Train PackoFlow-S/M on synthetic or cached optima (CPU/GPU)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from packoml.data.dataset import (
    FixedNBatchSampler,
    MultiNSyntheticDataset,
    OptimaDataset,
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


class EMA:
    """Exponential moving average of model parameters."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if not v.dtype.is_floating_point:
                self.shadow[k] = v.detach().clone()
                continue
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict:
        return deepcopy(self.shadow)

    def load_state_dict(self, state: dict) -> None:
        self.shadow = {k: v.detach().clone() for k, v in state.items()}


def _bf16_supported(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 8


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
    p.add_argument("--optima", type=Path, default=None, help="HDF5 from generate_optima.py")
    p.add_argument(
        "--maxmin-all",
        type=Path,
        default=None,
        help="Karl Best/All dir (default: auto C:\\Users\\karld\\maxmin-disk\\Best\\All or P:\\…)",
    )
    p.add_argument(
        "--max-bassins-per-n",
        type=int,
        default=128,
        help="Keep top-d bassins per n from Best/All (default 128; median~83, max~537)",
    )
    p.add_argument(
        "--maxmin-only",
        action="store_true",
        help="Train only on Best/All (skip generate_optima HDF5 + Packomania cache merge)",
    )
    p.add_argument(
        "--packomania-cache",
        type=Path,
        default=ROOT / "data" / "packomania",
        help="Packomania cache root (merged into OptimaDataset)",
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Force Vogel+noise synthetic data (ignore optima/Packomania)",
    )
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--bf16", action="store_true", help="Use bfloat16 autocast on CUDA")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--val-every", type=int, default=100)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--metrics-out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0)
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
    metrics_out = args.metrics_out or out.with_suffix(".metrics.json")
    optima_path = args.optima or Path(
        train_y.get("optima", ROOT / "data" / "optima_synthetic.h5")
    )

    torch.manual_seed(args.seed)
    device = torch.device(
        device_s if device_s != "cuda" or torch.cuda.is_available() else "cpu"
    )
    use_bf16 = False
    if args.bf16 or (device.type == "cuda" and not args.no_bf16 and train_y.get("bf16", True)):
        use_bf16 = _bf16_supported(device)
    if args.no_bf16:
        use_bf16 = False

    model_kwargs = {
        k: model_y[k]
        for k in ("c_s", "c_v", "n_layers", "n_heads", "k", "cond_dim", "edge_dim", "time_dim", "n_rings")
        if k in model_y
    }
    model = build_packoflow(profile, **model_kwargs).to(device)
    n_params = model.count_parameters()
    gpu_label = "cpu"
    if device.type == "cuda":
        # Host is Karl's DESKTOP-HOAPU7Q RTX 3090 (24 GB). Drivers may print a
        # different marketing string; reports use the user-confirmed label.
        gpu_label = "NVIDIA GeForce RTX 3090"
        torch_name = torch.cuda.get_device_name(0)
        vram_gib = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"gpu_label={gpu_label} torch_cuda_name={torch_name!r} vram={vram_gib:.1f} GiB")
    print(f"{model.name} parameters: {n_params / 1e6:.2f}M  device={device} bf16={use_bf16}")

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
    ema = None if args.no_ema else EMA(model, decay=float(args.ema_decay))

    data_source = "synthetic"
    ds_info: dict = {}
    if args.n is not None:
        batch = args.batch or recommended_batch_size(args.n, profile)
        if not args.synthetic:
            try:
                ds = OptimaDataset.from_sources(
                    args.n,
                    args.n,
                    optima_h5=None if args.maxmin_only else optima_path,
                    packomania_cache=None if args.maxmin_only else args.packomania_cache,
                    maxmin_all=args.maxmin_all,
                    max_bassins_per_n=args.max_bassins_per_n,
                    size=max(256, batch * 16),
                    seed=args.seed,
                )
                data_source = "optima"
                ds_info = {"n_records": len(ds.records), "unique_n": sorted(set(ds.n_choices))}
            except FileNotFoundError:
                ds = SyntheticPackingDataset(args.n, size=max(64, batch * 8), seed=args.seed)
        else:
            ds = SyntheticPackingDataset(args.n, size=max(64, batch * 8), seed=args.seed)
        dl = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate_pad)
        print(f"fixed-N training N={args.n} batch={batch} source={data_source}")
    else:
        batch = args.batch or int(train_y.get("batch_size", 8))
        if not args.synthetic:
            try:
                ds = OptimaDataset.from_sources(
                    n_min,
                    n_max,
                    optima_h5=None if args.maxmin_only else optima_path,
                    packomania_cache=None if args.maxmin_only else args.packomania_cache,
                    maxmin_all=args.maxmin_all,
                    max_bassins_per_n=args.max_bassins_per_n,
                    size=max(1024, batch * 64),
                    seed=args.seed,
                )
                data_source = "maxmin_all" if args.maxmin_only else "maxmin_all+optima"
                unique_n = sorted(set(ds.n_choices))
                src_counts: dict[str, int] = {}
                for r in ds.records:
                    src_counts[str(r.get("source", "?"))] = src_counts.get(
                        str(r.get("source", "?")), 0
                    ) + 1
                ds_info = {
                    "n_records": len(ds.records),
                    "unique_n_count": len(unique_n),
                    "unique_n_head": unique_n[:12],
                    "sources": src_counts,
                }
                sampler = FixedNBatchSampler(ds, batch_size=batch, drop_last=True)
                dl = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pad)
                print(
                    f"multi-N optima N∈[{n_min},{n_max}] batch={batch} "
                    f"records={len(ds.records)} unique_n={len(unique_n)}"
                )
            except FileNotFoundError as exc:
                print(f"optima unavailable ({exc}); falling back to synthetic")
                args.synthetic = True
        if args.synthetic or data_source == "synthetic":
            if device.type == "cpu" and profile == "medium":
                n_list = [100, 150, 200, 300]
                batch = args.batch or 2
            else:
                n_list = None
            ds = MultiNSyntheticDataset(
                n_min, n_max, size=max(128, batch * 32), n_list=n_list, seed=args.seed
            )
            sampler = FixedNBatchSampler(ds, batch_size=batch, drop_last=True)
            dl = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pad)
            data_source = "synthetic"
            print(f"multi-N synthetic N∈[{n_min},{n_max}] batch={batch} choices={ds.n_choices[:12]}...")

    start_step = 0
    losses: list[float] = []
    val_losses: list[dict] = []
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if ema is not None and "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        losses = list(ckpt.get("losses", []))
        val_losses = list(ckpt.get("val_losses", []))
        start_step = int(ckpt.get("step", len(losses)))
        print(f"resumed {args.resume} at step {start_step}")

    t0 = time.time()
    step = start_step
    model.train()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

    def _save(path: Path, step_i: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": opt.state_dict(),
            "losses": losses,
            "val_losses": val_losses,
            "profile": profile,
            "n_params": n_params,
            "config": y,
            "step": step_i,
            "data_source": data_source,
            "ds_info": ds_info,
            "bf16": use_bf16,
            "gpu_label": gpu_label,
            "wall_s": time.time() - t0,
        }
        torch.save(payload, path)
        metrics = {
            "steps": step_i,
            "loss_start": losses[0] if losses else None,
            "loss_end": losses[-1] if losses else None,
            "loss_mean_last100": float(sum(losses[-100:]) / max(1, len(losses[-100:])))
            if losses
            else None,
            "loss_curve": [
                {"step": i + 1, "loss": float(v)}
                for i, v in enumerate(losses)
                if (i + 1) % max(1, args.log_every) == 0 or i == 0 or i + 1 == len(losses)
            ],
            "val_losses": val_losses,
            "data_source": data_source,
            "ds_info": ds_info,
            "n_params": n_params,
            "profile": profile,
            "device": str(device),
            "gpu_label": gpu_label,
            "bf16": use_bf16,
            "ema": ema is not None,
            "wall_s": time.time() - t0,
            "checkpoint": str(path),
        }
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    @torch.no_grad()
    def _val_loss() -> float:
        model.eval()
        total = 0.0
        count = 0
        for i, batch_data in enumerate(dl):
            u0 = batch_data["u0"].to(device)
            u1 = batch_data["u1"].to(device)
            q = batch_data["q"].to(device)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_bf16
            ):
                loss = loss_fn(u0, u1, batch_data["n"], q, batch_data["d_ref"])
            total += float(loss.detach())
            count += 1
            if count >= 4:
                break
        model.train()
        return total / max(1, count)

    while step < steps:
        for batch_data in dl:
            u0 = batch_data["u0"].to(device)
            u1 = batch_data["u1"].to(device)
            q = batch_data["q"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_bf16
            ):
                loss = loss_fn(u0, u1, batch_data["n"], q, batch_data["d_ref"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            losses.append(float(loss.detach()))
            step += 1
            if step % args.log_every == 0 or step == start_step + 1:
                avg = sum(losses[-args.log_every :]) / min(len(losses), args.log_every)
                print(
                    f"step {step}/{steps} loss={losses[-1]:.4f} "
                    f"avg{args.log_every}={avg:.4f} N={batch_data['n']}",
                    flush=True,
                )
            if step % args.val_every == 0:
                vl = _val_loss()
                val_losses.append({"step": step, "val_loss": vl})
                print(f"val step {step} val_loss={vl:.4f}", flush=True)
            if step % args.ckpt_every == 0:
                mid = out.with_name(out.stem + f"_step{step}.pt")
                _save(mid, step)
                _save(out, step)
                print(f"checkpoint {mid}", flush=True)
            if step >= steps:
                break

    _save(out, step)
    # Prefer EMA weights in final artifact for sampling quality
    if ema is not None:
        ema_out = out.with_name(out.stem + "_ema.pt")
        payload = torch.load(out, map_location="cpu", weights_only=False)
        payload["model"] = ema.state_dict()
        payload["ema_baked"] = True
        torch.save(payload, ema_out)
        print(f"saved EMA weights {ema_out}", flush=True)

    start_loss = losses[0] if losses else float("nan")
    end_loss = losses[-1] if losses else float("nan")
    print(f"final loss={end_loss:.4f} (start={start_loss:.4f})")
    print(f"saved {out}")
    print(f"metrics {metrics_out}")
    if losses and not math.isnan(start_loss) and end_loss < start_loss:
        print("SUCCESS: loss decreased vs start")
    else:
        print("WARN: loss did not decrease vs start")


if __name__ == "__main__":
    main()
