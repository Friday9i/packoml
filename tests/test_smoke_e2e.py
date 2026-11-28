"""End-to-end smoke: train briefly, sample+refine, certify."""

from pathlib import Path

import numpy as np
import torch

from packoml.data.dataset import SyntheticPackingDataset, collate_pad
from packoml.model.equivariant_gt import PackoFlowS
from packoml.model.flow_matching import FlowMatchingLoss, FlowTrainConfig, PackoFlowSampler
from packoml.data.normalize import coords_from_unit_disk, radius_from_unit_disk
from packoml.refiner.certify import check_no_overlaps
from packoml.refiner.fire_f32 import RefineConfig, refine_batch_stage1
from packoml.refiner.polish_f64 import polish_stage2


def test_e2e_loss_decreases_and_refine_certifies():
    device = torch.device("cpu")
    for n in (50, 80):
        model = PackoFlowS(c_s=64, c_v=16, n_layers=2, n_heads=2).to(device)
        ds = SyntheticPackingDataset(n, size=32)
        batch = collate_pad([ds[i] for i in range(8)])
        loss_fn = FlowMatchingLoss(model, FlowTrainConfig(lambda_overlap=0.0))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(25):
            u0 = batch["u0"].to(device)
            u1 = batch["u1"].to(device)
            q = batch["q"].to(device)
            loss = loss_fn(u0, u1, n, q, batch["d_ref"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

        sampler = PackoFlowSampler(model, FlowTrainConfig(ode_steps=8))
        u = sampler.sample(n, batch=1, device=device)
        x, _ = coords_from_unit_disk(u[0].detach().cpu().numpy(), radius_from_unit_disk(u[0].cpu().numpy()))
        x, r = refine_batch_stage1(x, n, cfg=RefineConfig(device="cpu", steps_per_phase=15, n_phases=4))
        x, r = polish_stage2(x, r)
        assert check_no_overlaps(x, r, tol=1e-8)
        assert r > 0