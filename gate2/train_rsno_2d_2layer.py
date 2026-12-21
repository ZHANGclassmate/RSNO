#!/usr/bin/env python3
"""Train a real 2-layer RSNO-2D (two sequential 2->4->2 layers per step) on 64x64 orthotropic cardiac sheets."""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from cardiac_2d_solver import AnisotropicCardiacAP2D
from train_rsno_2d_cardiac_v2 import ModeCompressedRSNO2Dv2, evaluate_cardiac


class ModeCompressedRSNO2DTwoLayer(nn.Module):
    def __init__(self, r_y=10, k_x=32, C_spec=4, use_hoo=False):
        super().__init__()
        self.layer1 = ModeCompressedRSNO2Dv2(
            H=64, W=64, C=2, C_spec=C_spec, r_y=r_y, k_x=k_x,
            c_even_wide=20, c_eq_wide=20, c_odd_wide=8, use_hoo=use_hoo, c_oo_wide=8,
        )
        self.layer2 = ModeCompressedRSNO2Dv2(
            H=64, W=64, C=2, C_spec=C_spec, r_y=r_y, k_x=k_x,
            c_even_wide=20, c_eq_wide=20, c_odd_wide=8, use_hoo=use_hoo, c_oo_wide=8,
        )
        # Milder residual scaling on layer2 so 2-layer composition starts stable
        with torch.no_grad():
            self.layer2.gamma_e.mul_(0.5)
            self.layer2.gamma_eq.mul_(0.5)

    def to_exact_double(self):
        self.layer1.to_exact_double()
        self.layer2.to_exact_double()
        return self

    def forward_step(self, v_in: torch.Tensor, sigma_mode: float = 0.0):
        v1, bp1, ma1 = self.layer1.forward_step(v_in, sigma_mode=sigma_mode)
        v2, bp2, ma2 = self.layer2.forward_step(v1, sigma_mode=sigma_mode)
        return v2, bp1 + bp2, torch.maximum(ma1, ma2)

    def rollout(self, v0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [v0]
        cur = v0
        max_act_all = 0.0
        for _ in range(n_steps):
            cur, _, ma = self.forward_step(cur, sigma_mode=sigma_mode)
            preds.append(cur)
            val = float(ma.item())
            if not np.isfinite(val):
                max_act_all = float("inf")
            elif np.isfinite(max_act_all):
                max_act_all = max(max_act_all, val)
        return torch.stack(preds, dim=1), max_act_all


def pack_layer_json(mdl_layer, ch_scale, x_init_t, step1_t, rollout_t, test_np, n_ver, n_ver_steps):
    weights_dict = {name: p.detach().cpu().numpy().tolist() for name, p in mdl_layer.named_parameters()}
    weights_dict["poly_c"] = mdl_layer.poly_c.detach().cpu().numpy().tolist()
    n_par = sum(p.numel() for p in mdl_layer.parameters() if p.requires_grad)
    return {
        "meta": {
            "H": 64, "W": 64, "C": 2, "C_spec": mdl_layer.C_spec,
            "r_y": mdl_layer.r_y, "k_x": mdl_layer.k_x,
            "c_even_wide": mdl_layer.c_even_wide, "c_eq_wide": mdl_layer.c_eq_wide,
            "c_odd_wide": mdl_layer.c_odd_wide, "use_hoo": mdl_layer.use_hoo,
            "c_oo_wide": mdl_layer.c_oo_wide, "Lx": 40.0, "Ly": 40.0,
            "dt_sample": 1.0, "ch_scale": ch_scale.tolist(), "trainable_params": n_par,
        },
        "weights": weights_dict,
        "verification": {
            "n_traj": n_ver,
            "n_steps": n_ver_steps,
            "x_norm_init": x_init_t.numpy().tolist(),
            "step1_out_norm": step1_t.numpy().tolist(),
            "rollout_norm": rollout_t.numpy().tolist(),
            "true_phys": test_np[:n_ver, : n_ver_steps + 1].astype(np.float64).tolist(),
        },
    }


def main():
    t0 = time.time()
    d = np.load(os.path.join(SCRIPT_DIR, "data", "cardiac_ap_64x64.npz"))
    ch_scale = np.array([1.0, 2.5], dtype=np.float32)
    sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)

    train0 = (torch.from_numpy(d["train0"]).float() / sc_t).transpose(-2, -1).contiguous()
    val0 = (torch.from_numpy(d["val0"]).float() / sc_t).transpose(-2, -1).contiguous()
    test0_np = d["test0"]
    solver0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=0.0, dt=0.02)

    torch.manual_seed(202602)
    model = ModeCompressedRSNO2DTwoLayer(r_y=10, k_x=32, C_spec=4, use_hoo=False)
    n_tot = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"2-Layer RSNO-2D: {n_tot} trainable parameters", flush=True)

    def compute_loss(pred_seq, target, bp, w_r=18.0, w_gr=2.5):
        lv = torch.mean((pred_seq[:, :, 0] - target[:, :, 0]) ** 2)
        lr_ = torch.mean((pred_seq[:, :, 1] - target[:, :, 1]) ** 2)
        gx_v = torch.mean(((pred_seq[:, :, 0, :, 1:] - pred_seq[:, :, 0, :, :-1]) - (target[:, :, 0, :, 1:] - target[:, :, 0, :, :-1])) ** 2)
        gy_v = torch.mean(((pred_seq[:, :, 0, 1:, :] - pred_seq[:, :, 0, :-1, :]) - (target[:, :, 0, 1:, :] - target[:, :, 0, :-1, :])) ** 2)
        gx_r = torch.mean(((pred_seq[:, :, 1, :, 1:] - pred_seq[:, :, 1, :, :-1]) - (target[:, :, 1, :, 1:] - target[:, :, 1, :, :-1])) ** 2)
        gy_r = torch.mean(((pred_seq[:, :, 1, 1:, :] - pred_seq[:, :, 1, :-1, :]) - (target[:, :, 1, 1:, :] - target[:, :, 1, :-1, :])) ** 2)
        basin = (
            torch.relu(pred_seq[:, :, 0] - 1.03).pow(2).mean()
            + torch.relu(-0.04 - pred_seq[:, :, 0]).pow(2).mean()
            + torch.relu(pred_seq[:, :, 1] - 0.96).pow(2).mean()
            + torch.relu(-0.04 - pred_seq[:, :, 1]).pow(2).mean()
        )
        return lv + w_r * lr_ + 0.4 * (gx_v + gy_v) + w_gr * (gx_r + gy_r) + 0.25 * bp + 0.5 * basin

    rng = np.random.default_rng(100)
    x_all = train0[:, :-1].reshape(-1, 2, 64, 64)
    y_all = train0[:, 1:].reshape(-1, 2, 64, 64)
    opt_w = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-5)
    for _ in range(40):
        model.train()
        idx_w = rng.integers(0, x_all.shape[0], size=64)
        opt_w.zero_grad()
        pred_w, bp_w, _ = model.forward_step(x_all[idx_w], sigma_mode=0.0)
        loss_w = compute_loss(pred_w.unsqueeze(1), y_all[idx_w].unsqueeze(1), bp_w)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_w.step()

    best_score, best_state = 1e9, None
    epochs = 180
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    n_tr = train0.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        H_roll = 4 if ep <= 50 else (10 if ep <= 120 else 20)
        perm = rng.permutation(n_tr)
        for s_idx in range(0, n_tr, 8):
            idx = perm[s_idx : s_idx + 8]
            t_start = int(rng.integers(0, 21 - H_roll)) if H_roll < 20 else 0
            x_cur = train0[idx, t_start]
            target = train0[idx, t_start + 1 : t_start + 1 + H_roll]
            opt.zero_grad()
            preds, b_pen = [], 0.0
            sig = 8e-5 if ep > 40 else 0.0
            for _ in range(H_roll):
                x_cur, bp, _ = model.forward_step(x_cur, sigma_mode=sig)
                preds.append(x_cur)
                b_pen = b_pen + bp
            loss = compute_loss(torch.stack(preds, dim=1), target, b_pen / H_roll)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
                opt.step()
        sched.step()
        if ep % 30 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp, ma = model.rollout(val0[:, 0], n_steps=20, sigma_mode=0.0)
                nv = float((torch.linalg.norm(vp[:, :, 0] - val0[:, :, 0]) / torch.linalg.norm(val0[:, :, 0])).item())
                nr = float((torch.linalg.norm(vp[:, :, 1] - val0[:, :, 1]) / torch.linalg.norm(val0[:, :, 1])).item())
                print(f"[2L-2D ep={ep:3d} H={H_roll:2d}] val_V={nv:.4f} val_r={nr:.4f} max_act={ma:.3f} t={time.time()-t0:.1f}s", flush=True)
                if np.isfinite(nv + nr) and ma < 2.35 and (nv + nr) < best_score:
                    best_score = nv + nr
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)

    model.to_exact_double()
    _, summary = evaluate_cardiac(model, solver0, test0_np[:6], ch_scale, 1.0, sigma_mode=0.0, tag="rsno2d_2layer_theta0_N6")

    n_ver, n_ver_steps = 6, 10
    sc_f64 = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x_init_t = (torch.from_numpy(test0_np[:n_ver, 0]).double() / sc_f64).transpose(-2, -1).contiguous()
        step1_t, _, _ = model.forward_step(x_init_t, sigma_mode=0.0)
        rollout_t, _ = model.rollout(x_init_t, n_steps=n_ver_steps, sigma_mode=0.0)

    p1 = os.path.join(SCRIPT_DIR, "weights", "rsno_2d_2layer_L1.json")
    p2 = os.path.join(SCRIPT_DIR, "weights", "rsno_2d_2layer_L2.json")
    os.makedirs(os.path.dirname(p1), exist_ok=True)
    with open(p1, "w") as f:
        json.dump(pack_layer_json(model.layer1, ch_scale, x_init_t, step1_t, rollout_t, test0_np, n_ver, n_ver_steps), f)
    with open(p2, "w") as f:
        json.dump(pack_layer_json(model.layer2, ch_scale, x_init_t, step1_t, rollout_t, test0_np, n_ver, n_ver_steps), f)
    print(f"Saved {p1} and {p2} in {time.time()-t0:.1f}s | summary={summary}", flush=True)


if __name__ == "__main__":
    main()
