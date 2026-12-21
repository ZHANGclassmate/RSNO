#!/usr/bin/env python3
"""Train a real 3-layer Parity-Exact RSNO (1 -> 4 -> 4 -> 1) on 1D Potential KS for deep-network OpenFHE validation."""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))

from ks_neumann_solver import PotentialKSSolverDCT, compute_vpt_and_spectrum
from train_rsno_ks import ParityExactRSNOLayer, fit_tanh_cubic


class ParityExactRSNO3L(nn.Module):
    def __init__(self, s=256, k_res=32, c_mid=4, c_even_wide=16, c_odd_wide=16, L=50.0, dt_sample=0.5):
        super().__init__()
        poly_c = fit_tanh_cubic(2.5)
        self.layer1 = ParityExactRSNOLayer(1, c_mid, s, k_res, c_even_wide, c_odd_wide, poly_c, L, dt_sample, is_first_layer=True)
        self.layer2 = ParityExactRSNOLayer(c_mid, c_mid, s, k_res, c_even_wide, c_odd_wide, poly_c, L, dt_sample, is_first_layer=False)
        self.layer3 = ParityExactRSNOLayer(c_mid, 1, s, k_res, c_even_wide, c_odd_wide, poly_c, L, dt_sample, is_first_layer=False)

    def forward(self, x: torch.Tensor, sigma_mode: float = 0.0):
        v0 = x.unsqueeze(1)
        v1, pen1, max1 = self.layer1(v0, sigma_mode=sigma_mode)
        v2, pen2, max2 = self.layer2(v1, sigma_mode=sigma_mode)
        v3, pen3, max3 = self.layer3(v2, sigma_mode=sigma_mode)
        return v3.squeeze(1), pen1 + pen2 + pen3, torch.maximum(torch.maximum(max1, max2), max3)

    def rollout(self, x0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [x0]
        cur = x0
        max_act_all = 0.0
        for _ in range(n_steps):
            cur, _, ma = self.forward(cur, sigma_mode=sigma_mode)
            preds.append(cur)
            vm = float(ma.item())
            if not np.isfinite(vm):
                max_act_all = float("inf")
            elif np.isfinite(max_act_all):
                max_act_all = max(max_act_all, vm)
        return torch.stack(preds, dim=1), max_act_all


def export_layer(layer: ParityExactRSNOLayer):
    return {
        "c_in": layer.c_in,
        "c_out": layer.c_out,
        "s": layer.s,
        "k_res": layer.k_res,
        "c_even_wide": layer.c_even_wide,
        "c_odd_wide": layer.c_odd_wide,
        "poly_c": layer.poly_c.detach().cpu().numpy().tolist(),
        "R": layer.get_R_eff().detach().cpu().numpy().tolist(),
        "W_even_up": layer.W_even_up.detach().cpu().numpy().tolist(),
        "b_e": layer.b_e.detach().cpu().numpy().tolist(),
        "W_even_down": layer.W_even_down.detach().cpu().numpy().tolist(),
        "gamma_e": layer.gamma_e.detach().cpu().numpy().tolist(),
        "W_odd_up": layer.W_odd_up.detach().cpu().numpy().tolist(),
        "W_odd_down": layer.W_odd_down.detach().cpu().numpy().tolist(),
        "gamma_o": layer.gamma_o.detach().cpu().numpy().tolist(),
        "b_out": layer.b_out.detach().cpu().numpy().tolist(),
    }


def main():
    t0 = time.time()
    data = np.load(os.path.join(SCRIPT_DIR, "data", "ks_s256_L50_dt05.npz"))
    train_np, val_np, test_np = data["train"], data["val"], data["test"]
    u_scale = float(data["u_scale"])
    lambda1 = float(data["lambda1"])
    s = int(data["s"])
    L = float(data["L"])
    dt_sample = float(data["dt_sample"])
    solver = PotentialKSSolverDCT(s=s, L=L, dt=0.05)

    torch.manual_seed(202603)
    model = ParityExactRSNO3L(s=s, k_res=32, c_mid=4, c_even_wide=16, c_odd_wide=16, L=L, dt_sample=dt_sample)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3-Layer RSNO (1->4->4->1): {n_params} trainable parameters", flush=True)

    train_t = torch.from_numpy((train_np / u_scale).astype(np.float32))
    val_t = torch.from_numpy((val_np / u_scale).astype(np.float32))

    j = np.arange(s, dtype=np.float64)
    k = np.arange(1, s, dtype=np.float64)
    omega = np.pi * k / L
    angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)
    D_deriv_T = torch.from_numpy((-(2.0 / s) * np.cos(angles) @ (np.sin(angles) * omega[None, :]).T).astype(np.float32))

    def step_loss(pred, target, pen):
        pred_dm = pred - pred.mean(dim=-1, keepdim=True)
        targ_dm = target - target.mean(dim=-1, keepdim=True)
        loss_h = torch.mean((pred_dm - targ_dm) ** 2)
        loss_hx = torch.mean((torch.matmul(pred_dm, D_deriv_T) - torch.matmul(targ_dm, D_deriv_T)) ** 2)
        loss_mean = torch.mean(pred.mean(dim=-1) ** 2)
        state_pen = torch.relu(torch.abs(pred) - 2.0).pow(2).mean()
        spec_reg = 1e-3 * sum(
            torch.relu(torch.abs(ly.get_R_eff()[:, :, 16:]) - 0.85).pow(2).mean()
            for ly in (model.layer1, model.layer2, model.layer3)
        )
        return loss_h + 0.5 * loss_hx + 0.05 * loss_mean + 0.1 * pen + 0.1 * state_pen + spec_reg

    def eval_val(sigma_eval=0.0):
        model.eval()
        with torch.no_grad():
            vp_roll, vmax = model.rollout(val_t[:, 0, :], n_steps=64, sigma_mode=sigma_eval)
            vp_dm = vp_roll - vp_roll.mean(dim=-1, keepdim=True)
            vt_dm = val_t[:, :65, :] - val_t[:, :65, :].mean(dim=-1, keepdim=True)
            nrmse64 = float(torch.sqrt(torch.mean((vp_dm - vt_dm) ** 2) / torch.mean(vt_dm ** 2)).item())
            return nrmse64, vmax

    # Stage A: 1-step warmup (80 epochs)
    X_1 = train_t[:, :-1, :].reshape(-1, s)
    Y_1 = train_t[:, 1:, :].reshape(-1, s)
    n_samples = X_1.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80, eta_min=3e-4)
    rng = np.random.default_rng(777)
    best_v, best_st = float("inf"), None
    for ep in range(1, 81):
        model.train()
        perm = rng.permutation(n_samples)
        for st_i in range(0, n_samples, 512):
            idx = perm[st_i : st_i + 512]
            opt.zero_grad()
            pred, pen, _ = model(X_1[idx], sigma_mode=0.0)
            loss = step_loss(pred, Y_1[idx], pen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 20 == 0:
            v64, vm = eval_val(0.0)
            print(f"[Stage A Ep {ep:2d}] val_64={v64:.4f}, max_act={vm:.3f}, t={time.time()-t0:.1f}s", flush=True)
            if np.isfinite(vm) and vm < 3.0 and v64 < best_v:
                best_v = v64
                best_st = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)

    # Stage B: Pushforward curriculum K = 4, 8, 16, 32
    for K, n_ep, lr in [(4, 30, 4e-4), (8, 30, 3e-4), (16, 40, 2e-4), (32, 40, 1e-4)]:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.2)
        max_start = train_t.shape[1] - K - 1
        for ep in range(1, n_ep + 1):
            model.train()
            starts = rng.integers(0, max_start + 1, size=train_t.shape[0])
            for b0 in range(0, train_t.shape[0], 32):
                b1 = b0 + 32
                cur = torch.stack([train_t[i, starts[i]] for i in range(b0, b1)], dim=0)
                opt.zero_grad()
                loss_tot = 0.0
                for step_k in range(1, K + 1):
                    targ = torch.stack([train_t[i, starts[i] + step_k] for i in range(b0, b1)], dim=0)
                    cur, pen, _ = model(cur, sigma_mode=1.5e-5)
                    loss_tot = loss_tot + step_loss(cur, targ, pen)
                loss_tot = loss_tot / K
                if torch.isfinite(loss_tot):
                    loss_tot.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
            sched.step()
            if ep == n_ep:
                v64, vm = eval_val(0.0)
                print(f"[Stage B K={K:2d} Ep {ep:2d}] val_64={v64:.4f}, max_act={vm:.3f}, t={time.time()-t0:.1f}s", flush=True)
                if np.isfinite(vm) and vm < 3.0 and v64 < best_v:
                    best_v = v64
                    best_st = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)

    model = model.double()
    model.eval()
    with torch.no_grad():
        x_test0 = torch.from_numpy(test_np[:, 0, :] / u_scale)
        roll_all, max_act = model.rollout(x_test0, n_steps=test_np.shape[1] - 1, sigma_mode=0.0)
        pred_phys = roll_all.numpy() * u_scale
    vpts = [compute_vpt_and_spectrum(solver, test_np[i], pred_phys[i], dt_sample, lambda1, threshold=0.4)["vpt_demeaned_phys"] for i in range(test_np.shape[0])]
    print(f"[3-Layer RSNO Plaintext float64] 16-traj VPT mean={np.mean(vpts):.2f}, med={np.median(vpts):.2f}, traj0={vpts[0]:.1f}, max_act={max_act:.3f}", flush=True)

    # Export verification arrays (6 trajs, 80 steps)
    n_ref_traj, n_ref_steps = 6, 80
    dm_rms_norm, hx_rms_norm = [], []
    for i in range(n_ref_traj):
        tp = test_np[i, : n_ref_steps + 1]
        dm = tp - tp.mean(axis=-1, keepdims=True)
        dm_rms_norm.append(float(np.sqrt(np.mean(np.sum(dm ** 2, axis=-1)))))
        hx = np.array([solver.derivative_hx(solver.phys_to_dct(tp[t])) for t in range(tp.shape[0])])
        hx_rms_norm.append(float(np.sqrt(np.mean(np.sum(hx ** 2, axis=-1)))))

    with torch.no_grad():
        x_ref0 = torch.from_numpy(test_np[:n_ref_traj, 0, :] / u_scale)
        step1_out, _, _ = model(x_ref0, sigma_mode=0.0)
        roll_ref, _ = model.rollout(x_ref0, n_steps=n_ref_steps, sigma_mode=0.0)
        v1_mid, _, _ = model.layer1(x_ref0.unsqueeze(1), sigma_mode=0.0)

    out_obj = {
        "meta": {
            "s": s, "L": L, "dt_sample": dt_sample, "u_scale": u_scale, "lambda1": lambda1,
            "k_res": 32, "c_mid": 4, "c_even_wide": 16, "c_odd_wide": 16, "n_layers": 3,
            "trainable_params": n_params, "pt_16traj_vpt_mean": float(np.mean(vpts)),
        },
        "layer1": export_layer(model.layer1),
        "layer2": export_layer(model.layer2),
        "layer3": export_layer(model.layer3),
        "verification": {
            "n_traj": n_ref_traj,
            "n_steps": n_ref_steps,
            "dm_rms_norm": dm_rms_norm,
            "hx_rms_norm": hx_rms_norm,
            "true_phys": test_np[:n_ref_traj, : n_ref_steps + 1, :].tolist(),
            "x_norm_init": x_ref0.numpy().tolist(),
            "step1_mid_norm": v1_mid.numpy().tolist(),
            "step1_out_norm": step1_out.numpy().tolist(),
            "rollout_norm": roll_ref.numpy().tolist(),
        },
    }
    out_path = os.path.join(SCRIPT_DIR, "weights", "rsno_ks_3layer_s256.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out_obj, f)
    print(f"Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
