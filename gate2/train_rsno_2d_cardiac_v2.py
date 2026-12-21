#!/usr/bin/env python3
"""
Train and evaluate mode-compressed parity-exact 2D RSNO on 64x64 anisotropic cardiac tissue sheets.

Architecture and training features:
  1. Balanced voltage-recovery loss weighting (fixes the ~92x gradient starvation on r_norm = r / 2.5
     while preserving ch_scale=[1.0, 2.5] so both channels stay strictly within CKKS [-1, 1] boot bounds).
  2. Adds the missing odd-odd parity subspace h_oo = S_syn_y @ H_odd (sin(k_x x) * sin(k_y y), exact parity
     of oblique cross-diffusion 2 * D_xy * V_xy) with ZERO extra OpenFHE HalfEnc/HalfDec calls.
  3. Runs paired theta=30 deg rotated-fiber ablation (WITHOUT h_oo vs WITH h_oo) and checks calibrated
     8-trajectory theta=0 deg accuracy under real 8.15-bit mode noise (sigma = 1.284e-4).
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cardiac_2d_solver import (
    AnisotropicCardiacAP2D,
    compute_activation_time,
    compute_boundary_audit,
)


def fit_tanh_cubic(bound: float = 2.5) -> np.ndarray:
    z = np.linspace(-bound, bound, 2001)
    p = np.polyfit(z, np.tanh(z), 3)
    return np.array([0.0, float(p[2]), 0.0, float(p[0])], dtype=np.float64)


class ModeCompressedRSNO2Dv2(nn.Module):
    def __init__(
        self,
        H: int = 64,
        W: int = 64,
        C: int = 2,
        C_spec: int = 4,
        r_y: int = 10,
        k_x: int = 32,
        c_even_wide: int = 16,
        c_eq_wide: int = 16,
        c_odd_wide: int = 8,
        use_hoo: bool = True,
        c_oo_wide: int = 8,
        Lx: float = 40.0,
        Ly: float = 40.0,
    ):
        super().__init__()
        self.H = H
        self.W = W
        self.C = C
        self.C_spec = C_spec
        self.r_y = r_y
        self.k_x = k_x
        self.c_even_wide = c_even_wide
        self.c_eq_wide = c_eq_wide
        self.c_odd_wide = c_odd_wide
        self.use_hoo = use_hoo
        self.c_oo_wide = c_oo_wide

        self._init_buffers(dtype=torch.float32)

        rng = np.random.default_rng(42 + r_y * 10 + k_x)
        ky = np.arange(r_y, dtype=np.float64)
        kx = np.arange(k_x, dtype=np.float64)
        wy = np.pi * ky[:, None] / Ly
        wx = np.pi * kx[None, :] / Lx
        R_init = rng.standard_normal((C_spec, C, r_y, k_x)) * 0.02
        decay_v = np.exp(-0.25 * (1.0 * wy ** 2 + 0.25 * wx ** 2))
        R_init[0, 0] = decay_v
        R_init[1, 1] = np.exp(-0.02 * (wy ** 2 + wx ** 2))
        if C_spec >= 4:
            R_init[2, 0] = -0.5 * (1.0 * wy ** 2 + 0.25 * wx ** 2) * decay_v
            R_init[3, 0] = 0.25 * (1.0 - decay_v)
            R_init[3, 1] = 0.0
        self.R = nn.Parameter(torch.from_numpy(R_init).float())

        self.W_lin = nn.Parameter(torch.zeros((C, C_spec), dtype=torch.float32))

        self.W_even_up = nn.Parameter(torch.from_numpy(rng.standard_normal((c_even_wide, C_spec)) * 0.45).float())
        self.b_e = nn.Parameter(torch.zeros(c_even_wide, dtype=torch.float32))
        self.W_even_down = nn.Parameter(torch.from_numpy(rng.standard_normal((C, c_even_wide)) * 0.20).float())
        self.gamma_e = nn.Parameter(torch.full((C,), 0.12, dtype=torch.float32))

        self.W_eq_up = nn.Parameter(torch.from_numpy(rng.standard_normal((c_eq_wide, C_spec)) * 0.45).float())
        self.b_eq = nn.Parameter(torch.zeros(c_eq_wide, dtype=torch.float32))
        self.W_eq_down = nn.Parameter(torch.from_numpy(rng.standard_normal((C, c_eq_wide)) * 0.20).float())
        self.gamma_eq = nn.Parameter(torch.full((C,), 0.12, dtype=torch.float32))

        self.W_ox_up = nn.Parameter(torch.from_numpy(rng.standard_normal((c_odd_wide, C_spec)) * 0.30).float())
        self.W_ox_down = nn.Parameter(torch.from_numpy(rng.standard_normal((C, c_odd_wide)) * 0.20).float())
        self.gamma_ox = nn.Parameter(torch.full((C,), 0.02, dtype=torch.float32))

        self.W_oy_up = nn.Parameter(torch.from_numpy(rng.standard_normal((c_odd_wide, C_spec)) * 0.30).float())
        self.W_oy_down = nn.Parameter(torch.from_numpy(rng.standard_normal((C, c_odd_wide)) * 0.20).float())
        self.gamma_oy = nn.Parameter(torch.full((C,), 0.02, dtype=torch.float32))

        if self.use_hoo:
            self.W_lin_oo = nn.Parameter(torch.zeros((C, C_spec), dtype=torch.float32))
            self.W_oo_up = nn.Parameter(torch.from_numpy(rng.standard_normal((c_oo_wide, C_spec)) * 0.30).float())
            self.W_oo_down = nn.Parameter(torch.from_numpy(rng.standard_normal((C, c_oo_wide)) * 0.20).float())
            self.gamma_oo = nn.Parameter(torch.full((C,), 0.02, dtype=torch.float32))

        self.b_out = nn.Parameter(torch.zeros(C, dtype=torch.float32))

    def _init_buffers(self, dtype=torch.float32):
        H, W, r_y, k_x = self.H, self.W, self.r_y, self.k_x
        y = np.arange(H, dtype=np.float64)
        ky = np.arange(r_y, dtype=np.float64)
        ang_y = np.pi * np.outer(2.0 * y + 1.0, ky) / (2.0 * H)
        D_fwd_y = ((1.0 / H) * np.cos(ang_y).T).copy()
        C_syn_y = (2.0 * np.cos(ang_y)).copy()
        C_syn_y[:, 0] = 1.0
        S_syn_y = (2.0 * np.sin(ang_y)).copy()

        x = np.arange(W, dtype=np.float64)
        kx = np.arange(k_x, dtype=np.float64)
        ang_x = np.pi * np.outer(2.0 * x + 1.0, kx) / (2.0 * W)
        D_fwd_x_T = ((1.0 / W) * np.cos(ang_x)).copy()
        C_syn_x_T = (2.0 * np.cos(ang_x).T).copy()
        C_syn_x_T[0, :] = 1.0
        S_syn_x_T = (2.0 * np.sin(ang_x).T).copy()

        pc = fit_tanh_cubic(2.5)
        bufs = {
            "D_fwd_y": D_fwd_y,
            "C_syn_y": C_syn_y,
            "S_syn_y": S_syn_y,
            "D_fwd_x_T": D_fwd_x_T,
            "C_syn_x_T": C_syn_x_T,
            "S_syn_x_T": S_syn_x_T,
            "poly_c": pc,
        }
        for name, arr in bufs.items():
            t = torch.from_numpy(arr).to(dtype)
            if hasattr(self, name):
                getattr(self, name).data = t
            else:
                self.register_buffer(name, t)

    def to_exact_double(self):
        self.double()
        self._init_buffers(dtype=torch.float64)
        return self

    def forward_step(self, v_in: torch.Tensor, sigma_mode: float = 0.0):
        B, C, H, W = v_in.shape
        Cs = self.C_spec
        HW = H * W
        y_in = torch.matmul(self.D_fwd_y, v_in.reshape(B * C, H, W)).reshape(B, C, self.r_y, W)
        m = torch.matmul(y_in, self.D_fwd_x_T)
        if sigma_mode > 0.0:
            m = m + sigma_mode * torch.randn_like(m)
        rk = self.r_y * self.k_x
        m_flat = m.permute(2, 3, 0, 1).contiguous().reshape(rk, B, C)
        R_flat = self.R.permute(2, 3, 1, 0).contiguous().reshape(rk, C, Cs)
        u_hat = torch.bmm(m_flat, R_flat).reshape(self.r_y, self.k_x, B, Cs).permute(2, 3, 0, 1).contiguous()
        H_even = torch.matmul(u_hat, self.C_syn_x_T)
        H_odd = torch.matmul(u_hat, self.S_syn_x_T)

        h_ee = torch.matmul(self.C_syn_y, H_even.reshape(B * Cs, self.r_y, W)).reshape(B, Cs, HW)
        h_eo = torch.matmul(self.C_syn_y, H_odd.reshape(B * Cs, self.r_y, W)).reshape(B, Cs, HW)
        h_oe = torch.matmul(self.S_syn_y, H_even.reshape(B * Cs, self.r_y, W)).reshape(B, Cs, HW)

        lin_res = torch.matmul(self.W_lin, h_ee)

        z_e = torch.matmul(self.W_even_up, h_ee) + self.b_e.view(1, -1, 1)
        c0, c1, c2, c3 = self.poly_c[0], self.poly_c[1], self.poly_c[2], self.poly_c[3]
        z_e2 = z_e * z_e
        a_e = c0 + c1 * z_e + c2 * z_e2 + c3 * (z_e2 * z_e)
        y_e = torch.matmul(self.W_even_down, a_e) * self.gamma_e.view(1, -1, 1)

        z_eq = torch.matmul(self.W_eq_up, h_ee) + self.b_eq.view(1, -1, 1)
        y_eq = torch.matmul(self.W_eq_down, z_eq * z_eq) * self.gamma_eq.view(1, -1, 1)

        z_ox = torch.matmul(self.W_ox_up, h_eo)
        y_ox = torch.matmul(self.W_ox_down, z_ox * z_ox) * self.gamma_ox.view(1, -1, 1)

        z_oy = torch.matmul(self.W_oy_up, h_oe)
        y_oy = torch.matmul(self.W_oy_down, z_oy * z_oy) * self.gamma_oy.view(1, -1, 1)

        delta_flat = lin_res + y_e + y_eq + y_ox + y_oy
        pen_terms = [
            torch.relu(torch.abs(z_e) - 1.25).pow(2).mean() + 2.0 * torch.relu(torch.abs(z_e) - 2.0).pow(2).mean(),
            torch.relu(torch.abs(z_eq) - 1.25).pow(2).mean() + 2.0 * torch.relu(torch.abs(z_eq) - 2.0).pow(2).mean(),
            torch.relu(torch.abs(z_ox) - 1.25).pow(2).mean() + 2.0 * torch.relu(torch.abs(z_ox) - 2.0).pow(2).mean(),
            torch.relu(torch.abs(z_oy) - 1.25).pow(2).mean() + 2.0 * torch.relu(torch.abs(z_oy) - 2.0).pow(2).mean(),
        ]
        max_list = [torch.abs(z_e).max(), torch.abs(z_eq).max(), torch.abs(z_ox).max(), torch.abs(z_oy).max()]

        if self.use_hoo:
            h_oo = torch.matmul(self.S_syn_y, H_odd.reshape(B * Cs, self.r_y, W)).reshape(B, Cs, HW)
            z_oo = torch.matmul(self.W_oo_up, h_oo)
            y_oo = torch.matmul(self.W_oo_down, z_oo * z_oo) * self.gamma_oo.view(1, -1, 1)
            delta_flat = delta_flat + torch.matmul(self.W_lin_oo, h_oo) + y_oo
            pen_terms.append(
                torch.relu(torch.abs(z_oo) - 1.25).pow(2).mean() + 2.0 * torch.relu(torch.abs(z_oo) - 2.0).pow(2).mean()
            )
            max_list.append(torch.abs(z_oo).max())

        delta = delta_flat.reshape(B, C, H, W) + self.b_out.view(1, -1, 1, 1)
        v_out = v_in + delta
        bound_pen = sum(pen_terms)
        max_act = torch.max(torch.stack(max_list))
        return v_out, bound_pen, max_act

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


def train_model(train_norm, val_norm, r_y=10, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=260, batch_size=8, tag="theta0_v2"):
    torch.manual_seed(2026)
    model = ModeCompressedRSNO2Dv2(
        H=64, W=64, C=2, C_spec=C_spec, r_y=r_y, k_x=k_x,
        c_even_wide=20, c_eq_wide=20, c_odd_wide=8, use_hoo=use_hoo, c_oo_wide=8
    )
    n_tr = train_norm.shape[0]
    rng = np.random.default_rng(100)
    t0 = time.time()

    def compute_loss(pred_seq, target, bp, w_r=6.0, w_gr=1.2):
        # pred_seq, target: (B, T, 2, H, W)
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

    # Stage 1: Brief 1-step warm-start (stops while rollout Jacobian stays < 1.35)
    best_score = 1e9
    best_state = None
    x_all = train_norm[:, :-1].reshape(-1, 2, 64, 64)
    y_all = train_norm[:, 1:].reshape(-1, 2, 64, 64)
    n_pairs = x_all.shape[0]
    opt_w = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=2e-5)
    for _ in range(warm_batches):
        model.train()
        idx_w = rng.integers(0, n_pairs, size=min(64, n_pairs))
        opt_w.zero_grad()
        pred_w, bp_w, _ = model.forward_step(x_all[idx_w], sigma_mode=0.0)
        loss_w = compute_loss(pred_w.unsqueeze(1), y_all[idx_w].unsqueeze(1), bp_w, w_r=20.0, w_gr=2.0)
        loss_w.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_w.step()
    model.eval()
    with torch.no_grad():
        val_w, ma_w = model.rollout(val_norm[:, 0], n_steps=20, sigma_mode=0.0)
        wnv = float((torch.linalg.norm(val_w[:, :, 0] - val_norm[:, :, 0]) / torch.linalg.norm(val_norm[:, :, 0])).item())
        wnr = float((torch.linalg.norm(val_w[:, :, 1] - val_norm[:, :, 1]) / torch.linalg.norm(val_norm[:, :, 1])).item())
        print(f"[{tag} warmstart {warm_batches}b] val_NRMSE_V={wnv:.4f} | val_NRMSE_r={wnr:.4f} | max_act={ma_w:.3f} | t={time.time()-t0:.1f}s", flush=True)
        if np.isfinite(wnv + wnr) and ma_w < 2.35:
            best_score = wnv + wnr
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Stage 2: Smooth rollout curriculum H = 4 -> 10 -> 20 with balanced r-loss
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)

    for ep in range(1, epochs + 1):
        model.train()
        if ep <= int(0.27 * epochs):
            H_roll, w_r_cur, w_gr_cur = 4, 16.0, 2.0
        elif ep <= int(0.58 * epochs):
            H_roll, w_r_cur, w_gr_cur = 10, 20.0, 2.5
        else:
            H_roll, w_r_cur, w_gr_cur = 20, 22.0, 3.0

        perm = rng.permutation(n_tr)
        for s_idx in range(0, n_tr, batch_size):
            idx = perm[s_idx : s_idx + batch_size]
            max_t0 = 20 - H_roll
            t_start = int(rng.integers(0, max_t0 + 1)) if max_t0 > 0 else 0
            x_cur = train_norm[idx, t_start]
            target = train_norm[idx, t_start + 1 : t_start + 1 + H_roll]

            opt.zero_grad()
            preds = []
            b_pen = 0.0
            sig = 8.0e-5 if ep > int(0.20 * epochs) else 0.0
            for _ in range(H_roll):
                x_cur, bp, _ = model.forward_step(x_cur, sigma_mode=sig)
                preds.append(x_cur)
                b_pen = b_pen + bp
            pred_seq = torch.stack(preds, dim=1)
            loss = compute_loss(pred_seq, target, b_pen / H_roll, w_r=w_r_cur, w_gr=w_gr_cur)
            if not torch.isfinite(loss):
                opt.zero_grad()
                if best_state is not None:
                    model.load_state_dict(best_state)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.8)
            opt.step()
        sched.step()

        if ep % 40 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                val_pred, ma = model.rollout(val_norm[:, 0], n_steps=20, sigma_mode=0.0)
                val_nv = float((torch.linalg.norm(val_pred[:, :, 0] - val_norm[:, :, 0]) / torch.linalg.norm(val_norm[:, :, 0])).item())
                val_nr = float((torch.linalg.norm(val_pred[:, :, 1] - val_norm[:, :, 1]) / torch.linalg.norm(val_norm[:, :, 1])).item())
                score = val_nv + val_nr
                if np.isfinite(score) and ma < 2.35 and score < best_score:
                    best_score = score
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(
                    f"[{tag} ep={ep:3d} H={H_roll:2d}] val_NRMSE_V={val_nv:.4f} | val_NRMSE_r={val_nr:.4f} | max_act={ma:.3f} | t={time.time()-t0:.1f}s",
                    flush=True,
                )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def evaluate_cardiac(model, solver, test_np, ch_scale, dt_sample, sigma_mode=0.0, tag="eval"):
    model.eval()
    torch.manual_seed(2026)
    sc = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x0 = (torch.from_numpy(test_np[:, 0]).double() / sc).transpose(-2, -1).contiguous()
        pred_norm, max_act = model.rollout(x0, n_steps=20, sigma_mode=sigma_mode)
        pred_phys = (pred_norm.transpose(-2, -1).contiguous() * sc.unsqueeze(1)).numpy()
    true_phys = test_np.astype(np.float64)

    n_traj = true_phys.shape[0]
    nrmse_v, nrmse_r = [], []
    nrmse_v10, nrmse_r10 = [], []
    act_maes, act_rmses, act_covs = [], [], []
    true_dnV_list, pred_dnV_list = [], []
    true_flux_list, pred_flux_list = [], []

    for i in range(n_traj):
        nv = np.linalg.norm(pred_phys[i, :, 0] - true_phys[i, :, 0]) / np.linalg.norm(true_phys[i, :, 0])
        nr = np.linalg.norm(pred_phys[i, :, 1] - true_phys[i, :, 1]) / np.linalg.norm(true_phys[i, :, 1])
        nv10 = np.linalg.norm(pred_phys[i, :11, 0] - true_phys[i, :11, 0]) / np.linalg.norm(true_phys[i, :11, 0])
        nr10 = np.linalg.norm(pred_phys[i, :11, 1] - true_phys[i, :11, 1]) / np.linalg.norm(true_phys[i, :11, 1])
        nrmse_v.append(float(nv))
        nrmse_r.append(float(nr))
        nrmse_v10.append(float(nv10))
        nrmse_r10.append(float(nr10))

        ta_true = compute_activation_time(true_phys[i, :, 0], dt_sample, threshold=0.5)
        ta_pred = compute_activation_time(pred_phys[i, :, 0], dt_sample, threshold=0.5)
        both = np.isfinite(ta_true) & np.isfinite(ta_pred)
        either = np.isfinite(ta_true) | np.isfinite(ta_pred)
        act_covs.append(float(np.sum(both) / max(np.sum(either), 1)))
        if np.any(both):
            diff = ta_pred[both] - ta_true[both]
            act_maes.append(float(np.mean(np.abs(diff))))
            act_rmses.append(float(np.sqrt(np.mean(diff ** 2))))

        au_t = compute_boundary_audit(solver, true_phys[i, 1:, 0])
        au_p = compute_boundary_audit(solver, pred_phys[i, 1:, 0])
        true_dnV_list.append(au_t["dnV_rms"])
        pred_dnV_list.append(au_p["dnV_rms"])
        true_flux_list.append(au_t["flux_rms"])
        pred_flux_list.append(au_p["flux_rms"])

    summary = {
        "tag": tag,
        "sigma_mode": float(sigma_mode),
        "nrmse_V_mean": float(np.mean(nrmse_v)),
        "nrmse_r_mean": float(np.mean(nrmse_r)),
        "nrmse_V_10step_mean": float(np.mean(nrmse_v10)),
        "nrmse_r_10step_mean": float(np.mean(nrmse_r10)),
        "act_time_mae_mean": float(np.mean(act_maes)) if act_maes else float("nan"),
        "act_time_rmse_mean": float(np.mean(act_rmses)) if act_rmses else float("nan"),
        "act_overlap_mean": float(np.mean(act_covs)),
        "true_dnV_rms": float(np.mean(true_dnV_list)),
        "pred_dnV_rms": float(np.mean(pred_dnV_list)),
        "true_flux_rms": float(np.mean(true_flux_list)),
        "pred_flux_rms": float(np.mean(pred_flux_list)),
        "max_pre_activation": float(max_act),
    }
    print(
        f"[{tag} | sigma={sigma_mode:.2e}] 20st NRMSE_V={summary['nrmse_V_mean']:.4f}, NRMSE_r={summary['nrmse_r_mean']:.4f} | "
        f"10st V={summary['nrmse_V_10step_mean']:.4f}, r={summary['nrmse_r_10step_mean']:.4f} | "
        f"T_act MAE={summary['act_time_mae_mean']:.3f} (ov={summary['act_overlap_mean']:.3f}) | "
        f"flux={summary['pred_flux_rms']:.3e} | max_act={max_act:.3f}",
        flush=True,
    )
    return pred_phys, summary


def main():
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.makedirs(os.path.join(ROOT, "gate2", "weights"), exist_ok=True)
    d = np.load(os.path.join(ROOT, "gate2", "data", "cardiac_ap_64x64.npz"))
    ch_scale = np.array([1.0, 2.5], dtype=np.float32)
    sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)

    train0 = (torch.from_numpy(d["train0"]).float() / sc_t).transpose(-2, -1).contiguous()
    val0 = (torch.from_numpy(d["val0"]).float() / sc_t).transpose(-2, -1).contiguous()
    test0_np = d["test0"]

    train30 = (torch.from_numpy(d["train30"]).float() / sc_t).transpose(-2, -1).contiguous()
    val30 = (torch.from_numpy(d["val30"]).float() / sc_t).transpose(-2, -1).contiguous()
    test30_np = d["test30"]

    solver0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=0.0, dt=0.02)
    solver30 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=30.0, dt=0.02)

    r_y_use, k_x_use, c_spec_use = 10, 32, 4
    print("=== 1. Training Upgraded Orthotropic 2D RSNO v2 (theta=0, balanced V+r loss, use_hoo=False) ===", flush=True)
    m0 = train_model(train0, val0, r_y=r_y_use, k_x=k_x_use, C_spec=c_spec_use, use_hoo=False, warm_batches=40, epochs=260, batch_size=8, tag="theta0_v2")
    m0.to_exact_double()
    n_params_0 = sum(p.numel() for p in m0.parameters() if p.requires_grad)
    _, sum0_clean = evaluate_cardiac(m0, solver0, test0_np, ch_scale, 1.0, sigma_mode=0.0, tag="theta0_v2_clean")
    _, sum0_real = evaluate_cardiac(m0, solver0, test0_np, ch_scale, 1.0, sigma_mode=0.00012839558197372516, tag="theta0_v2_calib_real")

    print("\n=== 2. Rotated-Fiber Ablation (theta=30 deg): WITHOUT h_oo vs WITH h_oo ===", flush=True)
    m30_no = train_model(train30, val30, r_y=r_y_use, k_x=k_x_use, C_spec=c_spec_use, use_hoo=False, warm_batches=40, epochs=200, batch_size=8, tag="theta30_no_hoo")
    m30_no.to_exact_double()
    _, sum30_no = evaluate_cardiac(m30_no, solver30, test30_np, ch_scale, 1.0, sigma_mode=0.0, tag="theta30_no_hoo_eval")

    m30_yes = train_model(train30, val30, r_y=r_y_use, k_x=k_x_use, C_spec=c_spec_use, use_hoo=True, warm_batches=40, epochs=200, batch_size=8, tag="theta30_with_hoo")
    m30_yes.to_exact_double()
    _, sum30_yes = evaluate_cardiac(m30_yes, solver30, test30_np, ch_scale, 1.0, sigma_mode=0.0, tag="theta30_with_hoo_eval")

    def export_model_json(mdl, test_np, w_path):
        n_ver = 2
        n_ver_steps = 20
        sc_f64 = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
        with torch.no_grad():
            x_init_t = (torch.from_numpy(test_np[:n_ver, 0]).double() / sc_f64).transpose(-2, -1).contiguous()
            step1_t, _, _ = mdl.forward_step(x_init_t, sigma_mode=0.0)
            rollout_t, _ = mdl.rollout(x_init_t, n_steps=n_ver_steps, sigma_mode=0.0)
        weights_dict = {}
        for name, p in mdl.named_parameters():
            weights_dict[name] = p.detach().cpu().numpy().tolist()
        weights_dict["poly_c"] = mdl.poly_c.detach().cpu().numpy().tolist()
        n_par = sum(p.numel() for p in mdl.parameters() if p.requires_grad)
        out_w = {
            "meta": {
                "H": 64, "W": 64, "C": 2, "C_spec": c_spec_use,
                "r_y": r_y_use, "k_x": k_x_use, "transposed_fiber_packed": True,
                "use_hoo": bool(mdl.use_hoo), "c_oo_wide": int(mdl.c_oo_wide if mdl.use_hoo else 0),
                "c_even_wide": mdl.c_even_wide, "c_eq_wide": mdl.c_eq_wide, "c_odd_wide": mdl.c_odd_wide,
                "trainable_params": int(n_par),
                "Lx": 40.0, "Ly": 40.0, "dt_sample": 1.0,
                "ch_scale": [float(ch_scale[0]), float(ch_scale[1])],
            },
            "weights": weights_dict,
            "verification": {
                "n_traj": n_ver, "n_steps": n_ver_steps,
                "x_norm_init": x_init_t.numpy().tolist(),
                "step1_out_norm": step1_t.numpy().tolist(),
                "rollout_norm": rollout_t.numpy().tolist(),
                "true_phys": test_np[:n_ver].astype(np.float64).tolist(),
            },
        }
        with open(w_path, "w") as f:
            json.dump(out_w, f)

    w_path = os.path.join(ROOT, "gate2", "weights", "rsno_2d_cardiac_v2_64x64.json")
    w_path_30 = os.path.join(ROOT, "gate2", "weights", "rsno_2d_cardiac_theta30_hoo.json")
    export_model_json(m0, test0_np, w_path)
    export_model_json(m30_yes, test30_np, w_path_30)

    train_sum = {
        "trainable_params_v2": int(n_params_0),
        "theta0_v2_clean": sum0_clean,
        "theta0_v2_calibrated_real_sigma": sum0_real,
        "theta30_ablation_without_hoo": sum30_no,
        "theta30_ablation_with_hoo": sum30_yes,
    }
    sum_path = os.path.join(ROOT, "gate2", "cardiac_v2_train_summary.json")
    with open(sum_path, "w") as f:
        json.dump(train_sum, f, indent=2)
    print(f"\nSaved {w_path}, {w_path_30}, and {sum_path}", flush=True)


if __name__ == "__main__":
    main()
