#!/usr/bin/env python3
"""
Train a globally stable Parity-Exact 2-Layer RSNO (1 -> 4 -> 1, c_wide=16) on 1D Potential KS
(s=256, L=50, dt_sample=0.5s) matching OpenFHE C++ arithmetic 1-to-1.

Architecture and training details:
  - Fixed high-k hyperviscosity envelope d_k folded into R_eff = R_raw * d_k (0 extra CKKS cost)
  - Saturating odd cubic tanh fit on even branch + pure quadratic even-parity on odd branch
  - Contiguous matmul/bmm in float32 + Stage A checkpointing + Basin-stabilized Stage B (K=4..64)
  - Cast to float64 for exact evaluation & OpenFHE JSON export
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(4)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from ks_neumann_solver import PotentialKSSolverDCT, compute_vpt_and_spectrum


def fit_tanh_cubic(bound: float = 2.5) -> np.ndarray:
    z = np.linspace(-bound, bound, 2001)
    y = np.tanh(z)
    p = np.polyfit(z, y, 3)
    return np.array([0.0, float(p[2]), 0.0, float(p[0])], dtype=np.float64)


class ParityExactRSNOLayer(nn.Module):
    def __init__(
        self,
        c_in: int,
        c_out: int,
        s: int = 256,
        k_res: int = 32,
        c_even_wide: int = 16,
        c_odd_wide: int = 16,
        poly_c: np.ndarray = None,
        L: float = 50.0,
        dt_sample: float = 0.5,
        is_first_layer: bool = False,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.s = s
        self.k_res = k_res
        self.c_even_wide = c_even_wide
        self.c_odd_wide = c_odd_wide

        j = np.arange(s, dtype=np.float64)
        k = np.arange(1, k_res + 1, dtype=np.float64)
        angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)  # (s, k_res)
        D_fwd_T = ((1.0 / s) * np.cos(angles)).copy()             # (s, k_res)
        C_syn_T = (2.0 * np.cos(angles).T).copy()                 # (k_res, s)
        S_syn_T = (2.0 * np.sin(angles).T).copy()                 # (k_res, s)

        self.register_buffer("D_fwd_T", torch.from_numpy(D_fwd_T).float())
        self.register_buffer("C_syn_T", torch.from_numpy(C_syn_T).float())
        self.register_buffer("S_syn_T", torch.from_numpy(S_syn_T).float())
        if poly_c is None:
            poly_c = fit_tanh_cubic(2.5)
        self.register_buffer("poly_c", torch.from_numpy(poly_c.copy()).float())

        # Fixed high-k hyperviscosity envelope d_k (folded into exported R)
        omega = np.pi * k / L
        lam_k = omega**2 - omega**4
        d_k = np.exp(0.25 * np.minimum(lam_k, 0.0) * dt_sample)
        self.register_buffer("d_k", torch.from_numpy(d_k.copy()).float())

        diag_damp = np.exp(0.5 * lam_k * dt_sample)
        omega_max = float(omega[-1])

        R_raw_init = np.zeros((c_out, c_in, k_res), dtype=np.float64)
        rng = np.random.default_rng(100 + c_in * 10 + c_out)
        for co in range(c_out):
            for ci in range(c_in):
                if co == ci:
                    R_raw_init[co, ci, :] = diag_damp / d_k
                else:
                    R_raw_init[co, ci, :] = 0.03 * rng.standard_normal(k_res) / np.sqrt(c_in)
        if is_first_layer and c_in == 1 and c_out > 1:
            R_raw_init[1, 0, :] = -(omega / omega_max)
            for co in range(2, c_out):
                R_raw_init[co, 0, :] = 0.15 * rng.standard_normal(k_res)
        self.R_raw = nn.Parameter(torch.from_numpy(R_raw_init).float())

        # Even inverted-bottleneck branch (1 + 2 + 1 = 4 levels)
        self.W_even_up = nn.Parameter(
            torch.from_numpy(rng.standard_normal((c_even_wide, c_out)) * np.sqrt(1.0 / max(c_out, 1)) * 0.35).float()
        )
        self.b_e = nn.Parameter(torch.zeros(c_even_wide, dtype=torch.float32))
        self.W_even_down = nn.Parameter(
            torch.from_numpy(rng.standard_normal((c_out, c_even_wide)) * np.sqrt(1.0 / c_even_wide) * 0.35).float()
        )
        self.gamma_e = nn.Parameter(torch.full((c_out,), 0.05, dtype=torch.float32))

        # Odd parity-exact quadratic branch (1 + 1 + 1 = 3 levels, zero bias!)
        self.W_odd_up = nn.Parameter(
            torch.from_numpy(rng.standard_normal((c_odd_wide, c_out)) * np.sqrt(1.0 / max(c_out, 1)) * 0.35).float()
        )
        self.W_odd_down = nn.Parameter(
            torch.from_numpy(rng.standard_normal((c_out, c_odd_wide)) * np.sqrt(1.0 / c_odd_wide) * 0.35).float()
        )
        self.gamma_o = nn.Parameter(torch.full((c_out,), 0.05, dtype=torch.float32))

        self.b_out = nn.Parameter(torch.zeros(c_out, dtype=torch.float32))

    def get_R_eff(self) -> torch.Tensor:
        return self.R_raw * self.d_k.view(1, 1, -1)

    def forward(self, v: torch.Tensor, sigma_mode: float = 0.0):
        # 1. Forward DCT-II (modes k=1..k_res; DC strictly zeroed)
        m = torch.matmul(v, self.D_fwd_T)  # (B, c_in, k_res)
        if sigma_mode > 0.0:
            m = m + sigma_mode * torch.randn_like(m)

        # 2. Spectral linear mixing via contiguous bmm
        R_eff = self.get_R_eff()  # (c_out, c_in, k_res)
        u_hat = torch.bmm(m.permute(2, 0, 1), R_eff.permute(2, 1, 0)).permute(1, 2, 0)  # (B, c_out, k_res)

        # 3. Analytic even & odd synthesis (matching SlotToCoeff + w +/- w_bar)
        h_even = torch.matmul(u_hat, self.C_syn_T)  # (B, c_out, s)
        h_odd = torch.matmul(u_hat, self.S_syn_T)   # (B, c_out, s)

        # 4a. Even branch: 3rd-degree odd cubic fit of tanh
        z_e = torch.matmul(self.W_even_up, h_even) + self.b_e.view(1, -1, 1)
        c0, c1, c2, c3 = self.poly_c[0], self.poly_c[1], self.poly_c[2], self.poly_c[3]
        z_e2 = z_e * z_e
        a_e = c0 + c1 * z_e + c2 * z_e2 + c3 * (z_e2 * z_e)
        y_e = torch.matmul(self.W_even_down, a_e) * self.gamma_e.view(1, -1, 1)

        # 4b. Odd branch: pure quadratic even-parity (sin * sin -> cos)
        z_o = torch.matmul(self.W_odd_up, h_odd)
        a_o = z_o * z_o
        y_o = torch.matmul(self.W_odd_down, a_o) * self.gamma_o.view(1, -1, 1)

        # 5. Residual + scalar bias
        v_out = h_even + y_e + y_o + self.b_out.view(1, -1, 1)

        bound_pen = (
            torch.relu(torch.abs(z_e) - 1.5).pow(2).mean()
            + torch.relu(torch.abs(z_o) - 1.5).pow(2).mean()
        )
        max_act = torch.maximum(torch.abs(z_e).max(), torch.abs(z_o).max())
        return v_out, bound_pen, max_act


class ParityExactRSNO2L(nn.Module):
    def __init__(self, s: int = 256, k_res: int = 32, c_mid: int = 4,
                 c_even_wide: int = 16, c_odd_wide: int = 16,
                 L: float = 50.0, dt_sample: float = 0.5):
        super().__init__()
        poly_c = fit_tanh_cubic(2.5)
        self.layer1 = ParityExactRSNOLayer(
            1, c_mid, s, k_res, c_even_wide, c_odd_wide, poly_c, L, dt_sample, is_first_layer=True
        )
        self.layer2 = ParityExactRSNOLayer(
            c_mid, 1, s, k_res, c_even_wide, c_odd_wide, poly_c, L, dt_sample, is_first_layer=False
        )

    def forward(self, x: torch.Tensor, sigma_mode: float = 0.0, return_mid: bool = False):
        v0 = x.unsqueeze(1)
        v1, pen1, max1 = self.layer1(v0, sigma_mode=sigma_mode)
        v2, pen2, max2 = self.layer2(v1, sigma_mode=sigma_mode)
        out = v2.squeeze(1)
        pen = pen1 + pen2
        max_act = torch.maximum(max1, max2)
        if return_mid:
            return out, v1, pen, max_act
        return out, pen, max_act

    def rollout(self, x0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [x0]
        cur = x0
        max_act_all = 0.0
        for _ in range(n_steps):
            cur, _, max_act = self.forward(cur, sigma_mode=sigma_mode)
            preds.append(cur)
            val_m = float(max_act.item())
            if not np.isfinite(val_m):
                max_act_all = float("inf")
            elif np.isfinite(max_act_all):
                max_act_all = max(max_act_all, val_m)
        return torch.stack(preds, dim=1), max_act_all


def evaluate_model(
    model: ParityExactRSNO2L,
    solver: PotentialKSSolverDCT,
    test_np: np.ndarray,
    u_scale: float,
    dt_sample: float,
    lambda1: float,
    sigma_mode: float,
    label: str,
    rng_seed: int = 1234,
):
    model.eval()
    torch.manual_seed(rng_seed)
    n_traj, n_snap, _ = test_np.shape
    n_steps = n_snap - 1

    with torch.no_grad():
        x0 = torch.from_numpy(test_np[:, 0, :] / u_scale)
        pred_norm, max_act = model.rollout(x0, n_steps=n_steps, sigma_mode=sigma_mode)
        pred_phys = pred_norm.numpy() * u_scale

    vpt_dm_04, vpt_dm_02 = [], []
    vpt_hx_04, vpt_hx_02 = [], []
    mean_drifts = []
    spec_errs = []

    for i in range(n_traj):
        m04 = compute_vpt_and_spectrum(solver, test_np[i], pred_phys[i], dt_sample, lambda1, threshold=0.4)
        m02 = compute_vpt_and_spectrum(solver, test_np[i], pred_phys[i], dt_sample, lambda1, threshold=0.2)
        vpt_dm_04.append(m04["vpt_demeaned_phys"])
        vpt_dm_02.append(m02["vpt_demeaned_phys"])
        vpt_hx_04.append(m04["vpt_slope_phys"])
        vpt_hx_02.append(m02["vpt_slope_phys"])
        mean_drifts.append(m04["mean_drift_err_max"])
        s_true = m04["spec_true"][1:33]
        s_pred = m04["spec_pred"][1:33]
        spec_errs.append(float(np.linalg.norm(s_pred - s_true) / np.linalg.norm(s_true)))

    def stats(arr):
        a = np.asarray(arr)
        return float(np.mean(a)), float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75))

    dm04 = stats(vpt_dm_04)
    dm02 = stats(vpt_dm_02)
    hx04 = stats(vpt_hx_04)
    hx02 = stats(vpt_hx_02)
    md = stats(mean_drifts)
    se = stats(spec_errs)

    print(f"\n[{label} | sigma_mode={sigma_mode:.3e}]", flush=True)
    print(f"  Demeaned VPT (th=0.4): mean={dm04[0]:.2f}s ({dm04[0]*lambda1:.2f} Lyap), med={dm04[1]:.2f}s, IQR=[{dm04[2]:.2f}, {dm04[3]:.2f}]")
    print(f"  Demeaned VPT (th=0.2): mean={dm02[0]:.2f}s ({dm02[0]*lambda1:.2f} Lyap), med={dm02[1]:.2f}s, IQR=[{dm02[2]:.2f}, {dm02[3]:.2f}]")
    print(f"  Slope hx VPT (th=0.4): mean={hx04[0]:.2f}s ({hx04[0]*lambda1:.2f} Lyap), med={hx04[1]:.2f}s, IQR=[{hx04[2]:.2f}, {hx04[3]:.2f}]")
    print(f"  Slope hx VPT (th=0.2): mean={hx02[0]:.2f}s ({hx02[0]*lambda1:.2f} Lyap), med={hx02[1]:.2f}s, IQR=[{hx02[2]:.2f}, {hx02[3]:.2f}]")
    print(f"  Max spatial mean drift: mean={md[0]:.3e}, max={max(mean_drifts):.3e}")
    print(f"  Spectrum L2 rel err (k=1..32): mean={se[0]:.3e}, med={se[1]:.3e}")
    print(f"  Max pre-activation |z_e|, |z_o|: {max_act:.4f}", flush=True)
    return pred_phys, {"dm04": dm04, "hx04": hx04, "max_act": max_act, "spec_err": se}


def main():
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data = np.load(os.path.join(ROOT, "gate1", "data", "ks_s256_L50_dt05.npz"))
    train_np = data["train"]
    val_np = data["val"]
    test_np = data["test"]
    u_scale = float(data["u_scale"])
    lambda1 = float(data["lambda1"])
    s = int(data["s"])
    L = float(data["L"])
    dt_sample = float(data["dt_sample"])

    solver = PotentialKSSolverDCT(s=s, L=L, dt=0.05)

    model = ParityExactRSNO2L(
        s=s, k_res=32, c_mid=4, c_even_wide=16, c_odd_wide=16, L=L, dt_sample=dt_sample
    )
    ident_err = torch.max(torch.abs(model.layer1.D_fwd_T.T @ model.layer1.C_syn_T.T - torch.eye(32))).item()
    print(f"Basis D_fwd @ C_syn - I max err (f32): {ident_err:.3e}")
    print(f"Cubic tanh fit coeffs [c0,c1,c2,c3]: {model.layer1.poly_c.numpy()}")
    print(f"Hyperviscosity envelope d_k[0, 14, 15, 31]: {model.layer1.d_k[[0, 14, 15, 31]].numpy()}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total trainable parameters: {n_params}", flush=True)

    train_t = torch.from_numpy((train_np / u_scale).astype(np.float32))
    val_t = torch.from_numpy((val_np / u_scale).astype(np.float32))

    j = np.arange(s, dtype=np.float64)
    k = np.arange(1, s, dtype=np.float64)
    omega = np.pi * k / L
    angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)
    D_deriv_T = torch.from_numpy((-(2.0 / s) * np.cos(angles) @ (np.sin(angles) * omega[None, :]).T).astype(np.float32))

    def step_loss(pred: torch.Tensor, target: torch.Tensor, pen: torch.Tensor) -> torch.Tensor:
        pred_dm = pred - pred.mean(dim=-1, keepdim=True)
        targ_dm = target - target.mean(dim=-1, keepdim=True)
        loss_h = torch.mean((pred_dm - targ_dm) ** 2)
        hx_pred = torch.matmul(pred_dm, D_deriv_T)
        hx_targ = torch.matmul(targ_dm, D_deriv_T)
        loss_hx = torch.mean((hx_pred - hx_targ) ** 2)
        loss_mean = torch.mean(pred.mean(dim=-1) ** 2)
        state_pen = torch.relu(torch.abs(pred) - 2.0).pow(2).mean()
        spec_reg = 1e-3 * (
            torch.relu(torch.abs(model.layer1.get_R_eff()[:, :, 16:]) - 0.85).pow(2).mean()
            + torch.relu(torch.abs(model.layer2.get_R_eff()[:, :, 16:]) - 0.85).pow(2).mean()
        )
        return loss_h + 0.5 * loss_hx + 0.05 * loss_mean + 0.1 * pen + 0.1 * state_pen + spec_reg

    def eval_val_120(sigma_eval: float):
        model.eval()
        with torch.no_grad():
            vp_roll, vmax = model.rollout(val_t[:, 0, :], n_steps=120, sigma_mode=sigma_eval)
            def nrmse_at(n_end):
                vp = vp_roll[:, : n_end + 1, :]
                vt = val_t[:, : n_end + 1, :]
                vp_dm = vp - vp.mean(dim=-1, keepdim=True)
                vt_dm = vt - vt.mean(dim=-1, keepdim=True)
                return float(torch.sqrt(torch.mean((vp_dm - vt_dm) ** 2) / torch.mean(vt_dm ** 2)).item())
            return nrmse_at(32), nrmse_at(64), nrmse_at(120), vmax

    # =========================================================================
    # Stage A: 1-Step Teacher Forcing (120 epochs, float32, batch_size=512)
    # =========================================================================
    print("\n=== Stage A: 1-Step Teacher Forcing (120 epochs, float32) ===", flush=True)
    X_1 = train_t[:, :-1, :].reshape(-1, s)
    Y_1 = train_t[:, 1:, :].reshape(-1, s)
    n_samples = X_1.shape[0]
    batch_size = 512

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=3e-4)
    rng = np.random.default_rng(777)

    best_a_32 = float("inf")
    best_a_state = None
    best_a_fb_32 = float("inf")
    best_a_fb_state = None

    t0 = time.time()
    for ep in range(1, 121):
        model.train()
        perm = rng.permutation(n_samples)
        ep_loss = 0.0
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_1[idx]
            yb = Y_1[idx]
            opt.zero_grad()
            pred, pen, _ = model(xb, sigma_mode=0.0)
            loss = step_loss(pred, yb, pen)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item()) * len(idx)
        sched.step()
        if ep % 10 == 0 or ep == 1:
            v32, v64, v120, vmax120 = eval_val_120(0.0)
            if np.isfinite(vmax120) and vmax120 < 3.0 and v32 < best_a_32:
                best_a_32 = v32
                best_a_state = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
            if np.isfinite(v32) and v32 < best_a_fb_32:
                best_a_fb_32 = v32
                best_a_fb_state = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
            if ep % 20 == 0 or ep == 1:
                print(f"  [Ep {ep:3d}] train_loss={ep_loss/n_samples:.4e}, val_32={v32:.4f}, val_64={v64:.4f}, val_120_max_act={vmax120:.3f}", flush=True)
    print(f"Stage A finished in {time.time() - t0:.1f} s", flush=True)

    if best_a_state is not None:
        model.load_state_dict(best_a_state)
        print(f"Loaded best Stage A bounded checkpoint (val_32={best_a_32:.4f}).", flush=True)
    elif best_a_fb_state is not None:
        model.load_state_dict(best_a_fb_state)
        print(f"Loaded Stage A fallback checkpoint (val_32={best_a_fb_32:.4f}).", flush=True)

    # Seed Stage B best_state
    best_64 = float("inf")
    best_state = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
    best_fb_32 = float("inf")
    best_fb_state = None
    v32_0, v64_0, _, vmax_0 = eval_val_120(8.06e-6)
    if np.isfinite(vmax_0) and vmax_0 < 3.0 and np.isfinite(v64_0):
        best_64 = v64_0
    print(f"Stage B initial seed: val_32={v32_0:.4f}, val_64={v64_0:.4f}, val_120_max_act={vmax_0:.3f}", flush=True)

    # =========================================================================
    # Stage B: Basin-Stabilized Pushforward + CKKS Noise (sigma_train=1.5e-5)
    # =========================================================================
    print("\n=== Stage B: Basin-Stabilized Pushforward (K=4..64, sigma_train=1.5e-5) ===", flush=True)
    curriculum = [
        (4, 40, 4e-4),
        (8, 40, 3e-4),
        (16, 50, 2e-4),
        (32, 60, 1e-4),
        (64, 60, 5e-5),
    ]
    sigma_train = 1.5e-5

    t1 = time.time()
    for K, n_ep, lr in curriculum:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.2)
        max_start = train_t.shape[1] - K - 1
        for ep in range(1, n_ep + 1):
            model.train()
            starts = rng.integers(0, max_start + 1, size=train_t.shape[0])
            ep_loss = 0.0
            for b0 in range(0, train_t.shape[0], 32):
                b1 = b0 + 32
                cur = torch.stack([train_t[i, starts[i]] for i in range(b0, b1)], dim=0)
                if K >= 16:
                    # Add tiny basin-attracting perturbation to half the batch
                    cur[:16] = cur[:16] + 2e-3 * torch.randn_like(cur[:16])
                opt.zero_grad()
                loss_total = 0.0
                for step_k in range(1, K + 1):
                    targ = torch.stack([train_t[i, starts[i] + step_k] for i in range(b0, b1)], dim=0)
                    cur, pen, _ = model(cur, sigma_mode=sigma_train)
                    loss_total = loss_total + step_loss(cur, targ, pen)
                loss_total = loss_total / K
                if torch.isfinite(loss_total):
                    loss_total.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    ep_loss += float(loss_total.item()) * 0.5
            sched.step()

            if ep % 10 == 0 or ep == n_ep:
                v32, v64, v120, vmax120 = eval_val_120(8.06e-6)
                if np.isfinite(vmax120) and vmax120 < 3.0:
                    if np.isfinite(v64) and v64 < best_64:
                        best_64 = v64
                        best_state = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
                    if np.isfinite(v32) and v32 < best_fb_32:
                        best_fb_32 = v32
                        best_fb_state = {k_p: v_p.detach().clone() for k_p, v_p in model.state_dict().items()}
                if ep % 20 == 0 or ep == n_ep:
                    print(f"  [K={K:2d} Ep {ep:2d}] loss={ep_loss:.4e}, val_32={v32:.4f}, val_64={v64:.4f}, val_120={v120:.4f}, max_act_120={vmax120:.3f}, best_64={best_64:.4f}", flush=True)
    print(f"Stage B finished in {time.time() - t1:.1f} s", flush=True)

    if np.isfinite(best_64):
        model.load_state_dict(best_state)
        print(f"\nLoaded best Stage B checkpoint (best_val_64={best_64:.4f}).", flush=True)
    elif best_fb_state is not None:
        model.load_state_dict(best_fb_state)
        print(f"\nLoaded Stage B fallback checkpoint (best_val_32={best_fb_32:.4f}).", flush=True)
    else:
        model.load_state_dict(best_state)
        print("\nLoaded initial Stage A checkpoint.", flush=True)

    model = model.double()

    # =========================================================================
    # Test Evaluation under 4 Noise Regimes (float64)
    # =========================================================================
    pred_clean, _ = evaluate_model(model, solver, test_np, u_scale, dt_sample, lambda1, 0.0, "Regime (a) Exact Plaintext")
    evaluate_model(model, solver, test_np, u_scale, dt_sample, lambda1, 8.06e-6, "Regime (b) Simulated Gate-0 10.65-bit Noise (E[e_k^2]=6.5e-11)")
    evaluate_model(model, solver, test_np, u_scale, dt_sample, lambda1, 2.0e-5, "Regime (b2) Conservative Probe-1/2 Noise (sigma=2.0e-5)")
    evaluate_model(model, solver, test_np, u_scale, dt_sample, lambda1, 3.66e-4, "Regime (c) Simulated 5.12-bit Degraded Noise (E[e_k^2]=1.34e-7)")

    c_pred0 = solver.phys_to_dct(pred_clean[0, 60])
    high_k_energy = float(np.max(np.abs(c_pred0[33:])))
    print(f"\n[Neumann Parity Check] Max DCT-II coeff for k > 32 after 60 rollout steps: {high_k_energy:.3e}")

    # =========================================================================
    # Export Weights & 4 Verification Trajectories (first 60 steps = 30s)
    # =========================================================================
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

    model.eval()
    n_ref_traj = 4
    n_ref_steps = 60
    with torch.no_grad():
        x_ref0 = torch.from_numpy(test_np[:n_ref_traj, 0, :] / u_scale)
        step1_out, mid1_out, _, _ = model(x_ref0, sigma_mode=0.0, return_mid=True)
        roll_ref, _ = model.rollout(x_ref0, n_steps=n_ref_steps, sigma_mode=0.0)

    export_obj = {
        "meta": {
            "s": s,
            "L": L,
            "dt_sample": dt_sample,
            "u_scale": u_scale,
            "lambda1": lambda1,
            "k_res": 32,
            "c_mid": 4,
            "c_even_wide": 16,
            "c_odd_wide": 16,
            "n_layers": 2,
        },
        "layer1": export_layer(model.layer1),
        "layer2": export_layer(model.layer2),
        "verification": {
            "n_traj": n_ref_traj,
            "n_steps": n_ref_steps,
            "true_phys": test_np[:n_ref_traj, : n_ref_steps + 1, :].tolist(),
            "x_norm_init": x_ref0.numpy().tolist(),
            "step1_mid_norm": mid1_out.numpy().tolist(),
            "step1_out_norm": step1_out.numpy().tolist(),
            "rollout_norm": roll_ref.numpy().tolist(),
        },
    }

    out_json = os.path.join(ROOT, "gate1", "weights", "rsno_ks_s256.json")
    with open(out_json, "w") as f:
        json.dump(export_obj, f)
    print(f"\nExported weights & reference trajectories to {out_json} ({os.path.getsize(out_json)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
