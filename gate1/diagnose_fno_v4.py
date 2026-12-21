#!/usr/bin/env python3
"""
1D Reflection-FNO Boundary-Parity Diagnosis and Symmetric-Real Ablation.
Quantifies:
  1. Why complex-weighted Reflection-FNO collapses on homogeneous Neumann KS
     (imaginary Fourier weights inject odd sine modes with nonzero wall slope d_x h(0), d_x h(L)).
  2. Real-weighted Reflection-FNO (w_i = 0, algebraically equivalent to DCT-II on even-reflected grid)
     recovers ~30+ KS units, matching DCT-GELU, while still lagging parity-separated RSNO (~41 units).
  3. Wall-strip vs interior NRMSE growth, Neumann wall-slope violation, and training loss curves.
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))
sys.path.insert(0, SCRIPT_DIR)

from ks_neumann_solver import PotentialKSSolverDCT, compute_vpt_and_spectrum
from benchmark_fair_baselines_v3 import make_dk, make_dct_dst_matrices, ReflectionFNOLayer1D, TwoLayerFairBaseline


class ReflectionFNORealLayer(nn.Module):
    """Reflection-padded 2M FFT FNO constrained to pure-real spectral weights (exact even-parity DCT-II)."""

    def __init__(self, c_in: int, c_out: int, s: int = 256, k_res: int = 32, hidden: int = 16,
                 L: float = 50.0, dt_sample: float = 0.5, use_dk: bool = True, fair_prop_init: bool = True):
        super().__init__()
        self.s = s
        self.c_in = c_in
        self.c_out = c_out
        self.modes = k_res + 1
        if use_dk:
            dk_arr = np.concatenate([[1.0], make_dk(k_res, L, dt_sample)])
        else:
            dk_arr = np.ones(self.modes, dtype=np.float64)
        self.register_buffer("dk", torch.from_numpy(dk_arr).float())

        rng = np.random.default_rng(100 + c_in * 10 + c_out)
        wr_init = rng.standard_normal((c_in, c_out, self.modes)) * (0.03 / np.sqrt(c_in))
        if fair_prop_init:
            k_arr = np.arange(1, k_res + 1, dtype=np.float64)
            omega = np.pi * k_arr / L
            diag_damp = np.exp(0.5 * (omega ** 2 - omega ** 4) * dt_sample)
            for c in range(min(c_in, c_out)):
                wr_init[c, c, 0] = 0.0
                wr_init[c, c, 1:] = diag_damp / dk_arr[1:]
        self.wr = nn.Parameter(torch.from_numpy(wr_init).float())
        self.W = nn.Parameter(torch.eye(c_out, c_in) if c_in == c_out else torch.randn(c_out, c_in) * 0.1)
        self.b = nn.Parameter(torch.zeros(c_out))
        self.mlp1 = nn.Parameter(torch.randn(hidden, c_out) * np.sqrt(1.0 / c_out) * 0.35)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.mlp2 = nn.Parameter(torch.randn(c_out, hidden) * np.sqrt(1.0 / hidden) * 0.35)
        self.b2 = nn.Parameter(torch.zeros(c_out))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, C, S = v.shape
        v_pad = torch.cat([v, torch.flip(v, dims=[-1])], dim=-1)
        x_ft = torch.fft.rfft(v_pad, dim=-1)
        out_ft = torch.zeros(B, self.c_out, S + 1, dtype=x_ft.dtype, device=v.device)
        m = self.modes
        dk_v = self.dk[:m].view(1, 1, m)
        w_real = (self.wr[:, :, :m] * dk_v).to(x_ft.real.dtype)
        # Pure-real weight preserves exact half-sample even symmetry: Re/Im scale identically
        out_ft[:, :, :m] = torch.complex(
            torch.einsum("bcm,com->bom", x_ft[:, :, :m].real, w_real),
            torch.einsum("bcm,com->bom", x_ft[:, :, :m].imag, w_real),
        )
        x_spec = torch.fft.irfft(out_ft, n=2 * S, dim=-1)[:, :, :S]
        x_out = x_spec + torch.matmul(self.W, v) + self.b.view(1, -1, 1)
        z = F.gelu(torch.matmul(self.mlp1, x_out) + self.b1.view(1, -1, 1))
        return x_out + torch.matmul(self.mlp2, z) + self.b2.view(1, -1, 1)


class ReflectionFNOComplexFairLayer(nn.Module):
    """Reflection-padded 2M FFT FNO with unconstrained complex weights AND identical propagator init."""

    def __init__(self, c_in: int, c_out: int, s: int = 256, k_res: int = 32, hidden: int = 16,
                 L: float = 50.0, dt_sample: float = 0.5, use_dk: bool = True):
        super().__init__()
        self.s = s
        self.c_in = c_in
        self.c_out = c_out
        self.modes = k_res + 1
        if use_dk:
            dk_arr = np.concatenate([[1.0], make_dk(k_res, L, dt_sample)])
        else:
            dk_arr = np.ones(self.modes, dtype=np.float64)
        self.register_buffer("dk", torch.from_numpy(dk_arr).float())

        rng = np.random.default_rng(100 + c_in * 10 + c_out)
        wr_init = rng.standard_normal((c_in, c_out, self.modes)) * (0.03 / np.sqrt(c_in))
        wi_init = rng.standard_normal((c_in, c_out, self.modes)) * (0.03 / np.sqrt(c_in))
        k_arr = np.arange(1, k_res + 1, dtype=np.float64)
        omega = np.pi * k_arr / L
        diag_damp = np.exp(0.5 * (omega ** 2 - omega ** 4) * dt_sample)
        for c in range(min(c_in, c_out)):
            wr_init[c, c, 0] = 0.0
            wr_init[c, c, 1:] = diag_damp / dk_arr[1:]
            wi_init[c, c, :] = 0.0
        self.wr = nn.Parameter(torch.from_numpy(wr_init).float())
        self.wi = nn.Parameter(torch.from_numpy(wi_init).float())
        self.W = nn.Parameter(torch.eye(c_out, c_in) if c_in == c_out else torch.randn(c_out, c_in) * 0.1)
        self.b = nn.Parameter(torch.zeros(c_out))
        self.mlp1 = nn.Parameter(torch.randn(hidden, c_out) * np.sqrt(1.0 / c_out) * 0.35)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.mlp2 = nn.Parameter(torch.randn(c_out, hidden) * np.sqrt(1.0 / hidden) * 0.35)
        self.b2 = nn.Parameter(torch.zeros(c_out))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, C, S = v.shape
        v_pad = torch.cat([v, torch.flip(v, dims=[-1])], dim=-1)
        x_ft = torch.fft.rfft(v_pad, dim=-1)
        out_ft = torch.zeros(B, self.c_out, S + 1, dtype=x_ft.dtype, device=v.device)
        m = self.modes
        dk_v = self.dk[:m].view(1, 1, m)
        w = torch.complex((self.wr[:, :, :m] * dk_v).to(x_ft.real.dtype),
                          (self.wi[:, :, :m] * dk_v).to(x_ft.real.dtype))
        out_ft[:, :, :m] = torch.einsum("bcm,com->bom", x_ft[:, :, :m], w)
        x_spec = torch.fft.irfft(out_ft, n=2 * S, dim=-1)[:, :, :S]
        x_out = x_spec + torch.matmul(self.W, v) + self.b.view(1, -1, 1)
        z = F.gelu(torch.matmul(self.mlp1, x_out) + self.b1.view(1, -1, 1))
        return x_out + torch.matmul(self.mlp2, z) + self.b2.view(1, -1, 1)


def compute_diagnostics(pred_phys: np.ndarray, true_phys: np.ndarray, L: float, s: int):
    """Compute wall-strip vs interior NRMSE and Neumann boundary slope violation across rollout steps."""
    # pred_phys, true_phys: (N_traj, N_snap, s)
    dx = L / s
    wall_mask = np.zeros(s, dtype=bool)
    wall_mask[:16] = True
    wall_mask[-16:] = True
    int_mask = ~wall_mask

    steps_to_check = [1, 2, 4, 8, 16, 32]
    per_step = {}
    for st in steps_to_check:
        if st >= pred_phys.shape[1]:
            continue
        p = pred_phys[:, st, :] - pred_phys[:, st, :].mean(axis=-1, keepdims=True)
        t = true_phys[:, st, :] - true_phys[:, st, :].mean(axis=-1, keepdims=True)
        err = p - t
        norm_wall = np.sqrt(np.mean(t[:, wall_mask] ** 2)) + 1e-12
        norm_int = np.sqrt(np.mean(t[:, int_mask] ** 2)) + 1e-12
        wall_nrmse = float(np.sqrt(np.mean(err[:, wall_mask] ** 2)) / norm_wall)
        int_nrmse = float(np.sqrt(np.mean(err[:, int_mask] ** 2)) / norm_int)
        # First-order one-sided wall slope |h(x_1) - h(x_0)| / dx and |h(x_{s-1}) - h(x_{s-2})| / dx
        pred_wall_slope = float(np.sqrt(0.5 * (
            np.mean(((p[:, 1] - p[:, 0]) / dx) ** 2) + np.mean(((p[:, -1] - p[:, -2]) / dx) ** 2)
        )))
        true_wall_slope = float(np.sqrt(0.5 * (
            np.mean(((t[:, 1] - t[:, 0]) / dx) ** 2) + np.mean(((t[:, -1] - t[:, -2]) / dx) ** 2)
        )))
        per_step[str(st)] = {
            "wall_nrmse": wall_nrmse,
            "interior_nrmse": int_nrmse,
            "wall_to_interior_ratio": float(wall_nrmse / max(int_nrmse, 1e-12)),
            "pred_wall_slope_rms": pred_wall_slope,
            "true_wall_slope_rms": true_wall_slope,
            "wall_slope_excess_ratio": float(pred_wall_slope / max(true_wall_slope, 1e-12)),
        }
    return per_step


def train_and_diagnose(name: str, model: nn.Module, train_t, val_t, test_np, solver, u_scale, dt_sample, lambda1, D_deriv_T):
    torch.manual_seed(2026)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Diagnostic Training: {name} ({n_params} params) ===", flush=True)

    def step_loss(pred, targ):
        pred_dm = pred - pred.mean(dim=-1, keepdim=True)
        targ_dm = targ - targ.mean(dim=-1, keepdim=True)
        lh = torch.mean((pred_dm - targ_dm) ** 2)
        hx_p = torch.matmul(pred_dm, D_deriv_T)
        hx_t = torch.matmul(targ_dm, D_deriv_T)
        lhx = torch.mean((hx_p - hx_t) ** 2)
        lm = torch.mean(pred.mean(dim=-1) ** 2)
        sp = torch.relu(torch.abs(pred) - 2.0).pow(2).mean()
        return lh + 0.5 * lhx + 0.05 * lm + 0.1 * sp

    def eval_val():
        model.eval()
        with torch.no_grad():
            vr = model.rollout(val_t[:, 0, :], n_steps=64)
            vp_dm = vr - vr.mean(dim=-1, keepdim=True)
            vt_dm = val_t[:, :65, :] - val_t[:, :65, :].mean(dim=-1, keepdim=True)
            v1 = float(torch.sqrt(torch.mean((vp_dm[:, 1] - vt_dm[:, 1]) ** 2) / torch.mean(vt_dm[:, 1] ** 2)).item())
            v32 = float(torch.sqrt(torch.mean((vp_dm[:, :33] - vt_dm[:, :33]) ** 2) / torch.mean(vt_dm[:, :33] ** 2)).item())
            v64 = float(torch.sqrt(torch.mean((vp_dm - vt_dm) ** 2) / torch.mean(vt_dm ** 2)).item())
        return v1, v32, v64

    X_1 = train_t[:, :-1, :].reshape(-1, train_t.shape[-1])
    Y_1 = train_t[:, 1:, :].reshape(-1, train_t.shape[-1])
    n_samples = X_1.shape[0]
    bs = 512
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=3e-4)
    rng = np.random.default_rng(777)

    history = []
    best_a, best_a_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, 121):
        model.train()
        perm = rng.permutation(n_samples)
        ep_loss = 0.0
        n_b = 0
        for st in range(0, n_samples, bs):
            idx = perm[st:st + bs]
            opt.zero_grad()
            loss = step_loss(model(X_1[idx]), Y_1[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        if ep in (1, 20, 40, 60, 80, 100, 120):
            v1, v32, v64 = eval_val()
            history.append({"phase": "A", "epoch": ep, "train_loss": ep_loss / n_b, "val1": v1, "val32": v32, "val64": v64})
            if np.isfinite(v32) and v32 < best_a:
                best_a = v32
                best_a_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_a_state is not None:
        model.load_state_dict(best_a_state)

    best_64 = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curriculum = [(4, 40, 4e-4), (8, 40, 3e-4), (16, 50, 2e-4), (32, 60, 1e-4), (64, 60, 5e-5)]
    cum_ep = 120
    for K, n_ep, lr in curriculum:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.2)
        max_start = train_t.shape[1] - K - 1
        for ep in range(1, n_ep + 1):
            cum_ep += 1
            model.train()
            starts = rng.integers(0, max_start + 1, size=train_t.shape[0])
            ep_loss, n_b = 0.0, 0
            for b0 in range(0, train_t.shape[0], 32):
                b1 = b0 + 32
                cur = torch.stack([train_t[i, starts[i]] for i in range(b0, b1)], dim=0)
                if K >= 16:
                    cur[:16] = cur[:16] + 2e-3 * torch.randn_like(cur[:16])
                opt.zero_grad()
                ltot = 0.0
                for sk in range(1, K + 1):
                    targ = torch.stack([train_t[i, starts[i] + sk] for i in range(b0, b1)], dim=0)
                    cur = model(cur)
                    ltot = ltot + step_loss(cur, targ)
                ltot = ltot / K
                if torch.isfinite(ltot):
                    ltot.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
                    ep_loss += float(ltot.item())
                    n_b += 1
            sched.step()
            if ep == n_ep:
                v1, v32, v64 = eval_val()
                history.append({"phase": f"B_K{K}", "epoch": cum_ep, "train_loss": ep_loss / max(n_b, 1), "val1": v1, "val32": v32, "val64": v64})
                if np.isfinite(v64) and v64 < best_64:
                    best_64 = v64
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            elif ep % 20 == 0:
                _, _, v64 = eval_val()
                if np.isfinite(v64) and v64 < best_64:
                    best_64 = v64
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    model.double().eval()
    n_traj, n_snap, s = test_np.shape
    with torch.no_grad():
        x0 = torch.from_numpy(test_np[:, 0, :] / u_scale).double()
        pred_phys = model.rollout(x0, n_steps=n_snap - 1).numpy() * u_scale

    dm_vpts, hx_vpts, dm_vpts_6 = [], [], []
    for i in range(n_traj):
        m = compute_vpt_and_spectrum(solver, test_np[i], pred_phys[i], dt_sample, lambda1, threshold=0.4)
        dm_vpts.append(float(m["vpt_demeaned_phys"]))
        hx_vpts.append(float(m["vpt_slope_phys"]))
        if i < 6:
            dm_vpts_6.append(min(float(m["vpt_demeaned_phys"]), 40.0))

    diag = compute_diagnostics(pred_phys, test_np, solver.L, s)
    res = {
        "name": name,
        "trainable_params": int(n_params),
        "train_time_s": float(elapsed),
        "best_val64_nrmse": float(best_64),
        "all16_dm_mean": float(np.mean(dm_vpts)),
        "all16_dm_lyap": float(np.mean(dm_vpts) * lambda1),
        "all16_hx_mean": float(np.mean(hx_vpts)),
        "all16_hx_lyap": float(np.mean(hx_vpts) * lambda1),
        "paired6_capped40_dm_mean": float(np.mean(dm_vpts_6)),
        "all16_dm_vpt": dm_vpts,
        "all16_hx_vpt": hx_vpts,
        "diagnostics": diag,
        "history": history,
    }
    print(f"  -> {name}: dm_VPT={res['all16_dm_mean']:.2f} ({res['all16_dm_lyap']:.2f} T_L), "
          f"hx_VPT={res['all16_hx_mean']:.2f}, step1 wall/int={diag['1']['wall_to_interior_ratio']:.2f}, "
          f"step1 slope_excess={diag['1']['wall_slope_excess_ratio']:.2f}", flush=True)
    return res


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    data = np.load(os.path.join(SCRIPT_DIR, "data", "ks_s256_L50_dt05.npz"))
    L = float(data["L"])
    s = int(data["s"])
    dt_sample = float(data["dt_sample"])
    lambda1 = float(data["lambda1"])
    train_np = data["train"]
    val_np = data["val"]
    test_np = data["test"]

    u_scale = float(data["u_scale"])
    train_t = torch.from_numpy((train_np / u_scale).astype(np.float32))
    val_t = torch.from_numpy((val_np / u_scale).astype(np.float32))

    solver = PotentialKSSolverDCT(s=s, L=L, dt=0.05)
    j = np.arange(s, dtype=np.float64)
    k = np.arange(1, s, dtype=np.float64)
    omega = np.pi * k / L
    angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)
    D_deriv_T = torch.from_numpy((-(2.0 / s) * np.cos(angles) @ (np.sin(angles) * omega[None, :]).T).astype(np.float32))

    # Load RSNO reference rollout from weights JSON for direct wall/interior comparison
    with open(os.path.join(SCRIPT_DIR, "weights", "rsno_ks_s256_all16.json"), "r") as f:
        rsno_w = json.load(f)
    rsno_pred = np.asarray(rsno_w["verification"]["rollout_norm"], dtype=np.float64) * float(rsno_w["meta"]["u_scale"])
    rsno_true = np.asarray(rsno_w["verification"]["true_phys"], dtype=np.float64)
    rsno_diag = compute_diagnostics(rsno_pred, rsno_true, L, s)

    results = {
        "rsno_ref_diagnostics": rsno_diag,
        "models": {},
    }

    configs = [
        ("Reflection-FNO-Real-Wide+dk (FairInit)", ReflectionFNORealLayer, dict(c_mid=24, hidden=32, use_dk=True, fair_prop_init=True)),
        ("Reflection-FNO-Real-Wide (FairInit)", ReflectionFNORealLayer, dict(c_mid=24, hidden=32, use_dk=False, fair_prop_init=True)),
        ("Reflection-FNO-Complex-Wide+dk (FairInit)", ReflectionFNOComplexFairLayer, dict(c_mid=24, hidden=32, use_dk=True)),
        ("Reflection-FNO-Complex-Wide (FairInit)", ReflectionFNOComplexFairLayer, dict(c_mid=24, hidden=32, use_dk=False)),
    ]
    for name, cls, kw in configs:
        c_mid = kw.pop("c_mid")
        hidden = kw.pop("hidden")
        mdl = TwoLayerFairBaseline(cls, s=s, k_res=32, c_mid=c_mid, hidden=hidden, L=L, dt_sample=dt_sample, **kw)
        results["models"][name] = train_and_diagnose(
            name, mdl, train_t, val_t, test_np, solver, u_scale, dt_sample, lambda1, D_deriv_T
        )

    out_path = os.path.join(SCRIPT_DIR, "v4", "fno_diagnosis_v4.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
