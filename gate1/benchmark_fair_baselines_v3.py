#!/usr/bin/env python3
"""
1D Plaintext Neural Operator Baselines and Hyperviscosity (d_k) Ablation.

Evaluates matched plaintext baselines on homogeneous Neumann KS (M=256, L=50, dt_sample=0.5):
  1. Reflection-padded FNO (mirror-padded FFT for non-periodic Neumann BCs), +/- hyperviscosity d_k
  2. DCT-GELU + d_k (isolating d_k effect on DCT-GELU)
  3. DCT+DST-GELU (even cosine + odd sine derivative synthesis feeding GELU MLP), +/- d_k
  4. RSNO-NoHypervisc (same 623-param ParityExactRSNO2L trained without d_k) vs RSNO (with d_k)
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))

GATE1_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(GATE1_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "python"))
sys.path.insert(0, GATE1_DIR)

from ks_neumann_solver import PotentialKSSolverDCT, compute_vpt_and_spectrum
from train_rsno_ks import ParityExactRSNOLayer, ParityExactRSNO2L, fit_tanh_cubic


def make_dct_dst_matrices(s: int, k_res: int):
    j = np.arange(s, dtype=np.float64)
    k = np.arange(1, k_res + 1, dtype=np.float64)
    ang = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)
    D_fwd_T = (1.0 / s) * np.cos(ang)
    C_syn_T = 2.0 * np.cos(ang).T
    S_syn_T = 2.0 * np.sin(ang).T
    return D_fwd_T, C_syn_T, S_syn_T


def make_dk(k_res: int, L: float = 50.0, dt_sample: float = 0.5) -> np.ndarray:
    k = np.arange(1, k_res + 1, dtype=np.float64)
    omega = np.pi * k / L
    lam_k = omega ** 2 - omega ** 4
    return np.exp(0.25 * np.minimum(lam_k, 0.0) * dt_sample)


class ReflectionFNOLayer1D(nn.Module):
    """Reflection-padded 1D FNO layer (symmetric 2S extension eliminates Neumann boundary jump)."""

    def __init__(self, c_in: int, c_out: int, s: int = 256, k_res: int = 32, hidden: int = 16,
                 L: float = 50.0, dt_sample: float = 0.5, use_dk: bool = False):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.s = s
        self.modes = min(2 * k_res, s + 1)
        scale = 1.0 / max(c_in * c_out, 1)
        self.wr = nn.Parameter(torch.randn(c_in, c_out, self.modes) * np.sqrt(scale) * 0.25)
        self.wi = nn.Parameter(torch.randn(c_in, c_out, self.modes) * np.sqrt(scale) * 0.25)
        self.W = nn.Parameter(torch.eye(c_out, c_in) * 0.5 if c_in == c_out else torch.randn(c_out, c_in) * 0.2)
        self.b = nn.Parameter(torch.zeros(c_out))
        self.mlp1 = nn.Parameter(torch.randn(hidden, c_out) * np.sqrt(1.0 / max(c_out, 1)) * 0.25)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.mlp2 = nn.Parameter(torch.randn(c_out, hidden) * np.sqrt(1.0 / hidden) * 0.25)
        self.b2 = nn.Parameter(torch.zeros(c_out))

        if use_dk:
            # Frequencies on length 2L domain match k/2 physical index -> k_fft = 0..modes-1 maps to omega = pi * k_fft / (2*L)?
            # Even extension of length 2S over 2L has wavenumbers pi * k_fft / L on [0, 2L] matching DCT! Wait: period 2L -> 2*pi*m/(2L) = pi*m/L!
            m_idx = np.arange(self.modes, dtype=np.float64)
            omega = np.pi * m_idx / L
            lam = omega ** 2 - omega ** 4
            dk = np.exp(0.25 * np.minimum(lam, 0.0) * dt_sample)
        else:
            dk = np.ones(self.modes, dtype=np.float64)
        self.register_buffer("dk", torch.from_numpy(dk.copy()).float())

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        B, C, S = v.shape
        # Even reflection padding: [v(x_0..x_{S-1}), v(x_{S-1}..x_0)] -> exact half-sample Neumann symmetry
        v_pad = torch.cat([v, torch.flip(v, dims=[-1])], dim=-1)
        x_ft = torch.fft.rfft(v_pad, dim=-1)
        out_ft = torch.zeros(B, self.c_out, S + 1, dtype=x_ft.dtype, device=v.device)
        m = self.modes
        dk_v = self.dk[:m].view(1, 1, m)
        w = torch.complex(self.wr[:, :, :m] * dk_v, self.wi[:, :, :m] * dk_v)
        out_ft[:, :, :m] = torch.einsum("bcm,com->bom", x_ft[:, :, :m], w)
        x_spec = torch.fft.irfft(out_ft, n=2 * S, dim=-1)[:, :, :S]
        x_out = x_spec + torch.matmul(self.W, v) + self.b.view(1, -1, 1)
        z = F.gelu(torch.matmul(self.mlp1, x_out) + self.b1.view(1, -1, 1))
        return x_out + torch.matmul(self.mlp2, z) + self.b2.view(1, -1, 1)


class DCTParityGELULayer(nn.Module):
    """DCT-II spectral mixing with optional DST-III odd branch & hyperviscosity d_k feeding GELU MLP."""

    def __init__(self, c_in: int, c_out: int, s: int = 256, k_res: int = 32, hidden: int = 16,
                 L: float = 50.0, dt_sample: float = 0.5, use_odd: bool = True, use_dk: bool = True):
        super().__init__()
        self.use_odd = use_odd
        D_fwd_T, C_syn_T, S_syn_T = make_dct_dst_matrices(s, k_res)
        self.register_buffer("D_fwd_T", torch.from_numpy(D_fwd_T).float())
        self.register_buffer("C_syn_T", torch.from_numpy(C_syn_T).float())
        self.register_buffer("S_syn_T", torch.from_numpy(S_syn_T).float())
        dk = make_dk(k_res, L, dt_sample) if use_dk else np.ones(k_res, dtype=np.float64)
        self.register_buffer("dk", torch.from_numpy(dk.copy()).float())

        k = np.arange(1, k_res + 1, dtype=np.float64)
        omega = np.pi * k / L
        diag_damp = np.exp(0.5 * (omega ** 2 - omega ** 4) * dt_sample)
        R_init = np.zeros((c_out, c_in, k_res), dtype=np.float64)
        rng = np.random.default_rng(100 + c_in * 10 + c_out)
        for co in range(c_out):
            for ci in range(c_in):
                R_init[co, ci] = (diag_damp / dk) if co == ci else (0.03 * rng.standard_normal(k_res) / np.sqrt(c_in))
        self.R_raw = nn.Parameter(torch.from_numpy(R_init).float())
        self.W_skip = nn.Parameter(torch.eye(c_out, c_in) if c_in == c_out else torch.randn(c_out, c_in) * 0.1)

        in_mlp = (2 * c_out) if use_odd else c_out
        self.W1 = nn.Parameter(torch.randn(hidden, in_mlp) * np.sqrt(1.0 / in_mlp) * 0.35)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(c_out, hidden) * np.sqrt(1.0 / hidden) * 0.35)
        self.b2 = nn.Parameter(torch.zeros(c_out))

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        m = torch.matmul(v, self.D_fwd_T)
        R_eff = self.R_raw * self.dk.view(1, 1, -1)
        u_hat = torch.bmm(m.permute(2, 0, 1), R_eff.permute(2, 1, 0)).permute(1, 2, 0)
        h_even = torch.matmul(u_hat, self.C_syn_T) + torch.matmul(self.W_skip, v)
        if self.use_odd:
            h_odd = torch.matmul(u_hat, self.S_syn_T)
            feat = torch.cat([h_even, h_odd], dim=1)
        else:
            feat = h_even
        z = F.gelu(torch.matmul(self.W1, feat) + self.b1.view(1, -1, 1))
        return h_even + torch.matmul(self.W2, z) + self.b2.view(1, -1, 1)


class TwoLayerFairBaseline(nn.Module):
    def __init__(self, layer_fn, s: int = 256, k_res: int = 32, c_mid: int = 4, hidden: int = 16, **kwargs):
        super().__init__()
        self.l1 = layer_fn(1, c_mid, s=s, k_res=k_res, hidden=hidden, **kwargs)
        self.l2 = layer_fn(c_mid, 1, s=s, k_res=k_res, hidden=hidden, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.l2(self.l1(x.unsqueeze(1)))
        return v.squeeze(1)

    def rollout(self, x0: torch.Tensor, n_steps: int) -> torch.Tensor:
        preds = [x0]
        cur = x0
        for _ in range(n_steps):
            cur = torch.clamp(self.forward(cur), -1e4, 1e4)
            preds.append(cur)
        return torch.stack(preds, dim=1)


class RSNONoHypervisc(ParityExactRSNO2L):
    def __init__(self, s: int = 256, k_res: int = 32, c_mid: int = 4, c_even_wide: int = 16, c_odd_wide: int = 16):
        super().__init__(s=s, k_res=k_res, c_mid=c_mid, c_even_wide=c_even_wide, c_odd_wide=c_odd_wide)
        # Override fixed hyperviscosity d_k = 1.0 (purely architectural ablation without hypervisc prior)
        with torch.no_grad():
            self.layer1.R_raw.copy_(self.layer1.R_raw * self.layer1.d_k.view(1, 1, -1))
            self.layer2.R_raw.copy_(self.layer2.R_raw * self.layer2.d_k.view(1, 1, -1))
            self.layer1.d_k.fill_(1.0)
            self.layer2.d_k.fill_(1.0)


def train_and_eval(name: str, model: nn.Module, train_t, val_t, test_np, solver, u_scale: float, dt_sample: float, lambda1: float, D_deriv_T, is_rsno: bool = False):
    torch.manual_seed(2026)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n=== Training {name} ({n_params} params) ===", flush=True)

    def step_loss(pred, targ, pen=0.0):
        pred_dm = pred - pred.mean(dim=-1, keepdim=True)
        targ_dm = targ - targ.mean(dim=-1, keepdim=True)
        lh = torch.mean((pred_dm - targ_dm) ** 2)
        hx_p = torch.matmul(pred_dm, D_deriv_T)
        hx_t = torch.matmul(targ_dm, D_deriv_T)
        lhx = torch.mean((hx_p - hx_t) ** 2)
        lm = torch.mean(pred.mean(dim=-1) ** 2)
        sp = torch.relu(torch.abs(pred) - 2.0).pow(2).mean()
        return lh + 0.5 * lhx + 0.05 * lm + 0.1 * sp + (0.05 * pen if is_rsno else 0.0)

    def eval_val():
        model.eval()
        with torch.no_grad():
            if is_rsno:
                vr, _ = model.rollout(val_t[:, 0, :], n_steps=64)
            else:
                vr = model.rollout(val_t[:, 0, :], n_steps=64)
            vp_dm = vr - vr.mean(dim=-1, keepdim=True)
            vt_dm = val_t[:, :65, :] - val_t[:, :65, :].mean(dim=-1, keepdim=True)
            val64 = float(torch.sqrt(torch.mean((vp_dm - vt_dm) ** 2) / torch.mean(vt_dm ** 2)).item())
            val32 = float(torch.sqrt(torch.mean((vp_dm[:, :33] - vt_dm[:, :33]) ** 2) / torch.mean(vt_dm[:, :33] ** 2)).item())
        return val32, val64

    X_1 = train_t[:, :-1, :].reshape(-1, train_t.shape[-1])
    Y_1 = train_t[:, 1:, :].reshape(-1, train_t.shape[-1])
    n_samples = X_1.shape[0]
    bs = 512
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120, eta_min=3e-4)
    rng = np.random.default_rng(777)

    best_a, best_a_state = float("inf"), None
    t0 = time.time()
    for ep in range(1, 121):
        model.train()
        perm = rng.permutation(n_samples)
        for st in range(0, n_samples, bs):
            idx = perm[st:st + bs]
            opt.zero_grad()
            if is_rsno:
                out, pen, _ = model(X_1[idx])
                loss = step_loss(out, Y_1[idx], pen)
            else:
                loss = step_loss(model(X_1[idx]), Y_1[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep % 20 == 0 or ep == 1:
            v32, _ = eval_val()
            if np.isfinite(v32) and v32 < best_a:
                best_a = v32
                best_a_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_a_state is not None:
        model.load_state_dict(best_a_state)

    best_64 = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    curriculum = [(4, 40, 4e-4), (8, 40, 3e-4), (16, 50, 2e-4), (32, 60, 1e-4), (64, 60, 5e-5)]
    for K, n_ep, lr in curriculum:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep, eta_min=lr * 0.2)
        max_start = train_t.shape[1] - K - 1
        for ep in range(1, n_ep + 1):
            model.train()
            starts = rng.integers(0, max_start + 1, size=train_t.shape[0])
            for b0 in range(0, train_t.shape[0], 32):
                b1 = b0 + 32
                cur = torch.stack([train_t[i, starts[i]] for i in range(b0, b1)], dim=0)
                if K >= 16:
                    cur[:16] = cur[:16] + 2e-3 * torch.randn_like(cur[:16])
                opt.zero_grad()
                ltot = 0.0
                for sk in range(1, K + 1):
                    targ = torch.stack([train_t[i, starts[i] + sk] for i in range(b0, b1)], dim=0)
                    if is_rsno:
                        cur, pen, _ = model(cur)
                        ltot = ltot + step_loss(cur, targ, pen)
                    else:
                        cur = model(cur)
                        ltot = ltot + step_loss(cur, targ)
                ltot = ltot / K
                if torch.isfinite(ltot):
                    ltot.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()
            sched.step()
            if ep % 20 == 0 or ep == n_ep:
                _, v64 = eval_val()
                if np.isfinite(v64) and v64 < best_64:
                    best_64 = v64
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    elapsed = time.time() - t0

    model.double().eval()
    n_traj, n_snap, _ = test_np.shape
    with torch.no_grad():
        x0 = torch.from_numpy(test_np[:, 0, :] / u_scale).double()
        if is_rsno:
            pred_phys = model.rollout(x0, n_steps=n_snap - 1)[0].numpy() * u_scale
        else:
            pred_phys = model.rollout(x0, n_steps=n_snap - 1).numpy() * u_scale

    dm_vpts, hx_vpts = [], []
    dm_vpts_6, hx_vpts_6 = [], []
    for i in range(n_traj):
        m = compute_vpt_and_spectrum(solver, test_np[i], pred_phys[i], dt_sample, lambda1, threshold=0.4)
        dm_vpts.append(float(m["vpt_demeaned_phys"]))
        hx_vpts.append(float(m["vpt_slope_phys"]))
        if i < 6:
            dm_vpts_6.append(min(float(m["vpt_demeaned_phys"]), 40.0))
            hx_vpts_6.append(min(float(m["vpt_slope_phys"]), 40.0))

    def stats(arr):
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "q25": float(np.percentile(a, 25)),
            "q75": float(np.percentile(a, 75)),
            "mean_lyap": float(np.mean(a) * lambda1),
        }

    res = {
        "name": name,
        "trainable_params": int(n_params),
        "train_time_s": float(elapsed),
        "best_val64_nrmse": float(best_64),
        "all16_dm_vpt": dm_vpts,
        "all16_hx_vpt": hx_vpts,
        "all16_dm_stats": stats(dm_vpts),
        "all16_hx_stats": stats(hx_vpts),
        "paired6_capped40_dm_mean": float(np.mean(dm_vpts_6)),
        "paired6_capped40_hx_mean": float(np.mean(hx_vpts_6)),
    }
    print(f"  -> {name}: dm={res['all16_dm_stats']['mean']:.2f} ({res['all16_dm_stats']['mean_lyap']:.2f} T_L), "
          f"hx={res['all16_hx_stats']['mean']:.2f} | t={elapsed:.1f}s", flush=True)
    return res


def main():
    data_path = os.path.join(GATE1_DIR, "data", "ks_s256_L50_dt05.npz")
    data = np.load(data_path)
    train_np, val_np, test_np = data["train"], data["val"], data["test"]
    u_scale = float(data["u_scale"])
    lambda1 = float(data["lambda1"])
    s, L, dt_sample = int(data["s"]), float(data["L"]), float(data["dt_sample"])
    solver = PotentialKSSolverDCT(s=s, L=L, dt=0.05)

    train_t = torch.from_numpy((train_np / u_scale).astype(np.float32))
    val_t = torch.from_numpy((val_np / u_scale).astype(np.float32))

    j = np.arange(s, dtype=np.float64)
    k = np.arange(1, s, dtype=np.float64)
    omega = np.pi * k / L
    angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * s)
    D_deriv_T = torch.from_numpy((-(2.0 / s) * np.cos(angles) @ (np.sin(angles) * omega[None, :]).T).astype(np.float32))

    with open(os.path.join(GATE1_DIR, "fno_plaintext_comparison.json")) as f:
        prev = json.load(f)

    results = {
        "dataset": "ks_s256_L50_dt05",
        "lambda1": lambda1,
        "dt_sample": dt_sample,
        "rsno_with_dk_ref": prev["rsno_plaintext_ref"],
        "v2_baselines_ref": prev["baselines"],
        "fair_v3_baselines": {},
    }

    specs = [
        ("Reflection-FNO-Small", lambda: TwoLayerFairBaseline(ReflectionFNOLayer1D, s=s, k_res=32, c_mid=4, hidden=16, L=L, dt_sample=dt_sample, use_dk=False), False),
        ("Reflection-FNO-Small+dk", lambda: TwoLayerFairBaseline(ReflectionFNOLayer1D, s=s, k_res=32, c_mid=4, hidden=16, L=L, dt_sample=dt_sample, use_dk=True), False),
        ("Reflection-FNO-Wide", lambda: TwoLayerFairBaseline(ReflectionFNOLayer1D, s=s, k_res=32, c_mid=24, hidden=32, L=L, dt_sample=dt_sample, use_dk=False), False),
        ("Reflection-FNO-Wide+dk", lambda: TwoLayerFairBaseline(ReflectionFNOLayer1D, s=s, k_res=32, c_mid=24, hidden=32, L=L, dt_sample=dt_sample, use_dk=True), False),
        ("DCT-GELU-Wide+dk", lambda: TwoLayerFairBaseline(DCTParityGELULayer, s=s, k_res=32, c_mid=24, hidden=32, L=L, dt_sample=dt_sample, use_odd=False, use_dk=True), False),
        ("DCT+DST-GELU-Small", lambda: TwoLayerFairBaseline(DCTParityGELULayer, s=s, k_res=32, c_mid=4, hidden=16, L=L, dt_sample=dt_sample, use_odd=True, use_dk=False), False),
        ("DCT+DST-GELU-Small+dk", lambda: TwoLayerFairBaseline(DCTParityGELULayer, s=s, k_res=32, c_mid=4, hidden=16, L=L, dt_sample=dt_sample, use_odd=True, use_dk=True), False),
        ("DCT+DST-GELU-Wide", lambda: TwoLayerFairBaseline(DCTParityGELULayer, s=s, k_res=32, c_mid=24, hidden=32, L=L, dt_sample=dt_sample, use_odd=True, use_dk=False), False),
        ("DCT+DST-GELU-Wide+dk", lambda: TwoLayerFairBaseline(DCTParityGELULayer, s=s, k_res=32, c_mid=24, hidden=32, L=L, dt_sample=dt_sample, use_odd=True, use_dk=True), False),
        ("RSNO-NoHypervisc", lambda: RSNONoHypervisc(s=s, k_res=32, c_mid=4, c_even_wide=16, c_odd_wide=16), True),
    ]

    for name, ctor, is_rsno in specs:
        results["fair_v3_baselines"][name] = train_and_eval(
            name, ctor(), train_t, val_t, test_np, solver, u_scale, dt_sample, lambda1, D_deriv_T, is_rsno=is_rsno
        )

    out_path = os.path.join(GATE1_DIR, "fno_fair_baselines_v3.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
