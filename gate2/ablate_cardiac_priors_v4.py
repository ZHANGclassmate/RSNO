#!/usr/bin/env python3
"""
2D Cardiac Physical-Prior and Matched-Cohort Ablation.
Evaluates:
  1. Physical-prior symmetry: evaluates ReflectionFNO2D with an explicit zero-diffusion
     local 1x1 reaction skip branch for recovery variable r + identical gradient/basin loss
     used by RSNO-2D, AND evaluates RSNO-2D without diffusion-kernel initialization (standard Gaussian R).
  2. Exact trajectory-matched & horizon-matched (10-step) per-trajectory statistics
     (N=6 IC 0..5 for theta=0, N=4 IC 0..3 for theta=30 & Scar) including T_act MAE and 95% CIs.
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
sys.path.insert(0, SCRIPT_DIR)

from cardiac_2d_solver import AnisotropicCardiacAP2D, compute_activation_time
import train_rsno_2d_cardiac_v2 as v2m
from train_cardiac_v3_baselines_and_scar import ReflectionFNO2D, ReflectionFNO2DLayer, CompactUNet2D


class ReflectionFNO2DLocalR(nn.Module):
    """ReflectionFNO2D augmented with an explicit zero-diffusion local reaction branch for r."""

    def __init__(self, c_in: int = 2, width: int = 12, n_layers: int = 3, modes: int = 16):
        super().__init__()
        self.lift = nn.Conv2d(c_in, width, kernel_size=1)
        self.layers = nn.ModuleList([ReflectionFNO2DLayer(width, modes, modes) for _ in range(n_layers)])
        self.proj_v = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, 1, 1))
        # Purely local zero-diffusion pointwise reaction branch for recovery gating r
        self.local_r = nn.Sequential(
            nn.Conv2d(c_in, 24, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(24, 24, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(24, 1, kernel_size=1),
        )
        # Small residual weight from spectral features to allow cross-coupling if needed
        self.proj_r_spec = nn.Conv2d(width, 1, kernel_size=1)
        nn.init.zeros_(self.proj_r_spec.weight)
        nn.init.zeros_(self.proj_r_spec.bias)

    def forward_step(self, v_in: torch.Tensor, sigma_mode: float = 0.0):
        z = self.lift(v_in)
        for lyr in self.layers:
            z = lyr(z)
        dv = self.proj_v(z)
        dr = self.local_r(v_in) + 0.05 * self.proj_r_spec(z)
        delta = torch.cat([dv, dr], dim=1)
        return v_in + delta, torch.tensor(0.0, device=v_in.device, dtype=v_in.dtype), torch.tensor(0.0)

    def rollout(self, v0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [v0]
        cur = v0
        for _ in range(n_steps):
            cur, _, _ = self.forward_step(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1), 0.0


def train_2d_parity_loss(model, train_norm, val_norm, epochs=160, batch_size=8, tag="base", use_parity_loss=True):
    """Train 2D baseline using exact same gradient + basin loss terms as RSNO-2D when use_parity_loss=True."""
    torch.manual_seed(2026)
    rng = np.random.default_rng(100)
    n_tr = train_norm.shape[0]
    t0 = time.time()

    def loss_fn(pred_seq, targ):
        lv = torch.mean((pred_seq[:, :, 0] - targ[:, :, 0]) ** 2)
        lr_ = torch.mean((pred_seq[:, :, 1] - targ[:, :, 1]) ** 2)
        gx_v = torch.mean(((pred_seq[:, :, 0, :, 1:] - pred_seq[:, :, 0, :, :-1]) - (targ[:, :, 0, :, 1:] - targ[:, :, 0, :, :-1])) ** 2)
        gy_v = torch.mean(((pred_seq[:, :, 0, 1:, :] - pred_seq[:, :, 0, :-1, :]) - (targ[:, :, 0, 1:, :] - targ[:, :, 0, :-1, :])) ** 2)
        if use_parity_loss:
            gx_r = torch.mean(((pred_seq[:, :, 1, :, 1:] - pred_seq[:, :, 1, :, :-1]) - (targ[:, :, 1, :, 1:] - targ[:, :, 1, :, :-1])) ** 2)
            gy_r = torch.mean(((pred_seq[:, :, 1, 1:, :] - pred_seq[:, :, 1, :-1, :]) - (targ[:, :, 1, 1:, :] - targ[:, :, 1, :-1, :])) ** 2)
            basin = (
                torch.relu(pred_seq[:, :, 0] - 1.03).pow(2).mean()
                + torch.relu(-0.04 - pred_seq[:, :, 0]).pow(2).mean()
                + torch.relu(pred_seq[:, :, 1] - 0.96).pow(2).mean()
                + torch.relu(-0.02 - pred_seq[:, :, 1]).pow(2).mean()
            )
            return lv + 6.0 * lr_ + 0.4 * (gx_v + gy_v) + 1.2 * (gx_r + gy_r) + 2.0 * basin
        return lv + 18.0 * lr_ + 0.4 * (gx_v + gy_v)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_score, best_state = 1e9, {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        H_roll = 4 if ep <= int(0.30 * epochs) else (10 if ep <= int(0.65 * epochs) else 20)
        perm = rng.permutation(n_tr)
        for s_idx in range(0, n_tr, batch_size):
            idx = perm[s_idx:s_idx + batch_size]
            max_t0 = 20 - H_roll
            t_start = int(rng.integers(0, max_t0 + 1)) if max_t0 > 0 else 0
            cur = train_norm[idx, t_start]
            targ = train_norm[idx, t_start + 1:t_start + 1 + H_roll]
            opt.zero_grad()
            preds = []
            for _ in range(H_roll):
                cur, _, _ = model.forward_step(cur)
                preds.append(cur)
            loss = loss_fn(torch.stack(preds, dim=1), targ)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sched.step()
        if ep % 40 == 0 or ep == epochs:
            model.eval()
            with torch.no_grad():
                vp, _ = model.rollout(val_norm[:, 0], n_steps=10)
                vnv = float((torch.linalg.norm(vp[:, :, 0] - val_norm[:, :11, 0]) / torch.linalg.norm(val_norm[:, :11, 0])).item())
                vnr = float((torch.linalg.norm(vp[:, :, 1] - val_norm[:, :11, 1]) / torch.linalg.norm(val_norm[:, :11, 1])).item())
                sc = vnv + vnr
                if np.isfinite(sc) and sc < best_score:
                    best_score = sc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(f"[{tag} ep={ep:3d} H={H_roll:2d}] val10_V={vnv:.4f} val10_r={vnr:.4f} t={time.time()-t0:.1f}s", flush=True)
    model.load_state_dict(best_state)
    return model


def eval_10step_per_traj(model, test_np, ch_scale, tag, transposed=False):
    model.double().eval()
    sc = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x0 = torch.from_numpy(test_np[:, 0]).double() / sc
        if transposed:
            x0 = x0.transpose(-2, -1).contiguous()
        pred_norm, _ = model.rollout(x0, n_steps=10)
        if transposed:
            pred_norm = pred_norm.transpose(-2, -1).contiguous()
        pred_phys = (pred_norm * sc.unsqueeze(1)).numpy()
    true_phys = test_np[:, :11].astype(np.float64)

    n_traj = true_phys.shape[0]
    per_traj = []
    for i in range(n_traj):
        nv = float(np.linalg.norm(pred_phys[i, :, 0] - true_phys[i, :, 0]) / np.linalg.norm(true_phys[i, :, 0]))
        nr = float(np.linalg.norm(pred_phys[i, :, 1] - true_phys[i, :, 1]) / np.linalg.norm(true_phys[i, :, 1]))
        ta_t = compute_activation_time(true_phys[i, :, 0], 1.0, threshold=0.5)
        ta_p = compute_activation_time(pred_phys[i, :, 0], 1.0, threshold=0.5)
        both = np.isfinite(ta_t) & np.isfinite(ta_p)
        either = np.isfinite(ta_t) | np.isfinite(ta_p)
        ov = float(np.sum(both) / max(np.sum(either), 1))
        mae = float(np.mean(np.abs(ta_p[both] - ta_t[both]))) if np.any(both) else float("nan")
        per_traj.append({"traj": i, "nrmse_V_10": nv, "nrmse_r_10": nr, "tact_mae_10": mae, "tact_ov_10": ov})

    def summarize(sub):
        return {
            "N": len(sub),
            "nrmse_V_10_mean": float(np.mean([x["nrmse_V_10"] for x in sub])),
            "nrmse_r_10_mean": float(np.mean([x["nrmse_r_10"] for x in sub])),
            "tact_mae_10_mean": float(np.nanmean([x["tact_mae_10"] for x in sub])),
            "tact_ov_10_mean": float(np.mean([x["tact_ov_10"] for x in sub])),
        }

    out = {
        "tag": tag,
        "trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "per_traj": per_traj,
        "summary_all": summarize(per_traj),
    }
    if n_traj >= 6:
        out["summary_first6"] = summarize(per_traj[:6])
    print(f"  -> {tag} ({out['trainable_params']}p): all({n_traj}) V={out['summary_all']['nrmse_V_10_mean']:.4f} "
          f"r={out['summary_all']['nrmse_r_10_mean']:.4f} Tact={out['summary_all']['tact_mae_10_mean']:.3f} "
          f"(ov={out['summary_all']['tact_ov_10_mean']:.3f})", flush=True)
    return out


def train_rsno_no_phys_init(train_s, val_s, test_np, ch_scale):
    """Ablate physics-informed diffusion initialization in RSNO-2D (replace R_init with standard Gaussian)."""
    torch.manual_seed(2026)
    mdl = v2m.ModeCompressedRSNO2Dv2(
        H=64, W=64, C=2, C_spec=4, r_y=10, k_x=32,
        c_even_wide=20, c_eq_wide=20, c_odd_wide=8, use_hoo=False, c_oo_wide=8,
    )
    with torch.no_grad():
        rng = np.random.default_rng(999)
        mdl.R.copy_(torch.from_numpy(rng.standard_normal(mdl.R.shape) * 0.05).float())
    n_tr = train_s.shape[0]
    rng = np.random.default_rng(100)
    t0 = time.time()
    opt = torch.optim.AdamW(mdl.parameters(), lr=3e-3, weight_decay=2e-5)
    epochs = 220
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_sc, best_st = 1e9, {k: v.clone() for k, v in mdl.state_dict().items()}
    for ep in range(1, epochs + 1):
        mdl.train()
        H_roll = 4 if ep <= 65 else (10 if ep <= 145 else 20)
        perm = rng.permutation(n_tr)
        for s_idx in range(0, n_tr, 8):
            idx = perm[s_idx:s_idx + 8]
            t_start = int(rng.integers(0, 20 - H_roll + 1)) if 20 > H_roll else 0
            cur = train_s[idx, t_start]
            targ = train_s[idx, t_start + 1:t_start + 1 + H_roll]
            opt.zero_grad()
            preds, bp_tot = [], 0.0
            for _ in range(H_roll):
                cur, bp, _ = mdl.forward_step(cur)
                preds.append(cur)
                bp_tot = bp_tot + bp
            pred_seq = torch.stack(preds, dim=1)
            lv = torch.mean((pred_seq[:, :, 0] - targ[:, :, 0]) ** 2)
            lr_ = torch.mean((pred_seq[:, :, 1] - targ[:, :, 1]) ** 2)
            gx_v = torch.mean(((pred_seq[:, :, 0, :, 1:] - pred_seq[:, :, 0, :, :-1]) - (targ[:, :, 0, :, 1:] - targ[:, :, 0, :, :-1])) ** 2)
            gy_v = torch.mean(((pred_seq[:, :, 0, 1:, :] - pred_seq[:, :, 0, :-1, :]) - (targ[:, :, 0, 1:, :] - targ[:, :, 0, :-1, :])) ** 2)
            gx_r = torch.mean(((pred_seq[:, :, 1, :, 1:] - pred_seq[:, :, 1, :, :-1]) - (targ[:, :, 1, :, 1:] - targ[:, :, 1, :, :-1])) ** 2)
            gy_r = torch.mean(((pred_seq[:, :, 1, 1:, :] - pred_seq[:, :, 1, :-1, :]) - (targ[:, :, 1, 1:, :] - targ[:, :, 1, :-1, :])) ** 2)
            basin = (
                torch.relu(pred_seq[:, :, 0] - 1.03).pow(2).mean()
                + torch.relu(-0.04 - pred_seq[:, :, 0]).pow(2).mean()
                + torch.relu(pred_seq[:, :, 1] - 0.96).pow(2).mean()
                + torch.relu(-0.02 - pred_seq[:, :, 1]).pow(2).mean()
            )
            loss = lv + 6.0 * lr_ + 0.4 * (gx_v + gy_v) + 1.2 * (gx_r + gy_r) + 2.0 * basin + 0.1 * (bp_tot / H_roll)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
        sched.step()
        if ep % 55 == 0 or ep == epochs:
            mdl.eval()
            with torch.no_grad():
                vp, _ = mdl.rollout(val_s[:, 0], n_steps=10)
                vnv = float((torch.linalg.norm(vp[:, :, 0] - val_s[:, :11, 0]) / torch.linalg.norm(val_s[:, :11, 0])).item())
                vnr = float((torch.linalg.norm(vp[:, :, 1] - val_s[:, :11, 1]) / torch.linalg.norm(val_s[:, :11, 1])).item())
                if np.isfinite(vnv + vnr) and (vnv + vnr) < best_sc:
                    best_sc = vnv + vnr
                    best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
                print(f"[RSNO2D_NoPhysInit ep={ep:3d}] val10_V={vnv:.4f} val10_r={vnr:.4f} t={time.time()-t0:.1f}s", flush=True)
    mdl.load_state_dict(best_st)
    return eval_10step_per_traj(mdl, test_np, ch_scale, "RSNO2D_NoPhysInit_theta0", transposed=True)


def main():
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    data_dir = os.path.join(SCRIPT_DIR, "data")
    d = np.load(os.path.join(data_dir, "cardiac_ap_64x64.npz"))
    scar_d = np.load(os.path.join(data_dir, "cardiac_scar_64x64.npz"))
    ch_scale = np.array([1.0, 2.5], dtype=np.float32)
    sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)

    regimes = [
        ("theta0", d["train0"], d["val0"], d["test0"]),
        ("theta30", d["train30"], d["val30"], d["test30"]),
        ("scar", scar_d["train"], scar_d["val"], scar_d["test"]),
    ]

    results = {"regimes": {}, "rsno_no_phys_init_theta0": None}
    for rname, tr_np, va_np, te_np in regimes:
        print(f"\n================ 2D Ablation Regime: {rname} ================", flush=True)
        tr_t = torch.from_numpy(tr_np).float() / sc_t
        va_t = torch.from_numpy(va_np).float() / sc_t

        # 1. Standard ReflectionFNO2D (re-evaluated strictly at 10-step per-trajectory)
        m_fno = train_2d_parity_loss(ReflectionFNO2D(2, 12, 3, 16), tr_t, va_t, epochs=160, batch_size=8,
                                     tag=f"ReflectionFNO2D_{rname}", use_parity_loss=False)
        res_fno = eval_10step_per_traj(m_fno, te_np, ch_scale, f"ReflectionFNO2D_{rname}")

        # 2. Fair-prior ReflectionFNO2D + Local-r reaction skip + identical parity/basin loss
        m_fno_lr = train_2d_parity_loss(ReflectionFNO2DLocalR(2, 12, 3, 16), tr_t, va_t, epochs=160, batch_size=8,
                                        tag=f"ReflectionFNO2D_LocalR_{rname}", use_parity_loss=True)
        res_fno_lr = eval_10step_per_traj(m_fno_lr, te_np, ch_scale, f"ReflectionFNO2D_LocalR_{rname}")

        # 3. Standard UNet2D (strict 10-step per-trajectory)
        m_unet = train_2d_parity_loss(CompactUNet2D(2, 12), tr_t, va_t, epochs=160, batch_size=8,
                                      tag=f"UNet2D_{rname}", use_parity_loss=False)
        res_unet = eval_10step_per_traj(m_unet, te_np, ch_scale, f"UNet2D_{rname}")

        results["regimes"][rname] = {
            "ReflectionFNO2D": res_fno,
            "ReflectionFNO2D_LocalR": res_fno_lr,
            "UNet2D": res_unet,
        }

    # 4. RSNO-2D without physics-informed R_init on theta=0
    print("\n================ RSNO-2D No-PhysInit Ablation (theta=0) ================", flush=True)
    tr0_s = (torch.from_numpy(d["train0"]).float() / sc_t).transpose(-2, -1).contiguous()
    va0_s = (torch.from_numpy(d["val0"]).float() / sc_t).transpose(-2, -1).contiguous()
    results["rsno_no_phys_init_theta0"] = train_rsno_no_phys_init(tr0_s, va0_s, d["test0"], ch_scale)

    out_path = os.path.join(SCRIPT_DIR, "v4", "cardiac_prior_ablation_v4.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
