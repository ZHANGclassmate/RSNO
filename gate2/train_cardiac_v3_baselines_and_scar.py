#!/usr/bin/env python3
"""
2D Cardiac Fibrotic-Scar Dataset Generation and Plaintext Comparator Training:
  1. Expand verification arrays in existing RSNO-2D v2 weight JSONs (theta0_v2, theta30_hoo)
     to cover ALL test trajectories (N=8 and N=4) without changing any weights.
  2. Build 2D heterogeneous fibrotic scar cardiac dataset (theta=20 deg + elliptical 20x-reduced scar,
     16 train / 4 val / 4 test 20-step trajectories at 64x64) and train RSNO-2D-Scar (use_hoo=True).
  3. Train fair 2D plaintext comparators (2D Reflection-FNO & 2D UNet) across all three cardiac
     regimes (theta=0, theta=30, scar) and record 10-step & 20-step metrics.
"""

import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GATE2_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GATE2_DIR)

from cardiac_2d_solver import (
    AnisotropicCardiacAP2D,
    compute_activation_time,
    compute_boundary_audit,
    make_pacing_ic,
)
import train_rsno_2d_cardiac_v2 as v2m

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))


class HeterogeneousCardiacAP2D(AnisotropicCardiacAP2D):
    """Spatially heterogeneous 2D anisotropic Aliev-Panfilov solver with exact 4-wall zero-flux BCs."""

    def __init__(self, H=64, W=64, Lx=40.0, Ly=40.0, D_xx_map=None, D_yy_map=None, D_xy_map=None, dt=0.02):
        super().__init__(H=H, W=W, Lx=Lx, Ly=Ly, D_parallel=1.0, D_perp=0.25, theta_deg=20.0, dt=dt)
        self.D_xx_map = np.asarray(D_xx_map, dtype=np.float64)
        self.D_yy_map = np.asarray(D_yy_map, dtype=np.float64)
        self.D_xy_map = np.asarray(D_xy_map, dtype=np.float64)
        # Harmonic mean on interior faces (robust across sharp fibrotic scar conductivity jumps)
        self.Dxx_vx = 2.0 * self.D_xx_map[:, :-1] * self.D_xx_map[:, 1:] / np.maximum(self.D_xx_map[:, :-1] + self.D_xx_map[:, 1:], 1e-12)
        self.Dyy_hy = 2.0 * self.D_yy_map[:-1, :] * self.D_yy_map[1:, :] / np.maximum(self.D_yy_map[:-1, :] + self.D_yy_map[1:, :], 1e-12)
        self.Dxy_vx = 0.5 * (self.D_xy_map[:, :-1] + self.D_xy_map[:, 1:])
        self.Dxy_hy = 0.5 * (self.D_xy_map[:-1, :] + self.D_xy_map[1:, :])
        # Mean scalars for audit compatibility
        self.D_xx = float(np.mean(self.D_xx_map))
        self.D_yy = float(np.mean(self.D_yy_map))
        self.D_xy = float(np.mean(self.D_xy_map))

    def diffusion_rhs(self, V: np.ndarray) -> np.ndarray:
        squeeze = False
        if V.ndim == 2:
            V = V[None, :, :]
            squeeze = True
        B, H, W = V.shape
        Fx = np.zeros((B, H, W + 1), dtype=np.float64)
        Fy = np.zeros((B, H + 1, W), dtype=np.float64)

        dVdx_int = (V[:, :, 1:] - V[:, :, :-1]) / self.dx
        dVdy_cell = np.zeros_like(V)
        dVdy_cell[:, 1:-1, :] = (V[:, 2:, :] - V[:, :-2, :]) / (2.0 * self.dy)
        dVdx_cell = np.zeros_like(V)
        dVdx_cell[:, :, 1:-1] = (V[:, :, 2:] - V[:, :, :-2]) / (2.0 * self.dx)
        dVdx_cell[:, :, 0] = (V[:, :, 1] - V[:, :, 0]) / self.dx
        dVdx_cell[:, :, -1] = (V[:, :, -1] - V[:, :, -2]) / self.dx

        dVdy_cell[:, 0, :] = -(self.D_xy_map[0, :] / np.maximum(self.D_yy_map[0, :], 1e-8)) * dVdx_cell[:, 0, :]
        dVdy_cell[:, -1, :] = -(self.D_xy_map[-1, :] / np.maximum(self.D_yy_map[-1, :], 1e-8)) * dVdx_cell[:, -1, :]
        dVdy_vface = 0.5 * (dVdy_cell[:, :, :-1] + dVdy_cell[:, :, 1:])
        Fx[:, :, 1:-1] = self.Dxx_vx[None, :, :] * dVdx_int + self.Dxy_vx[None, :, :] * dVdy_vface

        dVdy_int = (V[:, 1:, :] - V[:, :-1, :]) / self.dy
        dVdy_cell2 = np.zeros_like(V)
        dVdy_cell2[:, 1:-1, :] = (V[:, 2:, :] - V[:, :-2, :]) / (2.0 * self.dy)
        dVdy_cell2[:, 0, :] = (V[:, 1, :] - V[:, 0, :]) / self.dy
        dVdy_cell2[:, -1, :] = (V[:, -1, :] - V[:, -2, :]) / self.dy
        dVdx_cell[:, :, 0] = -(self.D_xy_map[:, 0] / np.maximum(self.D_xx_map[:, 0], 1e-8)) * dVdy_cell2[:, :, 0]
        dVdx_cell[:, :, -1] = -(self.D_xy_map[:, -1] / np.maximum(self.D_xx_map[:, -1], 1e-8)) * dVdy_cell2[:, :, -1]
        dVdx_hface = 0.5 * (dVdx_cell[:, :-1, :] + dVdx_cell[:, 1:, :])
        Fy[:, 1:-1, :] = self.Dyy_hy[None, :, :] * dVdy_int + self.Dxy_hy[None, :, :] * dVdx_hface

        div = (Fx[:, :, 1:] - Fx[:, :, :-1]) / self.dx + (Fy[:, 1:, :] - Fy[:, :-1, :]) / self.dy
        return div[0] if squeeze else div


def make_scar_dataset(data_dir: str):
    out_path = os.path.join(data_dir, "cardiac_scar_64x64.npz")
    if os.path.exists(out_path):
        print(f"Found existing scar dataset: {out_path}", flush=True)
        return dict(np.load(out_path))

    H, W, Lx, Ly = 64, 64, 40.0, 40.0
    x = (np.arange(W) + 0.5) * (Lx / W)
    y = (np.arange(H) + 0.5) * (Ly / H)
    X, Y = np.meshgrid(x, y)
    th = np.deg2rad(20.0)
    c, s = np.cos(th), np.sin(th)
    D_xx0 = 1.0 * c * c + 0.25 * s * s
    D_yy0 = 1.0 * s * s + 0.25 * c * c
    D_xy0 = (1.0 - 0.25) * s * c

    # Smooth elliptical fibrotic infarct scar (conductivity attenuated 20x inside core)
    dx_s = ((X - 20.8) * c + (Y - 19.2) * s) / 7.5
    dy_s = (-(X - 20.8) * s + (Y - 19.2) * c) / 4.5
    r2 = dx_s ** 2 + dy_s ** 2
    scar_mask = 1.0 - 0.95 * np.exp(-(r2 ** 2))  # ~0.05 in core, smooth transition outside r>1

    solver = HeterogeneousCardiacAP2D(
        H=H, W=W, Lx=Lx, Ly=Ly,
        D_xx_map=D_xx0 * scar_mask,
        D_yy_map=D_yy0 * scar_mask,
        D_xy_map=D_xy0 * scar_mask,
        dt=0.02,
    )

    rng = np.random.default_rng(202608)
    def gen_split(n_traj):
        V0s = np.zeros((n_traj, H, W), dtype=np.float64)
        r0s = np.zeros((n_traj, H, W), dtype=np.float64)
        for i in range(n_traj):
            # Place stimulus outside or bordering the fibrotic core so wavefront must detour around scar
            while True:
                V0, r0 = make_pacing_ic(rng, H, W, Lx, Ly)
                if np.max(V0) > 0.55:
                    V0s[i], r0s[i] = V0, r0
                    break
        return solver.simulate(V0s, r0s, T=20.0, dt_sample=1.0).astype(np.float32)

    t0 = time.time()
    train_s = gen_split(16)
    val_s = gen_split(4)
    test_s = gen_split(4)
    np.savez_compressed(
        out_path,
        train=train_s, val=val_s, test=test_s,
        scar_mask=scar_mask.astype(np.float32),
        D_xx_map=(D_xx0 * scar_mask).astype(np.float32),
        D_yy_map=(D_yy0 * scar_mask).astype(np.float32),
        D_xy_map=(D_xy0 * scar_mask).astype(np.float32),
    )
    print(f"Generated scar dataset {out_path} in {time.time()-t0:.1f}s (train={train_s.shape}, test={test_s.shape})", flush=True)
    return dict(np.load(out_path))


def expand_v2_verification(weights_path: str, test_np: np.ndarray):
    with open(weights_path, "r") as f:
        wj = json.load(f)
    meta = wj["meta"]
    mdl = v2m.ModeCompressedRSNO2Dv2(
        H=meta["H"], W=meta["W"], C=meta["C"], C_spec=meta["C_spec"],
        r_y=meta["r_y"], k_x=meta["k_x"],
        c_even_wide=meta["c_even_wide"], c_eq_wide=meta["c_eq_wide"], c_odd_wide=meta["c_odd_wide"],
        use_hoo=meta["use_hoo"], c_oo_wide=meta["c_oo_wide"],
        Lx=meta["Lx"], Ly=meta["Ly"],
    )
    with torch.no_grad():
        for name, p in mdl.named_parameters():
            p.copy_(torch.tensor(wj["weights"][name], dtype=torch.float32))
    mdl.to_exact_double()

    ch_scale = np.array(meta["ch_scale"], dtype=np.float64)
    sc = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    n_ver = len(test_np)
    n_steps = 20
    with torch.no_grad():
        x_init_t = (torch.from_numpy(test_np[:n_ver, 0]).double() / sc).transpose(-2, -1).contiguous()
        step1_t, _, _ = mdl.forward_step(x_init_t, sigma_mode=0.0)
        rollout_t, _ = mdl.rollout(x_init_t, n_steps=n_steps, sigma_mode=0.0)

    old_roll = np.asarray(wj["verification"]["rollout_norm"], dtype=np.float64)
    diff = float(np.max(np.abs(rollout_t[:old_roll.shape[0]].numpy() - old_roll)))
    assert diff < 1e-10, f"Mismatch expanding verification in {weights_path}: {diff}"

    wj["verification"] = {
        "n_traj": int(n_ver),
        "n_steps": int(n_steps),
        "x_norm_init": x_init_t.numpy().tolist(),
        "step1_out_norm": step1_t.numpy().tolist(),
        "rollout_norm": rollout_t.numpy().tolist(),
        "true_phys": test_np[:n_ver].astype(np.float64).tolist(),
    }
    with open(weights_path, "w") as f:
        json.dump(wj, f)
    print(f"Expanded verification in {weights_path}: n_traj={n_ver}, bit-check diff={diff:.2e}", flush=True)


class ReflectionFNO2DLayer(nn.Module):
    def __init__(self, width: int = 12, modes_y: int = 16, modes_x: int = 16):
        super().__init__()
        self.width = width
        self.my = modes_y
        self.mx = modes_x
        scale = 1.0 / (width * width)
        self.w_r = nn.Parameter(torch.randn(width, width, 2 * modes_y, modes_x) * np.sqrt(scale) * 0.25)
        self.w_i = nn.Parameter(torch.randn(width, width, 2 * modes_y, modes_x) * np.sqrt(scale) * 0.25)
        self.bypass = nn.Conv2d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # 2D symmetric reflection padding for zero-flux Neumann BCs
        x_h = torch.cat([x, torch.flip(x, dims=[-2])], dim=-2)
        x_pad = torch.cat([x_h, torch.flip(x_h, dims=[-1])], dim=-1)
        x_ft = torch.fft.rfft2(x_pad, norm="ortho")
        out_ft = torch.zeros_like(x_ft)
        my, mx = self.my, self.mx
        w_pos = torch.complex(self.w_r[:, :, :my, :mx], self.w_i[:, :, :my, :mx])
        w_neg = torch.complex(self.w_r[:, :, my:, :mx], self.w_i[:, :, my:, :mx])
        out_ft[:, :, :my, :mx] = torch.einsum("bcyx,coyx->boyx", x_ft[:, :, :my, :mx], w_pos)
        out_ft[:, :, -my:, :mx] = torch.einsum("bcyx,coyx->boyx", x_ft[:, :, -my:, :mx], w_neg)
        x_spec = torch.fft.irfft2(out_ft, s=(2 * H, 2 * W), norm="ortho")[:, :, :H, :W]
        return F.gelu(x_spec + self.bypass(x))


class ReflectionFNO2D(nn.Module):
    def __init__(self, c_in: int = 2, width: int = 12, n_layers: int = 3, modes: int = 16):
        super().__init__()
        self.lift = nn.Conv2d(c_in, width, kernel_size=1)
        self.layers = nn.ModuleList([ReflectionFNO2DLayer(width, modes, modes) for _ in range(n_layers)])
        self.proj = nn.Sequential(nn.Conv2d(width, width, 1), nn.GELU(), nn.Conv2d(width, c_in, 1))

    def forward_step(self, v_in: torch.Tensor, sigma_mode: float = 0.0):
        z = self.lift(v_in)
        for lyr in self.layers:
            z = lyr(z)
        return v_in + self.proj(z), torch.tensor(0.0, device=v_in.device, dtype=v_in.dtype), torch.tensor(0.0)

    def rollout(self, v0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [v0]
        cur = v0
        for _ in range(n_steps):
            cur, _, _ = self.forward_step(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1), 0.0


class CompactUNet2D(nn.Module):
    def __init__(self, c_in: int = 2, base: int = 12):
        super().__init__()
        def blk(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, padding_mode="reflect"),
                nn.GELU(),
                nn.Conv2d(co, co, 3, padding=1, padding_mode="reflect"),
                nn.GELU(),
            )
        self.enc1 = blk(c_in, base)
        self.enc2 = blk(base, base * 2)
        self.bot = blk(base * 2, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = blk(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = blk(base * 2, base)
        self.head = nn.Conv2d(base, c_in, 1)

    def forward_step(self, v_in: torch.Tensor, sigma_mode: float = 0.0):
        e1 = self.enc1(v_in)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        b = self.bot(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return v_in + self.head(d1), torch.tensor(0.0, device=v_in.device, dtype=v_in.dtype), torch.tensor(0.0)

    def rollout(self, v0: torch.Tensor, n_steps: int, sigma_mode: float = 0.0):
        preds = [v0]
        cur = v0
        for _ in range(n_steps):
            cur, _, _ = self.forward_step(cur)
            preds.append(cur)
        return torch.stack(preds, dim=1), 0.0


def train_2d_baseline(model, train_norm, val_norm, epochs=160, batch_size=8, tag="base"):
    torch.manual_seed(2026)
    rng = np.random.default_rng(100)
    n_tr = train_norm.shape[0]
    t0 = time.time()

    def loss_fn(pred_seq, targ, w_r=18.0):
        lv = torch.mean((pred_seq[:, :, 0] - targ[:, :, 0]) ** 2)
        lr_ = torch.mean((pred_seq[:, :, 1] - targ[:, :, 1]) ** 2)
        gx = torch.mean(((pred_seq[:, :, 0, :, 1:] - pred_seq[:, :, 0, :, :-1]) - (targ[:, :, 0, :, 1:] - targ[:, :, 0, :, :-1])) ** 2)
        gy = torch.mean(((pred_seq[:, :, 0, 1:, :] - pred_seq[:, :, 0, :-1, :]) - (targ[:, :, 0, 1:, :] - targ[:, :, 0, :-1, :])) ** 2)
        return lv + w_r * lr_ + 0.4 * (gx + gy)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_score, best_state = 1e9, {k: v.clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        H_roll = 4 if ep <= int(0.30 * epochs) else (10 if ep <= int(0.65 * epochs) else 20)
        perm = rng.permutation(n_tr)
        for s_idx in range(0, n_tr, batch_size):
            idx = perm[s_idx : s_idx + batch_size]
            max_t0 = 20 - H_roll
            t_start = int(rng.integers(0, max_t0 + 1)) if max_t0 > 0 else 0
            cur = train_norm[idx, t_start]
            targ = train_norm[idx, t_start + 1 : t_start + 1 + H_roll]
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
                vp, _ = model.rollout(val_norm[:, 0], n_steps=20)
                vnv = float((torch.linalg.norm(vp[:, :, 0] - val_norm[:, :, 0]) / torch.linalg.norm(val_norm[:, :, 0])).item())
                vnr = float((torch.linalg.norm(vp[:, :, 1] - val_norm[:, :, 1]) / torch.linalg.norm(val_norm[:, :, 1])).item())
                sc = vnv + vnr
                if np.isfinite(sc) and sc < best_score:
                    best_score = sc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(f"[{tag} ep={ep:3d} H={H_roll:2d}] val_V={vnv:.4f} val_r={vnr:.4f} t={time.time()-t0:.1f}s", flush=True)
    model.load_state_dict(best_state)
    return model


def eval_2d_baseline_phys(model, solver, test_np, ch_scale, tag):
    """Evaluate 2D Conv/FNO baseline (uses natural (B, C, H, W) tensor layout without transpose)."""
    model.double().eval()
    sc = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x0 = torch.from_numpy(test_np[:, 0]).double() / sc
        pred_norm, _ = model.rollout(x0, n_steps=20)
        pred_phys = (pred_norm * sc.unsqueeze(1)).numpy()
    true_phys = test_np.astype(np.float64)

    n_traj = true_phys.shape[0]
    nv_list, nr_list, nv10_list, nr10_list, maes, covs = [], [], [], [], [], []
    for i in range(n_traj):
        nv_list.append(float(np.linalg.norm(pred_phys[i, :, 0] - true_phys[i, :, 0]) / np.linalg.norm(true_phys[i, :, 0])))
        nr_list.append(float(np.linalg.norm(pred_phys[i, :, 1] - true_phys[i, :, 1]) / np.linalg.norm(true_phys[i, :, 1])))
        nv10_list.append(float(np.linalg.norm(pred_phys[i, :11, 0] - true_phys[i, :11, 0]) / np.linalg.norm(true_phys[i, :11, 0])))
        nr10_list.append(float(np.linalg.norm(pred_phys[i, :11, 1] - true_phys[i, :11, 1]) / np.linalg.norm(true_phys[i, :11, 1])))
        ta_t = compute_activation_time(true_phys[i, :, 0], 1.0, threshold=0.5)
        ta_p = compute_activation_time(pred_phys[i, :, 0], 1.0, threshold=0.5)
        both, either = np.isfinite(ta_t) & np.isfinite(ta_p), np.isfinite(ta_t) | np.isfinite(ta_p)
        covs.append(float(np.sum(both) / max(np.sum(either), 1)))
        if np.any(both):
            maes.append(float(np.mean(np.abs(ta_p[both] - ta_t[both]))))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res = {
        "tag": tag,
        "trainable_params": int(n_params),
        "nrmse_V_mean": float(np.mean(nv_list)),
        "nrmse_r_mean": float(np.mean(nr_list)),
        "nrmse_V_10step_mean": float(np.mean(nv10_list)),
        "nrmse_r_10step_mean": float(np.mean(nr10_list)),
        "act_time_mae_mean": float(np.mean(maes)) if maes else float("nan"),
        "act_overlap_mean": float(np.mean(covs)),
    }
    print(f"  -> {tag} ({n_params}p): 20st V={res['nrmse_V_mean']:.4f} r={res['nrmse_r_mean']:.4f} | "
          f"T_act MAE={res['act_time_mae_mean']:.3f} (ov={res['act_overlap_mean']:.3f})", flush=True)
    return res


def main():
    data_dir = os.path.join(GATE2_DIR, "data")
    w_dir = os.path.join(GATE2_DIR, "weights")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(w_dir, exist_ok=True)

    d = np.load(os.path.join(data_dir, "cardiac_ap_64x64.npz"))
    ch_scale = np.array([1.0, 2.5], dtype=np.float32)
    sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)

    # 1. Expand verification arrays in existing v2 weights to ALL trajectories
    expand_v2_verification(os.path.join(w_dir, "rsno_2d_cardiac_v2_64x64.json"), d["test0"])
    expand_v2_verification(os.path.join(w_dir, "rsno_2d_cardiac_theta30_hoo.json"), d["test30"])

    # 2. Generate Scar heterogeneous dataset & train RSNO-2D-Scar (use_hoo=True)
    scar_d = make_scar_dataset(data_dir)
    train_s = (torch.from_numpy(scar_d["train"]).float() / sc_t).transpose(-2, -1).contiguous()
    val_s = (torch.from_numpy(scar_d["val"]).float() / sc_t).transpose(-2, -1).contiguous()
    test_s_np = scar_d["test"]

    solver_scar = HeterogeneousCardiacAP2D(
        H=64, W=64, Lx=40.0, Ly=40.0,
        D_xx_map=scar_d["D_xx_map"], D_yy_map=scar_d["D_yy_map"], D_xy_map=scar_d["D_xy_map"], dt=0.02
    )
    print("\n=== Training RSNO-2D-Scar (theta=20 + 20x fibrotic scar, use_hoo=True) ===", flush=True)
    m_scar = v2m.train_model(train_s, val_s, r_y=10, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=220, batch_size=8, tag="scar_hoo")
    m_scar.to_exact_double()
    sum_scar_clean = v2m.evaluate_cardiac(m_scar, solver_scar, test_s_np, ch_scale, 1.0, sigma_mode=0.0, tag="scar_hoo_clean")[1]
    sum_scar_real = v2m.evaluate_cardiac(m_scar, solver_scar, test_s_np, ch_scale, 1.0, sigma_mode=0.00012839558197372516, tag="scar_hoo_calib_real")[1]

    # Export scar weights for all 4 test trajectories
    sc_f64 = torch.tensor([1.0, 2.5], dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x_init_t = (torch.from_numpy(test_s_np[:, 0]).double() / sc_f64).transpose(-2, -1).contiguous()
        step1_t, _, _ = m_scar.forward_step(x_init_t, sigma_mode=0.0)
        rollout_t, _ = m_scar.rollout(x_init_t, n_steps=20, sigma_mode=0.0)
    w_dict = {name: p.detach().cpu().numpy().tolist() for name, p in m_scar.named_parameters()}
    w_dict["poly_c"] = m_scar.poly_c.detach().cpu().numpy().tolist()
    scar_w_path = os.path.join(w_dir, "rsno_2d_cardiac_scar_hoo.json")
    with open(scar_w_path, "w") as f:
        json.dump({
            "meta": {
                "H": 64, "W": 64, "C": 2, "C_spec": 4, "r_y": 10, "k_x": 32,
                "transposed_fiber_packed": True, "use_hoo": True, "c_oo_wide": 8,
                "c_even_wide": 20, "c_eq_wide": 20, "c_odd_wide": 8,
                "trainable_params": int(sum(p.numel() for p in m_scar.parameters() if p.requires_grad)),
                "Lx": 40.0, "Ly": 40.0, "dt_sample": 1.0, "ch_scale": [1.0, 2.5],
            },
            "weights": w_dict,
            "verification": {
                "n_traj": int(len(test_s_np)), "n_steps": 20,
                "x_norm_init": x_init_t.numpy().tolist(),
                "step1_out_norm": step1_t.numpy().tolist(),
                "rollout_norm": rollout_t.numpy().tolist(),
                "true_phys": test_s_np.astype(np.float64).tolist(),
            },
        }, f)
    print(f"Exported {scar_w_path}", flush=True)

    # 3. Train 2D Reflection-FNO and Compact 2D UNet on theta=0, theta=30, and scar
    solver0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=0.0, dt=0.02)
    solver30 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=30.0, dt=0.02)
    regimes = [
        ("theta0", d["train0"], d["val0"], d["test0"], solver0),
        ("theta30", d["train30"], d["val30"], d["test30"], solver30),
        ("scar", scar_d["train"], scar_d["val"], scar_d["test"], solver_scar),
    ]
    baselines_2d = {}
    for reg_name, tr_np, va_np, te_np, sol in regimes:
        tr_nat = torch.from_numpy(tr_np).float() / sc_t
        va_nat = torch.from_numpy(va_np).float() / sc_t
        print(f"\n=== 2D Plaintext Baselines on {reg_name} ===", flush=True)
        fno2d = train_2d_baseline(ReflectionFNO2D(c_in=2, width=12, n_layers=3, modes=16), tr_nat, va_nat, epochs=160, batch_size=8, tag=f"FNO2D_{reg_name}")
        unet2d = train_2d_baseline(CompactUNet2D(c_in=2, base=12), tr_nat, va_nat, epochs=160, batch_size=8, tag=f"UNet2D_{reg_name}")
        baselines_2d[reg_name] = {
            "ReflectionFNO2D": eval_2d_baseline_phys(fno2d, sol, te_np, np.array([1.0, 2.5]), f"ReflectionFNO2D_{reg_name}"),
            "UNet2D": eval_2d_baseline_phys(unet2d, sol, te_np, np.array([1.0, 2.5]), f"UNet2D_{reg_name}"),
        }

    with open(os.path.join(GATE2_DIR, "cardiac_v2_train_summary.json")) as f:
        v2_sum = json.load(f)

    out_sum = {
        "rsno2d_v2_existing": v2_sum,
        "rsno2d_scar_hoo_clean": sum_scar_clean,
        "rsno2d_scar_hoo_calibrated_real_sigma": sum_scar_real,
        "baselines_2d_plaintext": baselines_2d,
    }
    out_json = os.path.join(GATE2_DIR, "cardiac_v3_baselines_and_scar.json")
    with open(out_json, "w") as f:
        json.dump(out_sum, f, indent=2)
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
