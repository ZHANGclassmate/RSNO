#!/usr/bin/env python3
"""
Evaluate 20-step plaintext slow-recovery (r) and potential (V) stability across
matched trajectories (N=6 IC 0..5 for theta=0, N=4 for theta=30 and Scar)
comparing RSNO-2D against ReflectionFNO2D, ReflectionFNO2D+Local-r, and UNet2D.
"""

import json
import os
import sys
import time
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from cardiac_2d_solver import compute_activation_time
import train_rsno_2d_cardiac_v2 as v2m
from train_cardiac_v3_baselines_and_scar import ReflectionFNO2D, CompactUNet2D
from ablate_cardiac_priors_v4 import ReflectionFNO2DLocalR, train_2d_parity_loss


def eval_20step_curves(pred_phys, true_phys):
    """pred_phys, true_phys: (N, 21, 2, 64, 64) matched trajectories."""
    n_traj = true_phys.shape[0]
    nv10, nr10, nv20, nr20 = [], [], [], []
    per_step_V = np.zeros((n_traj, 20), dtype=np.float64)
    per_step_r = np.zeros((n_traj, 20), dtype=np.float64)
    for i in range(n_traj):
        nv10.append(float(np.linalg.norm(pred_phys[i, :11, 0] - true_phys[i, :11, 0]) / np.linalg.norm(true_phys[i, :11, 0])))
        nr10.append(float(np.linalg.norm(pred_phys[i, :11, 1] - true_phys[i, :11, 1]) / np.linalg.norm(true_phys[i, :11, 1])))
        nv20.append(float(np.linalg.norm(pred_phys[i, :21, 0] - true_phys[i, :21, 0]) / np.linalg.norm(true_phys[i, :21, 0])))
        nr20.append(float(np.linalg.norm(pred_phys[i, :21, 1] - true_phys[i, :21, 1]) / np.linalg.norm(true_phys[i, :21, 1])))
        for t in range(1, 21):
            per_step_V[i, t - 1] = float(np.linalg.norm(pred_phys[i, t, 0] - true_phys[i, t, 0]) / max(np.linalg.norm(true_phys[i, t, 0]), 1e-8))
            per_step_r[i, t - 1] = float(np.linalg.norm(pred_phys[i, t, 1] - true_phys[i, t, 1]) / max(np.linalg.norm(true_phys[i, t, 1]), 1e-8))
    return {
        "N": int(n_traj),
        "nrmse_V_10_mean": float(np.mean(nv10)),
        "nrmse_r_10_mean": float(np.mean(nr10)),
        "nrmse_V_20_mean": float(np.mean(nv20)),
        "nrmse_r_20_mean": float(np.mean(nr20)),
        "per_step_V_mean": per_step_V.mean(axis=0).tolist(),
        "per_step_r_mean": per_step_r.mean(axis=0).tolist(),
    }


def main():
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    data_dir = os.path.join(SCRIPT_DIR, "data")
    w_dir = os.path.join(SCRIPT_DIR, "weights")
    d = np.load(os.path.join(data_dir, "cardiac_ap_64x64.npz"))
    scar_d = np.load(os.path.join(data_dir, "cardiac_scar_64x64.npz"))
    ch_scale = np.array([1.0, 2.5], dtype=np.float32)
    sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)
    sc_f64 = torch.tensor([1.0, 2.5], dtype=torch.float64).view(1, 2, 1, 1)

    regimes = [
        ("theta0", d["train0"], d["val0"], d["test0"][:6], "rsno_2d_cardiac_v2_64x64.json"),
        ("theta30", d["train30"], d["val30"], d["test30"][:4], "rsno_2d_cardiac_theta30_hoo.json"),
        ("scar", scar_d["train"], scar_d["val"], scar_d["test"][:4], "rsno_2d_cardiac_scar_hoo.json"),
    ]

    out = {}
    for rname, tr_np, va_np, te_np, w_fn in regimes:
        print(f"\n=== 20-step Long-Horizon Eval: {rname} (N={len(te_np)}) ===", flush=True)
        # 1. RSNO-2D exact saved verification rollout (20 steps)
        wt = json.load(open(os.path.join(w_dir, w_fn)))
        n_m = len(te_np)
        rsno_norm = np.asarray(wt["verification"]["rollout_norm"][:n_m], dtype=np.float64)
        rsno_phys = np.swapaxes(rsno_norm, -2, -1) * np.array([1.0, 2.5])[None, None, :, None, None]
        res_rsno = eval_20step_curves(rsno_phys, te_np.astype(np.float64))
        print(f"  RSNO-2D: 10st V={res_rsno['nrmse_V_10_mean']:.4f} r={res_rsno['nrmse_r_10_mean']:.4f} | "
              f"20st V={res_rsno['nrmse_V_20_mean']:.4f} r={res_rsno['nrmse_r_20_mean']:.4f}", flush=True)

        tr_t = torch.from_numpy(tr_np).float() / sc_t
        va_t = torch.from_numpy(va_np).float() / sc_t
        x0 = torch.from_numpy(te_np[:, 0]).double() / sc_f64

        regime_res = {"RSNO2D_PT": res_rsno}
        for tag, mdl, par_loss in [
            ("ReflectionFNO2D", ReflectionFNO2D(2, 12, 3, 16), False),
            ("ReflectionFNO2D_LocalR", ReflectionFNO2DLocalR(2, 12, 3, 16), True),
            ("UNet2D", CompactUNet2D(2, 12), False),
        ]:
            train_2d_parity_loss(mdl, tr_t, va_t, epochs=160, batch_size=8, tag=f"{tag}_{rname}", use_parity_loss=par_loss)
            mdl.double().eval()
            with torch.no_grad():
                pred_norm, _ = mdl.rollout(x0, n_steps=20)
                pred_phys = (pred_norm * sc_f64.unsqueeze(1)).numpy()
            rr = eval_20step_curves(pred_phys, te_np.astype(np.float64))
            regime_res[tag] = rr
            print(f"  {tag:22s}: 10st V={rr['nrmse_V_10_mean']:.4f} r={rr['nrmse_r_10_mean']:.4f} | "
                  f"20st V={rr['nrmse_V_20_mean']:.4f} r={rr['nrmse_r_20_mean']:.4f}", flush=True)
        out[rname] = regime_res

    out_path = os.path.join(SCRIPT_DIR, "v4", "cardiac_20step_long_horizon_v41.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
