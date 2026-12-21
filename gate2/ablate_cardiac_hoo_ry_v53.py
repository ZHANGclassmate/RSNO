#!/usr/bin/env python3
"""
2D Cardiac Plaintext Ablation:
  1. Oblique fibers (theta=30 deg): RSNO-2D (no h_oo, r_y=10) vs (+ h_oo, r_y=10)
  2. Fibrotic scar (theta=20 deg + 20x infarct): RSNO-2D (no h_oo, r_y=10) vs (+ h_oo, r_y=10) vs (+ h_oo, r_y=16)
Measures exact 10-step NRMSE_V, NRMSE_r, T_act MAE (overlap), and true anisotropic normal wall flux_rms.
"""
import json, os, sys
import numpy as np
import torch

GATE2_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GATE2_DIR)
import train_rsno_2d_cardiac_v2 as v2m
from cardiac_2d_solver import AnisotropicCardiacAP2D, compute_activation_time, compute_boundary_audit
from train_cardiac_v3_baselines_and_scar import HeterogeneousCardiacAP2D

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "16")))

def eval_10step(model, solver, test_np, ch_scale, tag):
    model.to_exact_double()
    sc = torch.tensor(ch_scale, dtype=torch.float64).view(1, 2, 1, 1)
    with torch.no_grad():
        x0 = (torch.from_numpy(test_np[:, 0]).double() / sc).transpose(-2, -1).contiguous()
        pred_norm, _ = model.rollout(x0, n_steps=10, sigma_mode=0.0)
        pred_phys = (pred_norm.transpose(-2, -1) * sc.unsqueeze(1)).numpy()
    true_phys = test_np[:, :11].astype(np.float64)
    nv, nr, maes, ovs, fluxes = [], [], [], [], []
    for i in range(len(test_np)):
        nv.append(float(np.linalg.norm(pred_phys[i, :, 0] - true_phys[i, :, 0]) / np.linalg.norm(true_phys[i, :, 0])))
        nr.append(float(np.linalg.norm(pred_phys[i, :, 1] - true_phys[i, :, 1]) / np.linalg.norm(true_phys[i, :, 1])))
        ta_t = compute_activation_time(true_phys[i, :, 0], 1.0, threshold=0.5)
        ta_p = compute_activation_time(pred_phys[i, :, 0], 1.0, threshold=0.5)
        both, either = np.isfinite(ta_t) & np.isfinite(ta_p), np.isfinite(ta_t) | np.isfinite(ta_p)
        ovs.append(float(np.sum(both) / max(np.sum(either), 1)))
        if np.any(both):
            maes.append(float(np.mean(np.abs(ta_p[both] - ta_t[both]))))
        ba = compute_boundary_audit(solver, pred_phys[i, :, 0])
        fluxes.append(float(ba["flux_rms"]))
    n_p = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    res = dict(tag=tag, params=n_p, nrmse_V=float(np.mean(nv)), nrmse_r=float(np.mean(nr)),
               tact_mae=float(np.mean(maes)), tact_ov=float(np.mean(ovs)), flux_rms=float(np.mean(fluxes)))
    print(f"  [{tag}] ({n_p}p): V={res['nrmse_V']:.4f} r={res['nrmse_r']:.4f} T_act={res['tact_mae']:.3f} "
          f"(ov={res['tact_ov']*100:.1f}%) flux_rms={res['flux_rms']:.4f}", flush=True)
    return res

data_dir = os.path.join(GATE2_DIR, "data")
ch_scale = np.array([1.0, 2.5], dtype=np.float32)
sc_t = torch.from_numpy(ch_scale).view(1, 1, 2, 1, 1)

d30 = np.load(os.path.join(data_dir, "cardiac_ap_64x64.npz"))
tr30 = (torch.from_numpy(d30["train30"]).float() / sc_t).transpose(-2, -1).contiguous()
va30 = (torch.from_numpy(d30["val30"]).float() / sc_t).transpose(-2, -1).contiguous()
te30 = d30["test30"]
sol30 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, D_parallel=1.0, D_perp=0.25, theta_deg=30.0, dt=0.02)

ds = np.load(os.path.join(data_dir, "cardiac_scar_64x64.npz"))
trs = (torch.from_numpy(ds["train"]).float() / sc_t).transpose(-2, -1).contiguous()
vas = (torch.from_numpy(ds["val"]).float() / sc_t).transpose(-2, -1).contiguous()
tes = ds["test"]
sols = HeterogeneousCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0,
                                D_xx_map=ds["D_xx_map"], D_yy_map=ds["D_yy_map"], D_xy_map=ds["D_xy_map"], dt=0.02)

out = {}
print("=== 1. theta=30 deg: no h_oo (r_y=10) ===", flush=True)
m30_no = v2m.train_model(tr30, va30, r_y=10, k_x=32, C_spec=4, use_hoo=False, warm_batches=40, epochs=220, batch_size=8, tag="th30_no_hoo")
out["theta30_no_hoo_ry10"] = eval_10step(m30_no, sol30, te30, ch_scale, "theta30_no_hoo_ry10")

print("=== 2. theta=30 deg: + h_oo (r_y=10, matched training) ===", flush=True)
m30_yes = v2m.train_model(tr30, va30, r_y=10, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=220, batch_size=8, tag="th30_hoo")
out["theta30_hoo_ry10"] = eval_10step(m30_yes, sol30, te30, ch_scale, "theta30_hoo_ry10")

print("=== 3. Scar: no h_oo (r_y=10) ===", flush=True)
ms_no = v2m.train_model(trs, vas, r_y=10, k_x=32, C_spec=4, use_hoo=False, warm_batches=40, epochs=220, batch_size=8, tag="scar_no_hoo")
out["scar_no_hoo_ry10"] = eval_10step(ms_no, sols, tes, ch_scale, "scar_no_hoo_ry10")

print("=== 3b. Scar: + h_oo (r_y=10, matched 220 ep) ===", flush=True)
ms_yes = v2m.train_model(trs, vas, r_y=10, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=220, batch_size=8, tag="scar_hoo_ry10")
out["scar_hoo_ry10"] = eval_10step(ms_yes, sols, tes, ch_scale, "scar_hoo_ry10")

print("=== 4. Scar: + h_oo (r_y=16) ===", flush=True)
ms_r16 = v2m.train_model(trs, vas, r_y=16, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=220, batch_size=8, tag="scar_hoo_ry16")
out["scar_hoo_ry16"] = eval_10step(ms_r16, sols, tes, ch_scale, "scar_hoo_ry16")

print("=== 5. Scar: + h_oo (r_y=20) ===", flush=True)
ms_r20 = v2m.train_model(trs, vas, r_y=20, k_x=32, C_spec=4, use_hoo=True, warm_batches=40, epochs=220, batch_size=8, tag="scar_hoo_ry20")
out["scar_hoo_ry20"] = eval_10step(ms_r20, sols, tes, ch_scale, "scar_hoo_ry20")

out_path = os.path.join(GATE2_DIR, "v5", "cardiac_hoo_ry_ablation_v53.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print("Saved ->", out_path, flush=True)
