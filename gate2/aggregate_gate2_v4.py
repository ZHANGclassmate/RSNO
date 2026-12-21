#!/usr/bin/env python3
"""
Aggregate 2D cardiac 10-step OpenFHE encrypted rollouts (26 trajectories = 260 steps)
with fully matched N=6 cohorts (IC 0..5) across RSNO-2D, BSGS-2D Row, and BSGS-2D-4096,
plus N=4 oblique-fiber (theta=30) and N=4 fibrotic-scar regimes.
"""

import json
import os
import sys
import numpy as np

GATE2_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GATE2_DIR)

from cardiac_2d_solver import AnisotropicCardiacAP2D, compute_activation_time, compute_boundary_audit


def summary_stats(vals):
    a = np.asarray(vals, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "q25": float("nan"), "q75": float("nan")}
    rng = np.random.default_rng(42)
    boots = [float(np.mean(rng.choice(a, size=len(a), replace=True))) for _ in range(2000)]
    return {
        "n": int(len(a)),
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "q25": float(np.percentile(a, 25)),
        "q75": float(np.percentile(a, 75)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
    }


def eval_cohort(cohort_name, file_paths, weights_path, solver):
    wt = json.load(open(weights_path))
    ch_scale = np.asarray(wt["meta"]["ch_scale"], dtype=np.float64)
    ver = wt["verification"]
    per_traj = []

    for p in file_paths:
        d = json.load(open(p))
        t_idx = int(d["traj_idx"])
        n_steps = int(d["completed_steps"])
        assert n_steps == 10, f"{p} completed_steps={n_steps}"

        pred_norm = np.asarray(d["pred_norm"], dtype=np.float64)
        pt_norm = np.asarray(ver["rollout_norm"][t_idx][: n_steps + 1], dtype=np.float64)
        true_phys = np.asarray(ver["true_phys"][t_idx][: n_steps + 1], dtype=np.float64)

        if wt["meta"].get("transposed_fiber_packed", True):
            pred_phys = np.swapaxes(pred_norm, -2, -1) * ch_scale[None, :, None, None]
            pt_phys = np.swapaxes(pt_norm, -2, -1) * ch_scale[None, :, None, None]
        else:
            pred_phys = pred_norm * ch_scale[None, :, None, None]
            pt_phys = pt_norm * ch_scale[None, :, None, None]

        nrmse_V_ct = float(np.linalg.norm(pred_phys[:, 0] - true_phys[:, 0]) / np.linalg.norm(true_phys[:, 0]))
        nrmse_r_ct = float(np.linalg.norm(pred_phys[:, 1] - true_phys[:, 1]) / np.linalg.norm(true_phys[:, 1]))
        nrmse_V_pt = float(np.linalg.norm(pt_phys[:, 0] - true_phys[:, 0]) / np.linalg.norm(true_phys[:, 0]))
        nrmse_r_pt = float(np.linalg.norm(pt_phys[:, 1] - true_phys[:, 1]) / np.linalg.norm(true_phys[:, 1]))

        ta_true = compute_activation_time(true_phys[:, 0], 1.0, threshold=0.5)
        ta_ct = compute_activation_time(pred_phys[:, 0], 1.0, threshold=0.5)
        ta_pt = compute_activation_time(pt_phys[:, 0], 1.0, threshold=0.5)
        both_ct = np.isfinite(ta_true) & np.isfinite(ta_ct)
        either_ct = np.isfinite(ta_true) | np.isfinite(ta_ct)
        both_pt = np.isfinite(ta_true) & np.isfinite(ta_pt)
        either_pt = np.isfinite(ta_true) | np.isfinite(ta_pt)

        act_mae_ct = float(np.mean(np.abs(ta_ct[both_ct] - ta_true[both_ct]))) if np.any(both_ct) else float("nan")
        act_ov_ct = float(np.sum(both_ct) / max(np.sum(either_ct), 1))
        act_mae_pt = float(np.mean(np.abs(ta_pt[both_pt] - ta_true[both_pt]))) if np.any(both_pt) else float("nan")
        act_ov_pt = float(np.sum(both_pt) / max(np.sum(either_pt), 1))

        au_t = compute_boundary_audit(solver, true_phys[1:, 0])
        au_ct = compute_boundary_audit(solver, pred_phys[1:, 0])

        # Per-step normalized max error (consistent with Gate 2 C++ evaluator v_max_err/r_max_err)
        step_V_max = [float(np.max(np.abs(pred_norm[s, 0] - pt_norm[s, 0]))) for s in range(1, n_steps + 1)]
        step_r_max = [float(np.max(np.abs(pred_norm[s, 1] - pt_norm[s, 1]))) for s in range(1, n_steps + 1)]
        step_V_rmse = [float(np.sqrt(np.mean((pred_norm[s, 0] - pt_norm[s, 0]) ** 2))) for s in range(1, n_steps + 1)]
        step_r_rmse = [float(np.sqrt(np.mean((pred_norm[s, 1] - pt_norm[s, 1]) ** 2))) for s in range(1, n_steps + 1)]

        per_traj.append({
            "file": os.path.basename(p),
            "traj_idx": t_idx,
            "mode": d["mode"],
            "mean_step_s": float(d["mean_step_ms"]) / 1000.0,
            "vmhwm_mb": float(d["vmhwm_mb"]),
            "log2_QP": float(d["log2_QP"]),
            "nrmse_V_ct": nrmse_V_ct,
            "nrmse_r_ct": nrmse_r_ct,
            "nrmse_V_pt": nrmse_V_pt,
            "nrmse_r_pt": nrmse_r_pt,
            "act_mae_ct": act_mae_ct,
            "act_ov_ct": act_ov_ct,
            "act_mae_pt": act_mae_pt,
            "act_ov_pt": act_ov_pt,
            "flux_rms_true": float(au_t["flux_rms"]),
            "flux_rms_ct": float(au_ct["flux_rms"]),
            "step10_V_max_err_norm": step_V_max[-1],
            "step10_r_max_err_norm": step_r_max[-1],
            "step10_V_rmse_norm": step_V_rmse[-1],
            "step10_r_rmse_norm": step_r_rmse[-1],
            "step_V_max_err": step_V_max,
            "step_r_max_err": step_r_max,
        })

    agg = {
        "cohort": cohort_name,
        "n_trajs": len(per_traj),
        "nrmse_V_ct": summary_stats([x["nrmse_V_ct"] for x in per_traj]),
        "nrmse_r_ct": summary_stats([x["nrmse_r_ct"] for x in per_traj]),
        "nrmse_V_pt": summary_stats([x["nrmse_V_pt"] for x in per_traj]),
        "nrmse_r_pt": summary_stats([x["nrmse_r_pt"] for x in per_traj]),
        "act_mae_ct": summary_stats([x["act_mae_ct"] for x in per_traj]),
        "act_ov_ct": summary_stats([x["act_ov_ct"] for x in per_traj]),
        "act_mae_pt": summary_stats([x["act_mae_pt"] for x in per_traj]),
        "flux_rms_ct": summary_stats([x["flux_rms_ct"] for x in per_traj]),
        "step10_V_max_err_norm": summary_stats([x["step10_V_max_err_norm"] for x in per_traj]),
        "step10_r_max_err_norm": summary_stats([x["step10_r_max_err_norm"] for x in per_traj]),
        "step10_V_rmse_norm": summary_stats([x["step10_V_rmse_norm"] for x in per_traj]),
        "step10_r_rmse_norm": summary_stats([x["step10_r_rmse_norm"] for x in per_traj]),
        "mean_step_s": summary_stats([x["mean_step_s"] for x in per_traj]),
        "vmhwm_mb": summary_stats([x["vmhwm_mb"] for x in per_traj]),
        "mean_curve_V_max": np.mean([x["step_V_max_err"] for x in per_traj], axis=0).tolist(),
        "mean_curve_r_max": np.mean([x["step_r_max_err"] for x in per_traj], axis=0).tolist(),
        "per_traj": per_traj,
    }
    print(f"[{cohort_name} N={len(per_traj)}] V={agg['nrmse_V_ct']['mean']:.4f} (pt={agg['nrmse_V_pt']['mean']:.4f}) | "
          f"r={agg['nrmse_r_ct']['mean']:.4f} (pt={agg['nrmse_r_pt']['mean']:.4f}) | "
          f"Tact={agg['act_mae_ct']['mean']:.3f} (ov={agg['act_ov_ct']['mean']:.3f}) | "
          f"Linf10 V={agg['step10_V_max_err_norm']['mean']:.4f} r={agg['step10_r_max_err_norm']['mean']:.4f} | "
          f"flux={agg['flux_rms_ct']['mean']:.4f}", flush=True)
    return agg


def main():
    v3 = os.path.join(GATE2_DIR, "v3")
    v4 = os.path.join(GATE2_DIR, "v4")
    w_dir = os.path.join(GATE2_DIR, "weights")

    s_th0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, theta_deg=0.0, dt=0.02)
    s_th30 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, theta_deg=30.0, dt=0.02)
    s_scar = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, theta_deg=20.0, dt=0.02)

    out = {"cohorts": {}, "isolated_1step_epyc": {}}
    out["cohorts"]["rsno2d_theta0_N6"] = eval_cohort(
        "rsno2d_theta0_N6",
        [os.path.join(v3, f"rsno2d_th0_10step_t{i}.json") for i in range(6)],
        os.path.join(w_dir, "rsno_2d_cardiac_v2_64x64.json"),
        s_th0,
    )
    out["cohorts"]["rsno2d_theta30_N4"] = eval_cohort(
        "rsno2d_theta30_N4",
        [os.path.join(v3, f"rsno2d_th30_10step_t{i}.json") for i in range(4)],
        os.path.join(w_dir, "rsno_2d_cardiac_theta30_hoo.json"),
        s_th30,
    )
    out["cohorts"]["rsno2d_scar_N4"] = eval_cohort(
        "rsno2d_scar_N4",
        [os.path.join(v3, f"rsno2d_scar_10step_t{i}.json") for i in range(4)],
        os.path.join(w_dir, "rsno_2d_cardiac_scar_hoo.json"),
        s_scar,
    )
    out["cohorts"]["bsgs2d_row_N6"] = eval_cohort(
        "bsgs2d_row_N6",
        [os.path.join(v3, f"bsgs2d_closed_10step_t{i}.json") for i in range(2)]
        + [os.path.join(v4, f"bsgs2d_closed_10step_t{i}.json") for i in range(2, 6)],
        os.path.join(w_dir, "rsno_2d_cardiac_v2_64x64.json"),
        s_th0,
    )
    out["cohorts"]["bsgs2d_4096_N6"] = eval_cohort(
        "bsgs2d_4096_N6",
        [os.path.join(v3, f"bsgs2d_4096_10step_t{i}.json") for i in range(2)]
        + [os.path.join(v4, f"bsgs2d_4096_10step_t{i}.json") for i in range(2, 6)],
        os.path.join(w_dir, "rsno_2d_cardiac_v2_64x64.json"),
        s_th0,
    )

    iso_files = {
        "rsno2d_th0": os.path.join(v3, "rsno2d_epyc_1step_t0.json"),
        "rsno2d_th30": os.path.join(v4, "rsno2d_th30_epyc_1step_t0.json"),
        "rsno2d_scar": os.path.join(v3, "rsno2d_scar_1step_t0.json"),
        "bsgs2d_row": os.path.join(v3, "bsgs2d_closed_1step_t0.json"),
        "bsgs2d_4096": os.path.join(v3, "bsgs2d_4096_1step_t0.json"),
    }
    for k, fp in iso_files.items():
        if os.path.exists(fp):
            d = json.load(open(fp))
            out["isolated_1step_epyc"][k] = {
                "mean_step_s": float(d["mean_step_ms"]) / 1000.0,
                "vmhwm_mb": float(d["vmhwm_mb"]),
                "vmhwm_gib": float(d["vmhwm_mb"]) / 1024.0,
                "log2_QP": float(d["log2_QP"]),
            }

    out_path = os.path.join(v4, "gate2_v4_summary.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
