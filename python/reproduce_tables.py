#!/usr/bin/env python3
"""Reproduce Table 1 and Extended Data Tables 3 and 6 from archived OpenFHE logs."""

import json
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "gate2"))


def rj(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    print("=" * 82)
    print("TABLE 1 & EXTENDED DATA TABLES 3 / 6 SUMMARY FROM ARCHIVED OPENFHE LOGS")
    print("=" * 82)

    # 1. Strict 128-bit UNIFORM_TERNARY (h ~ 2N/3, log2(QP) <= 1747 / 1663)
    print("\n--- 1D KS: Strict 128-bit UNIFORM_TERNARY (h ~ 2N/3) ---")
    r_un_t = rj("gate1/v4/rsno_epyc_f51_16thr_t0.json")
    r_un_dm = [rj(f"gate1/v4/rsno_epyc_f51_80st_t{i}.json")["vpt_dm_phys"] for i in range(6)]
    p05_t = rj("gate1/v5/probe_bsgs_p05_s50_f51.json")
    p05_dm = [rj(f"gate1/v5/bsgs_p05_s50_f51_80st_t{i}.json")["per_traj"][0]["vpt_dm_phys"] for i in range(6)]
    p1_u = rj("gate1/v4/bsgs_p1_rem11_6traj.json")
    p2_pred = rj("gate1/v6/p2_prospective_prediction_s46_f50.json")
    p2_runs = [rj(f"gate1/v6/p2_rsno_s46_f50_80st_t{i}.json") for i in range(6)]
    p2_dm = [r["vpt_dm_phys"] for r in p2_runs]
    p2_step = float(np.mean([r["mean_step_ms"] for r in p2_runs])) / 1000.0
    p2_rss = float(np.mean([r["vmhwm_mb"] for r in p2_runs])) / 1024.0
    print(f"1D RSNO 2L (Uniform 50/51)  : RMST={np.mean(r_un_dm):.2f} | step={r_un_t['mean_step_ms']/1000:.2f}s | RSS={r_un_t['vmhwm_mb']/1024:.2f} GiB | cache=40.0 MiB")
    print(f"1D BSGS P=0.5 (Uniform)     : RMST={np.mean(p05_dm):.2f} | step={p05_t['mean_step_ms']/1000:.2f}s | RSS={p05_t['vmhwm_mb']/1024:.2f} GiB | cache=7.00 GiB")
    print(f"1D BSGS P=1 (Uniform)       : RMST={p1_u['mean_vpt_dm_phys']:.2f} | step={p1_u['amortized_step_ms']/1000:.2f}s | RSS={p1_u['vmhwm_mb']/1024:.2f} GiB | cache=9.50 GiB")
    print(f"1D RSNO 2L (PQ 46/50 <=1663): RMST={np.mean(p2_dm):.2f} (pre-rollout est {p2_pred['prospective_prediction_before_rollout']['from_step1_rmse_paired6']['T_stoch']:.2f}) | step={p2_step:.1f}s | RSS={p2_rss:.2f} GiB")

    # 2. OpenFHE v1.4.2 library-default SPARSE_ENCAPSULATED (h=192/32)
    print("\n--- 1D KS: OpenFHE default SPARSE_ENCAPSULATED (h=192/32) ---")
    r_sp_s = rj("gate1/v5/rsno_spenc_80st_summary.json")
    r_sp_t = rj("gate1/v5/probe_rsno_spenc_16thr.json")
    b_sp_s = rj("gate1/v6/e4_bsgs2l_spenc_stream_16thr.json")
    b_sp_dm = [rj(f"gate1/v5/bsgs_p1_spenc_80st_t{i}.json")["per_traj"][0]["vpt_dm_phys"] for i in range(6)]
    r_sp_dm = [r_sp_s[str(i)]["vpt_dm_phys"] for i in range(6)]
    print(f"1D RSNO 2L (SpEnc, N=6)     : RMST={np.mean(r_sp_dm):.2f} | step={r_sp_t['mean_step_ms']/1000:.2f}s | RSS={r_sp_t['vmhwm_mb']/1024:.2f} GiB | cache=40.0 MiB")
    print(f"1D BSGS P=1 2L (SpEnc, N=6) : RMST={np.mean(b_sp_dm):.2f} | stream={b_sp_s['streaming_step_ms']/1000:.2f}s ({b_sp_s['amortized_step_ms']/1000:.2f}s pure) | RSS={b_sp_s['vmhwm_mb']/1024:.2f} GiB | cache=9.50 GiB")

    r3 = rj("gate1/v6/p3a_rsno_3l_spenc_3st.json")
    r3_t0 = rj("gate1/v6/e1_rsno_3l_spenc_80st_t0.json")
    r3_t1 = rj("gate1/v6/e1_rsno_3l_spenc_80st_t1.json")
    b3 = rj("gate1/v6/p3a_bsgs_3l_spenc_d6_s43_f45_3st.json")
    b3_t0 = rj("gate1/v6/e1_bsgs_3l_spenc_full_t0.json")
    b3_t1 = rj("gate1/v6/e1_bsgs_3l_spenc_full_t1.json")
    b3_pl = rj("gate1/v6/e1_bsgs_3l_perlayer_spenc_3st.json")
    b3_enc = float(np.mean(b3["enc_times_ms"])) / 1000.0
    r3_rmst = 0.5 * (r3_t0["vpt_dm_phys"] + r3_t1["vpt_dm_phys"])
    b3_rmst = 0.5 * (b3_t0["vpt_dm_phys"] + b3_t1["vpt_dm_phys"])
    print(f"1D RSNO 3L (SpEnc, N=2)     : RMST={r3_rmst:.2f} ({r3_t0['vpt_dm_phys']:.1f}/{r3_t1['vpt_dm_phys']:.1f}+) | step={r3['mean_step_ms']/1000:.1f}s | RSS={r3['vmhwm_mb']/1024:.2f} GiB | cache=120.0 MiB")
    print(f"1D BSGS 3L 1-boot (SpEnc)   : RMST={b3_rmst:.2f} ({b3_t0['vpt_dm_phys']:.1f}/{b3_t1['vpt_dm_phys']:.1f}) | stream={b3['mean_step_ms']/1000+b3_enc:.1f}s ({b3['mean_step_ms']/1000:.1f}s pure) | RSS={b3['vmhwm_mb']/1024:.2f} GiB | cache=36.0 GiB")
    print(f"1D BSGS 3L 9-boot (per-lyr) : Step-3 err={b3_pl['step_max_err'][-1]:.2e} | stream={b3_pl['streaming_step_ms']/1000:.1f}s ({b3_pl['mean_step_ms']/1000:.1f}s pure) | RSS={b3_pl['vmhwm_mb']/1024:.2f} GiB | cache=21.0 GiB")

    # 3. Conventional LWE 128-bit h=192 checks (log2(QP) <= 1553; ring-aware hybrid attacks lower margins further)
    print("\n--- 1D KS: Conventional LWE 128-bit h=192 checks (log2(QP) <= 1553, 3-step traj 0) ---")
    h_r2 = rj("gate1/v6/h192_rsno_2l_d5_s54_f55_3st.json")
    h_b2 = rj("gate1/v6/h192_bsgs_2l_d6_s46_f49_3st.json")
    h_r3 = rj("gate1/v6/h192_rsno_3l_d5_s54_f55_3st.json")
    h_b3_7 = rj("gate1/v6/h192_bsgs_3l_d7_s39_f44_3st.json")
    h_b3_9 = rj("gate1/v6/h192_bsgs_3l_d9_s41_f45_3st.json")
    print(f"1D RSNO 2L (h=192, d=5)     : QP={h_r2['log2_QP']:.0f} | Step-3 err={h_r2['step_max_err'][-1]:.2e} | step={h_r2['mean_step_ms']/1000:.2f}s | RSS={h_r2['vmhwm_mb']/1024:.2f} GiB")
    print(f"1D BSGS 2L (h=192, d=6)     : QP={h_b2['log2_QP']:.0f} | Step-3 err={h_b2['per_traj'][0]['err_vs_pt'][-1]:.2e} | stream={h_b2['streaming_step_ms']/1000:.2f}s ({h_b2['amortized_step_ms']/1000:.2f}s pure) | RSS={h_b2['vmhwm_mb']/1024:.2f} GiB")
    print(f"1D RSNO 3L (h=192, d=5)     : QP={h_r3['log2_QP']:.0f} | Step-3 err={h_r3['step_max_err'][-1]:.2e} | step={h_r3['mean_step_ms']/1000:.1f}s | RSS={h_r3['vmhwm_mb']/1024:.2f} GiB")
    print(f"1D BSGS 3L (h=192, d=7)     : QP={h_b3_7['log2_QP']:.0f} | Step-3 err={h_b3_7['step_max_err'][-1]:.2e} | stream={h_b3_7['streaming_step_ms']/1000:.1f}s ({h_b3_7['mean_step_ms']/1000:.1f}s pure) | RSS={h_b3_7['vmhwm_mb']/1024:.2f} GiB")
    print(f"1D BSGS 3L (h=192, d=9)     : QP={h_b3_9['log2_QP']:.0f} | Step-3 err={h_b3_9['step_max_err'][-1]:.2e} | stream={h_b3_9['streaming_step_ms']/1000:.1f}s ({h_b3_9['mean_step_ms']/1000:.1f}s pure) | RSS={h_b3_9['vmhwm_mb']/1024:.2f} GiB")

    # 4. 2D Cardiac (orthotropic theta=0 deg): uniform, sparse-encapsulated, and two-layer checks
    print("\n--- 2D Cardiac (64x64, orthotropic theta=0 deg, N=6) ---")
    g2_all = rj("gate2/v4/gate2_v4_summary.json")
    g2 = g2_all["cohorts"]
    g2_r0 = rj("gate2/v3/rsno2d_epyc_1step_t0.json")
    g2_b0 = rj("gate2/v3/bsgs2d_closed_1step_t0.json")
    g2_b0_pure = g2_b0["mean_step_ms"] / 1000.0
    g2_b0_enc = g2_b0["phase_times_ms"]["encode_ms"] / 1000.0
    print(f"2D RSNO-2D (Uniform, N=6)   : V={g2['rsno2d_theta0_N6']['nrmse_V_ct']['mean']:.4f}, r={g2['rsno2d_theta0_N6']['nrmse_r_ct']['mean']:.4f} | step={g2_r0['mean_step_ms']/1000:.1f}s | RSS={g2_r0['vmhwm_mb']/1024:.2f} GiB | cache=443.5 MiB")
    print(f"2D BSGS Row (Uniform, N=6)  : V={g2['bsgs2d_row_N6']['nrmse_V_ct']['mean']:.4f}, r={g2['bsgs2d_row_N6']['nrmse_r_ct']['mean']:.4f} | stream={g2_b0_pure+g2_b0_enc:.1f}s ({g2_b0_pure:.1f}s pure) | RSS={g2_b0['vmhwm_mb']/1024:.2f} GiB | cache=20.0 GiB")

    from aggregate_gate2_v4 import eval_cohort
    from cardiac_2d_solver import AnisotropicCardiacAP2D
    s0 = AnisotropicCardiacAP2D(H=64, W=64, Lx=40.0, Ly=40.0, theta_deg=0.0, dt=0.02)
    wt = os.path.join(ROOT, "gate2/weights/rsno_2d_cardiac_v2_64x64.json")
    p0_files = [os.path.join(ROOT, f"gate2/v6/bsgs2d_4096_s48_f51_10st_t{i}.json") for i in range(6)]
    p0 = eval_cohort("bsgs2d_4096_s48_f51", p0_files, wt, s0)
    p0_runs = [rj(f"gate2/v6/bsgs2d_4096_s48_f51_10st_t{i}.json") for i in range(6)]
    p0_pure = float(np.mean([r["mean_step_ms"] for r in p0_runs])) / 1000.0
    p0_enc = float(np.mean([r["phase_times_ms"]["encode_ms"] for r in p0_runs])) / 1000.0
    p0_rss = float(np.mean([r["vmhwm_mb"] for r in p0_runs])) / 1024.0
    print(f"2D BSGS-4096 (Unif. 48/51)  : V={p0['nrmse_V_ct']['mean']:.4f}, r={p0['nrmse_r_ct']['mean']:.4f} | stream={p0_pure+p0_enc:.2f}s ({p0_pure:.2f}s pure) | RSS={p0_rss:.2f} GiB | cache=4.91 GiB")

    p1_r_files = [os.path.join(ROOT, "gate2/v5/rsno2d_spenc_10st_t0.json")] + [os.path.join(ROOT, f"gate2/v6/p1_rsno2d_spenc_10st_t{i}.json") for i in range(1, 6)]
    p1_b_files = [os.path.join(ROOT, "gate2/v5/bsgs2d_4096_spenc_10st_t0.json")] + [os.path.join(ROOT, f"gate2/v6/p1_bsgs2d_4096_spenc_10st_t{i}.json") for i in range(1, 6)]
    if all(os.path.exists(p) for p in p1_r_files):
        p1r = eval_cohort("rsno2d_spenc_N6", p1_r_files, wt, s0)
        print(f"2D RSNO-2D (SpEnc, N=6)     : V={p1r['nrmse_V_ct']['mean']:.4f}, r={p1r['nrmse_r_ct']['mean']:.4f}, Linf10={p1r['step10_V_max_err_norm']['mean']:.2e}/{p1r['step10_r_max_err_norm']['mean']:.2e} | step={p1r['mean_step_s']['mean']:.1f}s | RSS={p1r['vmhwm_mb']['mean']/1024:.2f} GiB")
    if all(os.path.exists(p) for p in p1_b_files):
        p1b = eval_cohort("bsgs2d_4096_spenc_N6", p1_b_files, wt, s0)
        p1b_enc = float(np.mean([json.load(open(p))["phase_times_ms"]["encode_ms"] for p in p1_b_files])) / 1000.0
        print(f"2D BSGS-4096 (SpEnc, N=6)   : V={p1b['nrmse_V_ct']['mean']:.4f}, r={p1b['nrmse_r_ct']['mean']:.4f}, Linf10={p1b['step10_V_max_err_norm']['mean']:.2e}/{p1b['step10_r_max_err_norm']['mean']:.2e} | stream={p1b['mean_step_s']['mean']+p1b_enc:.2f}s ({p1b['mean_step_s']['mean']:.2f}s pure) | RSS={p1b['vmhwm_mb']['mean']/1024:.2f} GiB")

    r2l = rj("gate2/v6/p3b_rsno2d_2l_spenc_3st.json")
    b2l = rj("gate2/v6/p3b_bsgs2d_4096_2l_spenc_d6_s44_f48_3st.json")
    b2l_enc = float(np.mean(b2l["enc_times_ms"])) / 1000.0
    print(f"2D RSNO-2D 2L (SpEnc)       : Step-3 err={r2l['step_max_err_V'][-1]:.2e}/{r2l['step_max_err_r'][-1]:.2e} | step={r2l['mean_step_ms']/1000:.1f}s | RSS={r2l['vmhwm_mb']/1024:.2f} GiB | cache=883.5 MiB")
    print(f"2D BSGS-4096 2L (SpEnc d=6) : Step-3 err={b2l['step_max_err_V'][-1]:.2e}/{b2l['step_max_err_r'][-1]:.2e} | stream={b2l['mean_step_ms']/1000+b2l_enc:.1f}s ({b2l['mean_step_ms']/1000:.1f}s pure) | RSS={b2l['vmhwm_mb']/1024:.2f} GiB | cache=14.16 GiB")


if __name__ == "__main__":
    main()
