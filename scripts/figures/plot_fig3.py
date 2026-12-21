#!/usr/bin/env python3
"""Generate Figure 3: Meta-BTS boundary, Proposition 1 crossover, N=2^17 ring scaling, and cache footprint."""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)

PAL = {
    "rsno": "#0072B2",
    "teal": "#009E73",
    "bsgs_p1": "#D55E00",
    "bsgs_p05": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "charcoal": "#222222",
    "muted": "#6E7781",
    "grid": "#E5E8EC",
    "brown": "#8C564B",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def rj(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PAL["grid"], linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.18, y=1.12):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="black")


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf/.png", flush=True)


def main():
    setup_rc()
    v52 = rj("gate1/v5/v52_unified_verification.json")
    lam1 = float(v52["unified_L50_prop1"]["lambda1"])

    fig = plt.figure(figsize=(7.75, 5.50))
    gs_top = GridSpec(1, 2, figure=fig, top=0.93, bottom=0.55, left=0.09, right=0.97, wspace=0.34)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.41, bottom=0.09, left=0.09, right=0.97, wspace=0.66)

    ax_a = fig.add_subplot(gs_top[0, 0])
    m6 = rj("gate1/v3/boot_metabts_rem6.json")
    m11 = rj("gate1/v3/boot_metabts_rem11.json")
    xg = np.array([0, 1])
    w = 0.30
    e1 = [2.01e-2, 4.69]
    e2 = [m6["boot_max_err"], m11["boot_max_err"]]
    ax_a.bar(xg - w / 2, e1, w, label="1-iter bootstrap", color=PAL["sky"])
    ax_a.bar(xg + w / 2, e2, w, label="2-iter Meta-BTS", color=PAL["bsgs_p1"])
    ax_a.axhline(1.0, color=PAL["charcoal"], ls="--", lw=0.9)
    ax_a.text(0.05, 1.32, "Contraction boundary (error = 1.0)", fontsize=5.6, ha="center", color=PAL["charcoal"])
    for xi, v1, v2 in zip(xg, e1, e2):
        ax_a.text(xi - w / 2, v1 * 1.25, f"{v1:.2e}" if v1 < 0.1 else f"{v1:.2f}", ha="center", fontsize=5.8)
        ax_a.text(xi + w / 2, v2 * 1.25, f"{v2:.2e}" if v2 < 0.1 else f"{v2:.2f}", ha="center", fontsize=5.8, fontweight="bold")
    ax_a.set_yscale("log")
    ax_a.set_ylim(5e-4, 42)
    ax_a.set_xticks(xg)
    ax_a.set_xticklabels(["Shallow\n($L_{\\mathrm{rem}}=6, \\Delta=2^{48}$)", "Deep BSGS\n($L_{\\mathrm{rem}}=11, \\Delta=2^{42}$)"])
    ax_a.set_ylabel("Max bootstrap error")
    ax_a.set_title("Meta-BTS Contraction Boundary ($N=2^{16}$)")
    ax_a.legend(loc="upper left", fontsize=5.8)
    clean_ax(ax_a, "y")
    add_panel_label(ax_a, "a", x=-0.18, y=1.12)

    ax_b = fig.add_subplot(gs_top[0, 1])
    ni = rj("gate1/v5/noise_injection_validation_v5.json")
    w_ks = rj("gate1/weights/rsno_ks_s256_all16.json")

    L1, dt, tau = lam1, 0.50, 0.40
    s_grid = int(w_ks["meta"]["s"])
    u_scale = float(w_ks["meta"]["u_scale"])
    dm_rms_norm = np.asarray(w_ks["verification"]["dm_rms_norm"], dtype=np.float64)
    s1_ratio = ni["sweep"][6]["s1_rms"] / ni["sweep"][6]["sigma_mode"]
    alpha_step = s1_ratio * math.sqrt(s_grid) * u_scale * float(np.mean(1.0 / dm_rms_norm))

    T_pt = float(ni["plaintext_cap40_all16_mean"])
    eta_rel = tau * math.exp(-L1 * T_pt)
    ex1 = math.exp(L1 * dt) - 1.0
    ex2 = math.sqrt(math.exp(2.0 * L1 * dt) - 1.0)
    sig_direct = tau / alpha_step

    sigs = np.logspace(-8.3, 0.4, 450)
    t_stoch, t_coh = [], []
    for sg in sigs:
        if alpha_step * sg >= tau:
            t_stoch.append(dt)
            t_coh.append(dt)
        else:
            A2 = alpha_step * sg / ex2
            A1 = alpha_step * sg / ex1
            t_stoch.append(max(dt, min(60.0, (1.0 / (2.0 * L1)) * math.log((tau**2 + A2**2) / (eta_rel**2 + A2**2)))))
            t_coh.append(max(dt, min(60.0, (1.0 / L1) * math.log((tau + A1) / (eta_rel + A1)))))

    ax_b.axvspan(sig_direct, 5.0, color="#FDECEA", alpha=0.62, zorder=0)
    ax_b.axvline(sig_direct, color="#922B21", ls="--", lw=0.85, zorder=1)

    ni_s = [r["sigma_mode"] for r in ni["sweep"]]
    ni_v = [r["vpt_mean"] for r in ni["sweep"]]
    ax_b.scatter(ni_s, ni_v, color="#8AA1B1", s=13, marker="o", alpha=0.82, zorder=2,
                 label="Gaussian noise inj. (16 trajs)")

    rep = v52["ckks_residual_replay"]["replay_sweep"]
    ax_b.scatter([r["eff_sig_mode"] for r in rep], [r["vpt_mean"] for r in rep],
                 color=PAL["bsgs_p05"], s=24, marker="*", zorder=4, label="CKKS residual replay")

    ax_b.plot(sigs, t_stoch, "-", color=PAL["charcoal"], lw=1.6, zorder=3,
              label="Prop. 1 RMS (Step-1 only)")
    ax_b.plot(sigs, t_coh, "--", color=PAL["muted"], lw=1.0, zorder=2,
              label="Linearized coherent env.")

    p2_pred = rj("gate1/v6/p2_prospective_prediction_s46_f50.json")
    p2_obs = float(np.mean([rj(f"gate1/v6/p2_rsno_s46_f50_80st_t{t}.json")["vpt_dm_phys"] for t in range(6)]))
    p2_sig = float(p2_pred["step1_probe_traj0"]["eff_sigma_mode_from_rmse"])
    p2_tpred = float(p2_pred["prospective_prediction_before_rollout"]["from_step1_rmse_paired6"]["T_stoch"])

    pts_b = [
        ("RSNO ($2^{58}$)", 1.668e-8, 37.31, PAL["teal"], (4, 7)),
        ("RSNO ($2^{50}$)", 4.933e-5, 38.30, PAL["rsno"], (-28, 8)),
        ("BSGS ($2^{44}$)", 4.908e-3, 5.78, PAL["amber"], (-58, 12)),
        ("BSGS ($2^{43}$)", 4.456e-2, 0.50, PAL["bsgs_p1"], (-8, 10)),
    ]
    for lbl, sg, obs, col, (ox, oy) in pts_b:
        ax_b.scatter([sg], [obs], color=col, s=36, zorder=5, edgecolors="white", lw=0.65, marker="D")
        ax_b.annotate(lbl, xy=(sg, obs), xytext=(ox, oy), textcoords="offset points",
                      fontsize=5.0, color=col, fontweight="bold")

    ax_b.scatter([p2_sig], [p2_obs], color="#1B7837", s=44, zorder=6, edgecolors="white", lw=0.7,
                 marker="s", label="New PQ setting (cal. on Traj 0)")
    ax_b.annotate(f"RSNO PQ ($2^{{46}}$)\nobs {p2_obs:.2f} (est. {p2_tpred:.2f})",
                  xy=(p2_sig, p2_obs), xytext=(-92, -26), textcoords="offset points",
                  fontsize=5.1, color="#1B7837", fontweight="bold", ha="left",
                  bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#A6DBA0", lw=0.55, alpha=0.94),
                  arrowprops=dict(arrowstyle="->", color="#1B7837", lw=0.8, shrinkA=1, shrinkB=4))

    ax_b.text(sig_direct * 1.40, 32.0, "Direct Step-1\ncrossing\n($\\sigma\\geq 1.8\\times 10^{-2}$)",
              fontsize=5.1, color="#922B21")
    ax_b.set_xscale("log")
    ax_b.set_xlim(5e-9, 2.5)
    ax_b.set_ylim(-2.5, 49)
    ax_b.set_xlabel("Per-step spectral mode noise $\\sigma_{\\mathrm{mode}}$ (log)")
    ax_b.set_ylabel("Valid prediction time $T_{\\mathrm{VPT}}$ (KS units)")
    ax_b.set_title("Forecast Horizon vs. Mode Noise (Prop. 1)")
    ax_b.legend(loc="lower left", fontsize=5.2, handlelength=1.6, labelspacing=0.25)
    clean_ax(ax_b, "both")
    add_panel_label(ax_b, "b", x=-0.18, y=1.12)

    ax_c = fig.add_subplot(gs_bot[0, 0])
    rsno16 = rj("gate1/v4/rsno_epyc_f51_16thr_t0.json")
    bsgs16 = rj("gate1/v4/bsgs_p1_rem11_6traj.json")
    rsno17 = rj("gate1/v6/e4_n17_rsno_s50_f51.json")
    bsgs17 = rj("gate1/v6/e4_n17_bsgs_s50_f51.json")
    cats_c = ["RSNO\n$N=2^{16}$", "BSGS $P=1$\n$N=2^{16}$ (fails)", "RSNO\n$N=2^{17}$", "BSGS $P=1$\n$N=2^{17}$"]
    lat_c = [rsno16["mean_step_ms"] / 1000.0, bsgs16["amortized_step_ms"] / 1000.0,
             rsno17["mean_step_ms"] / 1000.0, bsgs17["streaming_step_ms"] / 1000.0]
    ram_c = [rsno16["vmhwm_mb"] / 1024.0, bsgs16["vmhwm_mb"] / 1024.0,
             rsno17["vmhwm_mb"] / 1024.0, bsgs17["vmhwm_mb"] / 1024.0]
    xc = np.arange(len(cats_c))
    wc = 0.36
    ax_c2 = ax_c.twinx()
    ax_c.bar(xc - wc / 2, lat_c, wc, color=PAL["rsno"], label="Latency (s/step)")
    ax_c2.bar(xc + wc / 2, ram_c, wc, color=PAL["bsgs_p1"], label="Peak RSS (GiB)")
    for xi, lt, rm in zip(xc, lat_c, ram_c):
        ax_c.text(xi - wc / 2 - 0.04, lt + 3.5, f"{lt:.0f}s", ha="center", va="bottom",
                  fontsize=5.7, color=PAL["rsno"], fontweight="bold")
        ax_c2.text(xi + wc / 2 + 0.06, rm + 0.9, f"{rm:.1f}G", ha="center", va="bottom",
                   fontsize=5.7, color=PAL["bsgs_p1"], fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats_c, fontsize=5.8)
    ax_c.set_ylim(0, 155)
    ax_c2.set_ylim(0, 39)
    ax_c.set_ylabel("Step latency (s)", color=PAL["rsno"])
    ax_c2.set_ylabel("Peak resident memory (GiB)", color=PAL["bsgs_p1"])
    ax_c.set_title("$N=2^{16}$ vs. $N=2^{17}$ Ring Scaling")
    ax_c.spines["top"].set_visible(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c.grid(True, axis="y", color=PAL["grid"], lw=0.55)
    ax_c.set_axisbelow(True)
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=5.8)
    add_panel_label(ax_c, "c", x=-0.18, y=1.12)

    ax_d = fig.add_subplot(gs_bot[0, 1])
    mem_items = [
        ("BSGS-1D 3L ($2^{16}$)", 36.0 * 1024, "#8E44AD", "36.0 GiB"),
        ("BSGS-2D Row ($2^{16}$)", 20.0 * 1024, PAL["bsgs_p1"], "20.0 GiB"),
        ("BSGS-1D $P=1$ ($2^{17}$)", 19.0 * 1024, PAL["brown"], "19.0 GiB"),
        ("BSGS-1D $P=1$ ($L_{11}$)", 9.5 * 1024, PAL["amber"], "9.5 GiB"),
        ("BSGS-1D $P=0.5$", 7.0 * 1024, PAL["bsgs_p05"], "7.0 GiB"),
        ("BSGS-2D-4096 (1L)", 5024.0, PAL["sky"], "4.91 GiB"),
        ("RSNO-2D ($2^{16}$)", 443.5, PAL["teal"], "443.5 MiB"),
        ("RSNO-1D 3L ($2^{16}$)", 120.0, "#1B7837", "120.0 MiB"),
        ("RSNO-1D 2L ($2^{16}$)", 40.0, PAL["rsno"], "40.0 MiB"),
    ]
    yd = np.arange(len(mem_items))[::-1]
    ax_d.barh(yd, [m[1] for m in mem_items], height=0.64, color=[m[2] for m in mem_items])
    for yi, (_, val, col, txt) in zip(yd, mem_items):
        ax_d.text(val * 1.25, yi, txt, va="center", ha="left", fontsize=5.5, fontweight="bold", color=col)
    ax_d.set_xscale("log")
    ax_d.set_xlim(15.0, 2.8e5)
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([m[0] for m in mem_items], fontsize=5.6)
    ax_d.set_xlabel("Pre-cached NTT plaintexts (MiB, log)")
    ax_d.set_title("Pre-Cached Operator Plaintext Footprint")
    clean_ax(ax_d, "x")
    add_panel_label(ax_d, "d", x=-0.42, y=1.12)

    save_fig(fig, "fig3_ablations_metabts_n17")


if __name__ == "__main__":
    main()
