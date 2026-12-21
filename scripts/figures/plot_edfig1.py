#!/usr/bin/env python3
"""Generate Extended Data Figure 1: Cross-PDE Lyapunov scaling, CKKS residual replay, and depth budgets."""

import json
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
    "grid": "#E5E8EC",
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


def exists_rel(rel):
    return os.path.exists(os.path.join(ROOT, rel))


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PAL["grid"], linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.22, y=1.13):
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
    fig = plt.figure(figsize=(7.85, 2.90))
    gs = GridSpec(1, 3, figure=fig, left=0.07, right=0.98, wspace=0.36)

    ax_a = fig.add_subplot(gs[0, 0])
    ml = v52["multi_L_universality"]
    specs = [
        ("L=22", "KS $L=22$", PAL["sky"], "o"),
        ("L=36", "KS $L=36$", PAL["teal"], "s"),
        ("L=50", "KS $L=50$", PAL["rsno"], "^"),
        ("L=75", "KS $L=75$", PAL["amber"], "D"),
    ]
    for key, tag, col, mk in specs:
        row = ml[key]
        lam = row["lambda1"]
        T_l = row["T_lambda"]
        srs = [r["sigma_rel"] for r in row["sweep"]]
        obs = [r["obs_vpt"] / T_l for r in row["sweep"]]
        pred = [r["pred_vpt"] / T_l for r in row["sweep"]]
        ax_a.scatter(srs, obs, color=col, marker=mk, s=14, alpha=0.88, zorder=3,
                     label=f"{tag} ($\\Lambda_1={lam:.3f}$, MAE {row['mae_in_T_lambda']:.2f}$T_\\Lambda$)")
        ax_a.plot(srs, pred, color=col, lw=1.1, alpha=0.85, zorder=2)

    if exists_rel("gate1/v5/v53_kolmogorov_ns2d.json"):
        ns = rj("gate1/v5/v53_kolmogorov_ns2d.json")
        srs_ns = [r["sigma_rel"] for r in ns["sweep"]]
        obs_ns = [r["obs_in_TL"] for r in ns["sweep"]]
        pred_ns = [r["pred_in_TL"] for r in ns["sweep"]]
        ax_a.scatter(srs_ns, obs_ns, color=PAL["bsgs_p1"], marker="*", s=34, alpha=0.95, zorder=5,
                     label=f"NS-2D ($\\Lambda_1={ns['lambda1']:.3f}$, MAE {ns['mae_in_T_lambda']:.2f}$T_\\Lambda$)")
        ax_a.plot(srs_ns, pred_ns, color=PAL["bsgs_p1"], lw=1.35, ls="--", alpha=0.95, zorder=4)

    ax_a.set_xscale("log")
    ax_a.set_ylim(-0.2, 6.8)
    ax_a.set_xlabel("Relative per-step spectral noise $\\sigma_{\\mathrm{rel}}$")
    ax_a.set_ylabel("Valid prediction horizon $T_{\\mathrm{VPT}} / T_\\Lambda$")
    ax_a.set_title("KS Domains & 2D Navier-Stokes")
    ax_a.legend(loc="lower left", fontsize=4.55, handletextpad=0.22, labelspacing=0.22,
                frameon=True, facecolor="white", framealpha=0.84, edgecolor="none", borderpad=0.18)
    clean_ax(ax_a, "both")
    add_panel_label(ax_a, "a")

    ax_b = fig.add_subplot(gs[0, 1])
    ni = rj("gate1/v5/noise_injection_validation_v5.json")
    rep = v52["ckks_residual_replay"]
    ax_b.scatter([r["sigma_mode"] for r in ni["sweep"]], [r["vpt_mean"] for r in ni["sweep"]],
                 color="#8AA1B1", s=16, alpha=0.85, label="Gaussian noise (16 trajs)")
    ax_b.scatter([r["eff_sig_mode"] for r in rep["replay_sweep"]], [r["vpt_mean"] for r in rep["replay_sweep"]],
                 color=PAL["bsgs_p05"], marker="*", s=38, zorder=4, label="CKKS residual replay")
    ax_b.text(0.04, 0.14,
              f"440 OpenFHE steps\nLag-1 autocorr: {rep['lag1_autocorr_mean']:.4f}\nStep RMS: {rep['rms']:.2e}",
              transform=ax_b.transAxes, fontsize=5.0, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.22", fc="#F7F9FB", ec="#D0D7DE", lw=0.6))
    ax_b.set_xscale("log")
    ax_b.set_xlim(8e-6, 1.5)
    ax_b.set_ylim(-2, 44)
    ax_b.set_xlabel("Effective mode noise $\\sigma_{\\mathrm{mode}}$ (log)")
    ax_b.set_ylabel("16-trajectory mean VPT (KS units)")
    ax_b.set_title("CKKS Residual Replay Validation")
    ax_b.legend(loc="upper right", fontsize=5.0)
    clean_ax(ax_b, "both")
    add_panel_label(ax_b, "b")

    ax_c = fig.add_subplot(gs[0, 2])
    r3l_t0 = rj("gate1/v6/e1_rsno_3l_spenc_80st_t0.json")
    r3l_t1 = rj("gate1/v6/e1_rsno_3l_spenc_80st_t1.json")
    b3l_t0 = rj("gate1/v6/e1_bsgs_3l_spenc_full_t0.json")
    b3l_t1 = rj("gate1/v6/e1_bsgs_3l_spenc_full_t1.json")
    b3l_pl = rj("gate1/v6/e1_bsgs_3l_perlayer_spenc_3st.json")
    cats = ["2-layer\nClass.\n(Unif.)", "2-layer\nPQ\n(Unif.)", "2-layer\nLib.Def\n(SpEnc)",
            "2-layer\nLWE-est\n(h=192)", "3-layer\nLib.Def\n(SpEnc)", "3-layer\nLWE-est\n(h=192)"]
    d_rsno = [50, 48, 58, 54, 58, 54]
    d_bsgs = [43, 41, 49, 46, 43, 41]
    xc = np.arange(len(cats))
    w = 0.36
    ax_c.axhspan(34, 43.5, color="#FDECEA", alpha=0.65, zorder=0)
    ax_c.axhline(43.5, color="#922B21", ls="--", lw=0.8, zorder=1)
    ax_c.bar(xc - w / 2, d_rsno, w, color=PAL["rsno"], label="RSNO ($L_{\\mathrm{rem}}=6$)")
    ax_c.bar(xc + w / 2, d_bsgs, w, color=PAL["bsgs_p1"], label="BSGS $P=1$ ($5D+1$)")
    for xi, dr, db in zip(xc, d_rsno, d_bsgs):
        ax_c.text(xi - w / 2, dr + 0.65, str(dr), ha="center", va="bottom", fontsize=5.1, color=PAL["rsno"], fontweight="bold")
        dy_b = 0.65 if db != 43 else 0.75
        ax_c.text(xi + w / 2, db + dy_b, str(db), ha="center", va="bottom", fontsize=5.1, color=PAL["bsgs_p1"], fontweight="bold",
                  zorder=5, bbox=dict(fc="#FDECEA" if db <= 42 else "white", ec="none", pad=0.25, alpha=0.85))
    ax_c.text(-0.46, 71.0,
              f"3L Closed Loop (Traj 0/1):\n"
              f"RSNO: {r3l_t0['vpt_dm_phys']:.0f}/{r3l_t1['vpt_dm_phys']:.0f}$^+$ (62 s)\n"
              f"BSGS 1b: {b3l_t0['vpt_dm_phys']:.0f}/{b3l_t1['vpt_dm_phys']:.0f} (123 s)\n"
              f"BSGS 9b: {b3l_pl['streaming_step_ms']/1000.0:.0f} s, 21 GiB",
              fontsize=4.15, color="#922B21", ha="left", va="top", fontweight="bold",
              zorder=6, bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec="#E6B0AA", lw=0.55, alpha=0.96))
    ax_c.text(2.50, 34.7, "Degradation zone ($\\Delta\\leq 2^{43}$)", fontsize=4.65, color="#922B21",
              ha="center", va="bottom", zorder=6,
              bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5F5", ec="#E6B0AA", lw=0.45, alpha=0.92))
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(cats, fontsize=5.3)
    ax_c.set_ylim(34, 72.5)
    ax_c.set_ylabel("Max admissible $\\log_2\\Delta$ (bits)")
    ax_c.set_title("Depth Budget & 3-Layer OpenFHE")
    ax_c.legend(loc="upper right", bbox_to_anchor=(1.03, 1.01), fontsize=4.9, handlelength=1.25, handletextpad=0.4)
    clean_ax(ax_c, "y")
    add_panel_label(ax_c, "c")

    save_fig(fig, "edfig1_universality_and_replay")


if __name__ == "__main__":
    main()
