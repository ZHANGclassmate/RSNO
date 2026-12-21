#!/usr/bin/env python3
"""Generate Supplementary Figure 2: 20-step 2D cardiac potential V stability and fibrotic-scar rank ablation."""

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
    "charcoal": "#222222",
    "muted": "#6E7781",
    "grid": "#E5E8EC",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.4,
        "axes.titlesize": 7.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.4,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 5.4,
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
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


def add_panel_label(ax, letter, x=-0.25, y=1.15):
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
    c20 = rj("gate2/v4/cardiac_20step_long_horizon_v41.json")
    scar_ab = rj("gate2/v5/cardiac_hoo_ry_ablation_v53.json")
    g2_scar = rj("gate2/v4/gate2_v4_summary.json")["cohorts"]["rsno2d_scar_N4"]

    fig = plt.figure(figsize=(7.95, 3.25))
    gs = GridSpec(1, 3, figure=fig, left=0.07, right=0.935, top=0.78, bottom=0.19,
                  width_ratios=[1.0, 1.0, 1.28], wspace=0.35)

    steps = np.arange(1, 21)
    model_cfg = [
        ("RSNO2D_PT", "RSNO-2D (2.9k)", PAL["rsno"], "-", "o"),
        ("ReflectionFNO2D", "Refl.-FNO2D (443k)", PAL["amber"], "--", "s"),
        ("ReflectionFNO2D_LocalR", "Refl.-FNO2D + local $r$ (444k)", PAL["bsgs_p05"], "-.", "^"),
        ("UNet2D", "UNet2D (66k)", PAL["muted"], ":", "D"),
    ]

    # Panel a: Orthotropic 20-step potential V NRMSE
    ax_a = fig.add_subplot(gs[0, 0])
    for mkey, lbl, col, ls, mk in model_cfg:
        y = c20["theta0"][mkey]["per_step_V_mean"]
        ax_a.plot(steps, y, color=col, ls=ls, marker=mk, ms=2.4, markevery=3, lw=1.45, label=lbl)
    ax_a.axvline(10, color=PAL["charcoal"], ls="--", lw=0.75, alpha=0.6)
    ax_a.text(10.5, 0.37, "10-step\nenc. horizon", fontsize=4.9, color=PAL["charcoal"], va="top")
    ax_a.set_xlim(1, 20)
    ax_a.set_ylim(0, 0.40)
    ax_a.set_xticks([1, 5, 10, 15, 20])
    ax_a.set_xlabel("Forecast step $t$")
    ax_a.set_ylabel("Potential $V$ NRMSE vs. PDE")
    ax_a.set_title("20-Step Potential $V$ ($\\theta=0^\\circ$, $N=6$)", pad=6)
    clean_ax(ax_a, "both")
    add_panel_label(ax_a, "a", x=-0.24, y=1.15)

    # Panel b: Fibrotic scar 20-step potential V NRMSE
    ax_b = fig.add_subplot(gs[0, 1])
    for mkey, lbl, col, ls, mk in model_cfg:
        y = c20["scar"][mkey]["per_step_V_mean"]
        ax_b.plot(steps, y, color=col, ls=ls, marker=mk, ms=2.4, markevery=3, lw=1.45, label=lbl)
    ax_b.axvline(10, color=PAL["charcoal"], ls="--", lw=0.75, alpha=0.6)
    ax_b.set_xlim(1, 20)
    ax_b.set_ylim(0, 0.88)
    ax_b.set_xticks([1, 5, 10, 15, 20])
    ax_b.set_xlabel("Forecast step $t$")
    ax_b.set_ylabel("Potential $V$ NRMSE vs. PDE")
    ax_b.set_title("20-Step Potential $V$ (Scar, $N=4$)", pad=6)
    clean_ax(ax_b, "both")
    add_panel_label(ax_b, "b", x=-0.24, y=1.15)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.36, 1.02),
               ncol=2, fontsize=5.4, handlelength=2.0, columnspacing=1.0)

    # Panel c: Fibrotic-scar vertical rank r_y and cross-sine h_oo ablation (plaintext matched N=4)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c2 = ax_c.twinx()

    cfgs = [
        ("$r_y=10$\nno $h_{oo}$\n(2.95k)",
         scar_ab["scar_no_hoo_ry10"]["nrmse_V"],
         scar_ab["scar_no_hoo_ry10"]["nrmse_r"],
         scar_ab["scar_no_hoo_ry10"]["tact_mae"]),
        ("$r_y=10$\n$+h_{oo}$\n(3.01k)",
         scar_ab["scar_hoo_ry10"]["nrmse_V"],
         scar_ab["scar_hoo_ry10"]["nrmse_r"],
         scar_ab["scar_hoo_ry10"]["tact_mae"]),
        ("$r_y=16$\n$+h_{oo}$\n(4.55k)",
         scar_ab["scar_hoo_ry16"]["nrmse_V"],
         scar_ab["scar_hoo_ry16"]["nrmse_r"],
         scar_ab["scar_hoo_ry16"]["tact_mae"]),
        ("$r_y=20$\n$+h_{oo}$\n(5.57k)",
         scar_ab["scar_hoo_ry20"]["nrmse_V"],
         scar_ab["scar_hoo_ry20"]["nrmse_r"],
         scar_ab["scar_hoo_ry20"]["tact_mae"]),
    ]

    xc = np.arange(len(cfgs))
    w = 0.34
    v_vals = [c[1] for c in cfgs]
    r_vals = [c[2] for c in cfgs]
    t_vals = [c[3] for c in cfgs]

    b1 = ax_c.bar(xc - w / 2, v_vals, w, color=PAL["rsno"], alpha=0.90, label="$V$ NRMSE (left)", zorder=2)
    b2 = ax_c.bar(xc + w / 2, r_vals, w, color=PAL["amber"], alpha=0.90, label="$r$ NRMSE (left)", zorder=2)
    l3, = ax_c2.plot(xc, t_vals, color=PAL["teal"], ls="-", lw=1.45, marker="D", ms=4.2,
                     markeredgecolor="white", markeredgewidth=0.5, label="$T_{\\mathrm{act}}$ MAE (right)", zorder=5)

    for xi, vv, rv, tv in zip(xc, v_vals, r_vals, t_vals):
        ax_c.text(xi - w / 2 - 0.03, vv + 0.05, f"{vv:.2f}", ha="center", va="bottom",
                  fontsize=5.2, fontweight="bold", color=PAL["rsno"])
        ax_c.text(xi + w / 2 + 0.03, rv + 0.05, f"{rv:.2f}", ha="center", va="bottom",
                  fontsize=5.2, fontweight="bold", color="#B37700")
        t_off = 0.22 if xi != 3 else 0.24
        tx = xi if xi != 3 else xi - 0.24
        ax_c2.text(tx, tv + t_off, f"{tv:.2f}", ha="center", va="bottom",
                   fontsize=5.2, fontweight="bold", color=PAL["teal"],
                   bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.88))

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[0] for c in cfgs], fontsize=5.6)
    ax_c.set_ylim(0, 2.70)
    ax_c2.set_ylim(0, 4.10)
    ax_c.set_ylabel("10-step NRMSE ($V, r$)")
    ax_c2.set_ylabel("Activation $T_{\\mathrm{act}}$ MAE (steps)", color=PAL["teal"])
    ax_c2.tick_params(axis="y", colors=PAL["teal"])
    ax_c.set_title("Fibrotic-Scar Rank & $h_{oo}$ Ablation", pad=6)
    ax_c.spines["top"].set_visible(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c.grid(True, axis="y", color=PAL["grid"], lw=0.55, zorder=0)
    ax_c.set_axisbelow(True)

    # Combined clean legend at top-left of Panel c
    ax_c.legend([b1, b2, l3], ["$V$ NRMSE", "$r$ NRMSE", "$T_{\\mathrm{act}}$ MAE"],
                loc="upper left", fontsize=5.0, handlelength=1.4)
    add_panel_label(ax_c, "c", x=-0.20, y=1.15)

    save_fig(fig, "sfig2_cardiac_20step_V_and_scar_ry")


if __name__ == "__main__":
    main()
