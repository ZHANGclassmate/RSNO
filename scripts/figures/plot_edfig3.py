#!/usr/bin/env python3
"""Generate Extended Data Figure 3: 20-step 2D cardiac stability and anisotropic wall-flux boundary audit."""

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
        "font.size": 7.5,
        "axes.titlesize": 7.9,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 5.6,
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


def add_panel_label(ax, letter, x=-0.20, y=1.12):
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
    g2 = rj("gate2/v4/gate2_v4_summary.json")["cohorts"]

    fig = plt.figure(figsize=(7.95, 3.10))
    gs = GridSpec(1, 3, figure=fig, left=0.07, right=0.985, top=0.79, bottom=0.16, width_ratios=[1.0, 1.0, 1.15], wspace=0.35)

    steps = np.arange(1, 21)
    model_cfg = [
        ("RSNO2D_PT", "RSNO-2D (2.9k)", PAL["rsno"], "-", "o"),
        ("ReflectionFNO2D", "Refl.-FNO2D (443k)", PAL["amber"], "--", "s"),
        ("ReflectionFNO2D_LocalR", "Refl.-FNO2D + local $r$ (444k)", PAL["bsgs_p05"], "-.", "^"),
        ("UNet2D", "UNet2D (66k)", PAL["muted"], ":", "D"),
    ]

    # Panel a: Orthotropic 20-step recovery r NRMSE trajectory
    ax_a = fig.add_subplot(gs[0, 0])
    for mkey, lbl, col, ls, mk in model_cfg:
        y = c20["theta0"][mkey]["per_step_r_mean"]
        ax_a.plot(steps, y, color=col, ls=ls, marker=mk, ms=2.5, markevery=3, lw=1.45, label=lbl)
    ax_a.axvline(10, color=PAL["charcoal"], ls="--", lw=0.75, alpha=0.6)
    ax_a.text(10.4, 2.52, "10-step\nenc. horizon", fontsize=4.8, color=PAL["charcoal"], va="top")
    ax_a.set_xlim(1, 20)
    ax_a.set_ylim(0, 2.75)
    ax_a.set_xticks([1, 5, 10, 15, 20])
    ax_a.set_xlabel("Forecast step $t$")
    ax_a.set_ylabel("Recovery $r$ NRMSE vs. PDE")
    ax_a.set_title("20-Step Recovery ($\\theta=0^\\circ$, $N=6$)")
    clean_ax(ax_a, "both")
    add_panel_label(ax_a, "a")

    # Panel b: Fibrotic scar 20-step recovery r NRMSE trajectory
    ax_b = fig.add_subplot(gs[0, 1])
    for mkey, lbl, col, ls, mk in model_cfg:
        y = c20["scar"][mkey]["per_step_r_mean"]
        ax_b.plot(steps, y, color=col, ls=ls, marker=mk, ms=2.5, markevery=3, lw=1.45, label=lbl)
    ax_b.axvline(10, color=PAL["charcoal"], ls="--", lw=0.75, alpha=0.6)
    ax_b.set_xlim(1, 20)
    ax_b.set_ylim(0, 1.85)
    ax_b.set_xticks([1, 5, 10, 15, 20])
    ax_b.set_xlabel("Forecast step $t$")
    ax_b.set_ylabel("Recovery $r$ NRMSE vs. PDE")
    ax_b.set_title("20-Step Recovery (Scar, $N=4$)")
    clean_ax(ax_b, "both")
    add_panel_label(ax_b, "b")

    # Shared top legend for Panels a & b, cleanly clear of panel labels
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.35, 1.01),
               ncol=2, fontsize=5.5, handlelength=2.0, columnspacing=1.1)

    # Panel c: Encrypted anisotropic normal wall-flux audit (log scale + per-trajectory scatter)
    ax_c = fig.add_subplot(gs[0, 2])
    wt_v2 = rj("gate2/weights/rsno_2d_cardiac_v2_64x64.json")
    ch_sc = np.asarray(wt_v2["meta"]["ch_scale"], dtype=np.float64)
    dx_g = 40.0 / 64.0
    p0_flux = []
    for ti in range(6):
        d_p0 = rj(f"gate2/v6/bsgs2d_4096_s48_f51_10st_t{ti}.json")
        pn = np.asarray(d_p0["pred_norm"], dtype=np.float64)
        vp = np.swapaxes(pn, -2, -1)[1:, 0] * ch_sc[0]
        dL = (-2.0 * vp[:, :, 0] + 3.0 * vp[:, :, 1] - vp[:, :, 2]) / dx_g
        dR = (2.0 * vp[:, :, -1] - 3.0 * vp[:, :, -2] + vp[:, :, -3]) / dx_g
        dB = (-2.0 * vp[:, 0, :] + 3.0 * vp[:, 1, :] - vp[:, 2, :]) / dx_g
        dT = (2.0 * vp[:, -1, :] - 3.0 * vp[:, -2, :] + vp[:, -3, :]) / dx_g
        p0_flux.append(float(np.sqrt(np.mean(np.concatenate([1.0 * dL, 1.0 * dR, 0.25 * dB, 0.25 * dT], axis=1) ** 2))))

    cohorts = [
        ("rsno2d_theta0_N6", "RSNO\n$0^\\circ$", PAL["rsno"], None),
        ("rsno2d_theta30_N4", "RSNO\n$30^\\circ$", PAL["sky"], None),
        ("rsno2d_scar_N4", "RSNO\nScar", PAL["teal"], None),
        ("bsgs2d_row_N6", "BSGS\nRow", PAL["amber"], None),
        ("bsgs2d_4096_s48_f51", "BSGS\n4096", PAL["bsgs_p1"], p0_flux),
    ]
    xc = np.arange(len(cohorts))
    rng = np.random.default_rng(11)
    means = []
    for i, (ck, _, col, override_vals) in enumerate(cohorts):
        vals = override_vals if override_vals is not None else [t["flux_rms_ct"] for t in g2[ck]["per_traj"]]
        mu = float(np.mean(vals))
        means.append(mu)
        ax_c.bar(i, mu, width=0.56, color=col, alpha=0.88, zorder=2)
        jit = rng.uniform(-0.11, 0.11, size=len(vals))
        ax_c.scatter(np.full(len(vals), i) + jit, vals, color="#111111", s=8.0, alpha=0.78,
                     zorder=5, edgecolors="white", lw=0.25)
        y_lbl = max(max(vals), mu) * 1.28
        ax_c.text(i, y_lbl, f"{mu:.4f}" if mu < 0.05 else f"{mu:.3f}",
                  ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=col)

    ax_c.set_yscale("log")
    ax_c.set_ylim(1.5e-3, 0.45)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([c[1] for c in cohorts], fontsize=5.7)
    ax_c.set_ylabel("Encrypted wall flux $\\mathrm{flux}_{\\mathrm{rms}}$ (log)")
    ax_c.set_title("Anisotropic No-Flux Wall Audit")
    clean_ax(ax_c, "y")
    add_panel_label(ax_c, "c", x=-0.22, y=1.12)

    save_fig(fig, "edfig3_cardiac_20step_and_flux")


if __name__ == "__main__":
    main()
