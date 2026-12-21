#!/usr/bin/env python3
"""Generate Figure 4: 2D cardiac reaction-diffusion regimes and matched-cohort accuracy."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)

PAL = {
    "rsno": "#0072B2",
    "bsgs_p05": "#CC79A7",
    "amber": "#E69F00",
    "muted": "#6E7781",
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


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=PAL["grid"], linewidth=0.55, linestyle="-", zorder=0)
        ax.set_axisbelow(True)


def add_panel_label(ax, letter, x=-0.18, y=1.14):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="black")


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf/.png", flush=True)


def compute_activation_time(V_seq, dt=1.0, threshold=0.5):
    T, H, W = V_seq.shape
    t_act = np.full((H, W), np.inf, dtype=np.float64)
    for t in range(T):
        mask = (V_seq[t] >= threshold) & np.isinf(t_act)
        if t == 0:
            t_act[mask] = 0.0
        else:
            v0 = V_seq[t - 1][mask]
            v1 = V_seq[t][mask]
            frac = np.clip((threshold - v0) / np.maximum(v1 - v0, 1e-12), 0.0, 1.0)
            t_act[mask] = (t - 1.0 + frac) * dt
    return t_act


def main():
    setup_rc()
    g2_sum = rj("gate2/v4/gate2_v4_summary.json")["cohorts"]
    prior_ab = rj("gate2/v4/cardiac_prior_ablation_v4.json")["regimes"]

    fig = plt.figure(figsize=(7.80, 6.75))
    gs_top = GridSpec(3, 5, figure=fig, top=0.95, bottom=0.415, left=0.07, right=0.985, wspace=0.07, hspace=0.14)
    gs_bot = GridSpec(1, 3, figure=fig, top=0.31, bottom=0.07, left=0.07, right=0.985, wspace=0.28)

    configs = [
        ("a", "$\\theta=0^\\circ$\nOrthotropic", "gate2/weights/rsno_2d_cardiac_v2_64x64.json",
         "gate2/v3/rsno2d_th0_10step_t0.json", False, 1.10),
        ("b", "$\\theta=30^\\circ$ ($+h_{oo}$)\nOblique fiber", "gate2/weights/rsno_2d_cardiac_theta30_hoo.json",
         "gate2/v3/rsno2d_th30_10step_t0.json", False, 0.16),
        ("c", "Fibrotic scar\n($\\theta=20^\\circ$, $20\\times$)", "gate2/weights/rsno_2d_cardiac_scar_hoo.json",
         "gate2/v3/rsno2d_scar_10step_t0.json", True, 0.36),
    ]
    col_titles = ["PDE ref. $V(t=10)$", "Encrypted $V(t=10)$", "PDE ref. $r(t=10)$", "Encrypted $r(t=10)$", "Encrypted $T_{\\mathrm{act}}$"]

    scar_ell = None
    scar_npz_path = os.path.join(ROOT, "gate2", "data", "cardiac_scar_64x64.npz")
    if os.path.exists(scar_npz_path):
        sd = np.load(scar_npz_path)
        scar_ell = sd["scar_mask"] < 0.5

    im_v = im_r_norm = im_t = None
    for row_i, (let, rlabel, w_rel, ct_rel, show_scar, r_vmax) in enumerate(configs):
        wt = rj(w_rel)
        ct = rj(ct_rel)
        sc = np.asarray(wt["meta"]["ch_scale"], dtype=np.float64)
        pred_phys = np.swapaxes(np.asarray(ct["pred_norm"], dtype=np.float64), -2, -1) * sc[None, :, None, None]
        true_phys = np.asarray(wt["verification"]["true_phys"][0][:11], dtype=np.float64)

        tact_ct = compute_activation_time(pred_phys[:, 0], 1.0, threshold=0.5)
        tact_true = compute_activation_time(true_phys[:, 0], 1.0, threshold=0.5)
        tact_plot = np.where(np.isfinite(tact_ct), tact_ct, np.nan)

        fields = [
            (true_phys[10, 0], "viridis", 0.0, 1.0),
            (pred_phys[10, 0], "viridis", 0.0, 1.0),
            (true_phys[10, 1] / r_vmax, "magma", 0.0, 1.0),
            (pred_phys[10, 1] / r_vmax, "magma", 0.0, 1.0),
            (tact_plot, "plasma_r", 0.0, 10.0),
        ]
        for col_i, (arr, cmap_name, vmin, vmax) in enumerate(fields):
            ax = fig.add_subplot(gs_top[row_i, col_i])
            cm = plt.get_cmap(cmap_name).copy()
            cm.set_bad(color="#F2F4F7")
            im = ax.imshow(arr, origin="lower", cmap=cm, vmin=vmin, vmax=vmax)
            if show_scar and scar_ell is not None:
                ax.contour(scar_ell.astype(float), levels=[0.5], colors=["white" if col_i < 4 else "black"],
                           linewidths=0.85, linestyles="--")
            if col_i == 4:
                ax.contour(np.isfinite(tact_true).astype(float), levels=[0.5], colors=["#00E5FF"],
                           linewidths=0.95, linestyles=":")
                if row_i == 2:
                    ax.text(0.04, 0.06, "PDE front (cyan)", transform=ax.transAxes,
                            fontsize=4.6, color="#005A8D", fontweight="bold", va="bottom", ha="left",
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.82, ec="none"))
            if col_i == 2:
                ax.text(0.04, 0.93, f"$[0, {r_vmax:.2f}]$", transform=ax.transAxes,
                        fontsize=5.2, color="white", fontweight="bold", va="top", ha="left",
                        bbox=dict(boxstyle="round,pad=0.14", fc="black", alpha=0.55, ec="none"))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_i], fontsize=7.0, pad=4)
            if col_i == 0:
                ax.set_ylabel(rlabel, fontsize=6.7, fontweight="bold", labelpad=5)
                ax.text(-0.40, 1.12, let, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="top")
            if row_i == 2:
                if col_i == 1:
                    im_v = im
                elif col_i == 3:
                    im_r_norm = im
                elif col_i == 4:
                    im_t = im

    for (im_obj, left, width, lbl) in [
        (im_v, 0.14, 0.24, "$V$"),
        (im_r_norm, 0.49, 0.24, "$r / r_{\\max}$ (row-matched scale)"),
        (im_t, 0.81, 0.16, "$T_{\\mathrm{act}}$ (steps)"),
    ]:
        cax = fig.add_axes([left, 0.375, width, 0.011])
        cb = fig.colorbar(im_obj, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=5.8, pad=1)
        cb.set_label(lbl, fontsize=6.2, labelpad=1)

    reg_keys = ["theta0", "theta30", "scar"]
    rsno_keys = ["rsno2d_theta0_N6", "rsno2d_theta30_N4", "rsno2d_scar_N4"]
    x_labels = ["$\\theta=0^\\circ$\n($N=6$)", "$\\theta=30^\\circ$\n($N=4$)", "Scar\n($N=4$)"]
    xb = np.arange(3)
    w_bar = 0.19
    offsets = [-1.5 * w_bar, -0.5 * w_bar, 0.5 * w_bar, 1.5 * w_bar]
    model_specs = [
        ("RSNO-2D (encrypted)", PAL["rsno"]),
        ("Refl.-FNO2D (plaintext)", PAL["amber"]),
        ("Refl.-FNO2D + local $r$ (ptxt)", PAL["bsgs_p05"]),
        ("UNet2D (plaintext)", PAL["muted"]),
    ]
    metrics_cfg = [
        ("d", "nrmse_V_ct", "nrmse_V_10", "10-Step $V$ NRMSE vs. PDE", 1.24),
        ("e", "nrmse_r_ct", "nrmse_r_10", "10-Step Recovery $r$ NRMSE", 4.15),
        ("f", "act_mae_ct", "tact_mae_10", "Activation $T_{\\mathrm{act}}$ MAE (steps)", 5.5),
    ]
    rng_jit = np.random.default_rng(7)
    for idx_m, (let, r_key, pt_key, title_m, ymax) in enumerate(metrics_cfg):
        ax = fig.add_subplot(gs_bot[0, idx_m])
        all_means, all_scatters = [], []
        for m_i, (mlbl, mcol) in enumerate(model_specs):
            means, scatters = [], []
            for reg_i, (rk, rsno_k) in enumerate(zip(reg_keys, rsno_keys)):
                n_match = 6 if rk == "theta0" else 4
                if m_i == 0:
                    vals = [t[r_key] for t in g2_sum[rsno_k]["per_traj"]]
                elif m_i == 1:
                    vals = [t[pt_key] for t in prior_ab[rk]["ReflectionFNO2D"]["per_traj"][:n_match]]
                elif m_i == 2:
                    vals = [t[pt_key] for t in prior_ab[rk]["ReflectionFNO2D_LocalR"]["per_traj"][:n_match]]
                else:
                    vals = [t[pt_key] for t in prior_ab[rk]["UNet2D"]["per_traj"][:n_match]]
                means.append(float(np.nanmean(vals)))
                scatters.append(vals)
            all_means.append(means)
            all_scatters.append(scatters)

            ax.bar(xb + offsets[m_i], means, w_bar, label=mlbl, color=mcol, alpha=0.92)
            for reg_i, vals in enumerate(scatters):
                jit = rng_jit.uniform(-0.042, 0.042, size=len(vals))
                ax.scatter(np.full(len(vals), xb[reg_i] + offsets[m_i]) + jit, vals,
                           color="#111111", s=7.2, alpha=0.72, zorder=5, edgecolors="white", lw=0.25)

        for reg_i, mv in enumerate(all_means[0]):
            y_top = max(all_scatters[0][reg_i])
            if idx_m == 0 and reg_i == 0:
                y_top = max(y_top, max(all_scatters[1][reg_i]))
            ax.text(xb[reg_i] + offsets[0] - 0.02, y_top + 0.045 * ymax,
                    f"{mv:.2f}", ha="center", va="bottom", fontsize=5.6, color=PAL["rsno"], fontweight="bold",
                    zorder=6, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))

        ax.set_xticks(xb)
        ax.set_xticklabels(x_labels, fontsize=6.5)
        ax.set_ylim(0, ymax)
        if idx_m == 1:
            ax.set_yticks([0, 1, 2, 3, 4])
        elif idx_m == 2:
            ax.set_yticks([0, 1, 2, 3, 4, 5])
        ax.set_title(title_m, fontsize=7.6)
        clean_ax(ax, "y")
        if idx_m == 0:
            handles, labels = ax.get_legend_handles_labels()
            dot_h = Line2D([0], [0], marker="o", color="none", markerfacecolor="#111111",
                           markeredgecolor="white", markersize=4.0, label="Individual trajectories")
            ax.legend(handles + [dot_h], labels + ["Individual trajectories"], loc="upper left", fontsize=5.4, handlelength=1.4)
        add_panel_label(ax, let, x=-0.18, y=1.14)

    save_fig(fig, "fig4_cardiac_2d_regimes")


if __name__ == "__main__":
    main()
