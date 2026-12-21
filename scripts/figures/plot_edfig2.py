#!/usr/bin/env python3
"""Generate Extended Data Figure 2: Per-trajectory 1D KS closed-loop rollouts across all six held-out trajectories."""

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
    "charcoal": "#222222",
    "grid": "#E5E8EC",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.0,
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


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="both", color=PAL["grid"], linewidth=0.55, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf/.png", flush=True)


def main():
    setup_rc()
    w = rj("gate1/weights/rsno_ks_s256_all16.json")
    u_scale = float(w["meta"]["u_scale"])
    dt = float(w["meta"]["dt_sample"])
    roll_phys = np.asarray(w["verification"]["rollout_norm"], dtype=np.float64) * u_scale
    true_phys = np.asarray(w["verification"]["true_phys"], dtype=np.float64)
    dm_rms_norm = np.asarray(w["verification"]["dm_rms_norm"], dtype=np.float64)

    rsno_sp_all = rj("gate1/v5/rsno_spenc_80st_summary.json")
    bsgs_p1_unif = rj("gate1/v4/bsgs_p1_rem11_6traj.json")["per_traj"]

    fig = plt.figure(figsize=(7.90, 4.95))
    gs = GridSpec(2, 3, figure=fig, top=0.87, bottom=0.10, left=0.075, right=0.985, wspace=0.26, hspace=0.38)
    letters = ["a", "b", "c", "d", "e", "f"]

    legend_handles = None
    legend_labels = None

    for i in range(6):
        ax = fig.add_subplot(gs[i // 3, i % 3])

        # Plaintext surrogate demeaned NRMSE on 80-step window (t = 0..40); dm_rms_norm stores spatial L2 norm
        pred_pt = roll_phys[i, :81]
        true_pt = true_phys[i, :81]
        err_dm = (pred_pt - pred_pt.mean(axis=1, keepdims=True)) - (true_pt - true_pt.mean(axis=1, keepdims=True))
        pt_nrmse = np.linalg.norm(err_dm, axis=1) / dm_rms_norm[i]
        t_pt = np.arange(len(pt_nrmse)) * dt

        rsno_u = rj(f"gate1/v4/rsno_epyc_f51_80st_t{i}.json")
        dm_ru = rsno_u["dm_nrmse"]
        t_ru = np.arange(len(dm_ru)) * dt

        p05 = rj(f"gate1/v5/bsgs_p05_s50_f51_80st_t{i}.json")["per_traj"][0]
        dm_p05 = p05["dm_nrmse"]
        t_p05 = np.arange(len(dm_p05)) * dt

        dm_rsp = rsno_sp_all[str(i)]["dm_nrmse"]
        t_rsp = np.arange(len(dm_rsp)) * dt

        p1sp = rj(f"gate1/v5/bsgs_p1_spenc_80st_t{i}.json")["per_traj"][0]
        dm_p1sp = p1sp["dm_nrmse"]
        t_p1sp = np.arange(len(dm_p1sp)) * dt

        dm_p1u = bsgs_p1_unif[i]["dm_nrmse"]
        t_p1u = np.arange(len(dm_p1u)) * dt

        ax.axhline(0.40, color=PAL["charcoal"], ls=":", lw=0.85, zorder=1)
        ax.plot(t_pt, pt_nrmse, color="#555555", lw=2.2, alpha=0.35, label="Plaintext RSNO (float64)", zorder=2)
        ax.plot(t_ru, dm_ru, color=PAL["rsno"], lw=1.45, label="RSNO Uniform ($\\Delta=2^{50}$)", zorder=4)
        ax.plot(t_p05, dm_p05, color=PAL["bsgs_p05"], ls="--", lw=1.25, label="BSGS $P=0.5$ Uniform ($\\Delta=2^{50}$)", zorder=3)
        ax.plot(t_rsp, dm_rsp, color=PAL["teal"], ls="-.", lw=1.2, label="RSNO SparseEnc ($\\Delta=2^{58}$)", zorder=5)
        ax.plot(t_p1sp, dm_p1sp, color=PAL["amber"], ls=":", lw=1.35, label="BSGS $P=1$ SparseEnc ($\\Delta=2^{49}$)", zorder=6)
        ax.plot(t_p1u, dm_p1u, "-o", ms=3.0, color=PAL["bsgs_p1"], lw=1.2, label="BSGS $P=1$ Uniform ($\\Delta=2^{43}$, fails)", zorder=7)

        v_u = float(rsno_u["vpt_dm_phys"])
        v_sp = float(rsno_sp_all[str(i)]["vpt_dm_phys"])
        u_tag = f"{v_u:.1f}+" if rsno_u.get("vpt_dm_censored") else f"{v_u:.1f}"
        sp_tag = f"{v_sp:.1f}+" if rsno_sp_all[str(i)].get("vpt_dm_censored") else f"{v_sp:.1f}"
        ax.text(0.97, 0.94, f"RSNO Uniform: {u_tag}\nRSNO SparseEnc: {sp_tag}",
                transform=ax.transAxes, fontsize=5.1, ha="right", va="top", color=PAL["charcoal"],
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#D0D7DE", lw=0.55, alpha=0.90))

        ax.set_xlim(0, 41)
        ax.set_ylim(0, 1.55)
        ax.set_title(f"Trajectory {i}", pad=4)
        if i >= 3:
            ax.set_xlabel("KS time units $t$")
        if i % 3 == 0:
            ax.set_ylabel("Demeaned NRMSE vs. PDE")
        clean_ax(ax)
        ax.text(-0.18, 1.13, letters[i], transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")

        if i == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    fig.legend(legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.53, 0.995),
               ncol=3, fontsize=6.1, handlelength=2.2, columnspacing=1.4)

    save_fig(fig, "edfig2_ks_all6_trajectories")


if __name__ == "__main__":
    main()
