#!/usr/bin/env python3
"""Generate Figure 2: 1D Kuramoto-Sivashinsky expressivity, encrypted rollouts, and EPYC performance."""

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
    "rsno_dark": "#004C78",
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

    fig = plt.figure(figsize=(7.85, 5.85))
    gs_top = GridSpec(1, 2, figure=fig, top=0.94, bottom=0.53, left=0.08, right=0.98, width_ratios=[1.02, 1.0], wspace=0.72)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.41, bottom=0.08, left=0.08, right=0.98, width_ratios=[1.08, 1.0], wspace=0.34)

    rsno_t0 = rj("gate1/v4/rsno_epyc_f51_80st_t0.json")
    w = rj("gate1/weights/rsno_ks_s256_all16.json")
    u_scale = w["meta"]["u_scale"]
    L = w["meta"]["L"]
    dt = w["meta"]["dt_sample"]
    true_t0 = np.asarray(w["verification"]["true_phys"][0], dtype=np.float64)
    pred_t0 = np.asarray(rsno_t0["pred_norm"], dtype=np.float64) * u_scale
    n_st = pred_t0.shape[0]
    err_field = np.abs(pred_t0 - true_t0[:n_st])
    rsno_vpt_t0 = float(rsno_t0["vpt_dm_phys"])

    ax_a = fig.add_subplot(gs_top[0, 0])
    im = ax_a.imshow(err_field, aspect="auto", origin="lower", cmap="inferno",
                     extent=[0, L, 0, (n_st - 1) * dt], vmin=0, vmax=0.8)
    ax_a.axhline(0.50, color="#66CCEE", ls="--", lw=1.35, label="BSGS $P=1$ ($L_{\\mathrm{rem}}=11$): 0.50")
    ax_a.axhline(rsno_vpt_t0, color="#00E676", ls="-", lw=1.65, label=f"RSNO VPT ({rsno_vpt_t0:.1f})")
    ax_a.set_ylim(0, 39.5)
    ax_a.set_xlabel("Spatial coordinate $x$")
    ax_a.set_ylabel("KS time units $t$")
    ax_a.set_title(f"{n_st-1}-Step Error Field (Trajectory 0)", pad=14)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=5.1, frameon=False,
                handlelength=1.4, columnspacing=0.8, handletextpad=0.35)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=6.0)
    cbar.ax.set_title("$|\\Delta h|$", fontsize=6.5, pad=3)
    add_panel_label(ax_a, "a", x=-0.18, y=1.10)

    ax_b = fig.add_subplot(gs_top[0, 1])
    fair = rj("gate1/fno_fair_baselines_v3.json")
    diag = rj("gate1/v4/fno_diagnosis_v4.json")["models"]
    fb = fair["fair_v3_baselines"]
    models_b = [
        ("RSNO, no $d_k$ (623)", fb["RSNO-NoHypervisc"]["all16_dm_stats"]["mean"], PAL["rsno_dark"]),
        ("DCT+DST-GELU wide (4.1k)", fb["DCT+DST-GELU-Wide"]["all16_dm_stats"]["mean"], PAL["teal"]),
        ("RSNO $+d_k$ (623)", fair["rsno_with_dk_ref"]["all16_dm_stats"]["mean"], PAL["rsno"]),
        ("DCT+DST-GELU wide+$d_k$ (4.1k)", fb["DCT+DST-GELU-Wide+dk"]["all16_dm_stats"]["mean"], "#2CA07A"),
        ("DCT+DST-GELU small (541)", fb["DCT+DST-GELU-Small"]["all16_dm_stats"]["mean"], PAL["sky"]),
        ("Refl.-FNO cplx, prop. init (4.9k)", diag["Reflection-FNO-Complex-Wide+dk (FairInit)"]["all16_dm_mean"], PAL["bsgs_p05"]),
        ("DCT-GELU even wide (3.3k)", fb["DCT-GELU-Wide+dk"]["all16_dm_stats"]["mean"], PAL["amber"]),
        ("Refl.-FNO real, prop. init (3.3k)", diag["Reflection-FNO-Real-Wide (FairInit)"]["all16_dm_mean"], "#D4A017"),
        ("Refl.-FNO wide+$d_k$, rand. (7.9k)", fb["Reflection-FNO-Wide+dk"]["all16_dm_stats"]["mean"], PAL["brown"]),
        ("Refl.-FNO small, rand. (1.2k)", fb["Reflection-FNO-Small"]["all16_dm_stats"]["mean"], PAL["muted"]),
    ]
    y_pos = np.arange(len(models_b))[::-1]
    vals_b = [m[1] for m in models_b]
    cols_b = [m[2] for m in models_b]
    ax_b.barh(y_pos, vals_b, height=0.66, color=cols_b, edgecolor="none")
    for yp, v, col in zip(y_pos, vals_b, cols_b):
        v_round = np.floor(v * 10.0 + 0.5) / 10.0
        ax_b.text(v + 0.7, yp, f"{v_round:.1f} ({v*lam1:.2f} $T_\\Lambda$)", va="center", ha="left", fontsize=5.5, color=col, fontweight="bold")
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([m[0] for m in models_b], fontsize=5.5)
    ax_b.set_xlim(0, 62.5)
    ax_b.set_xlabel("16-trajectory mean VPT (KS time units)")
    ax_b.set_title("Matched 1D Plaintext Benchmark (10 Models)")
    clean_ax(ax_b, "x")
    add_panel_label(ax_b, "b", x=-0.48, y=1.10)

    ax_c = fig.add_subplot(gs_bot[0, 0])
    p1_rem11 = rj("gate1/v4/bsgs_p1_rem11_6traj.json")
    mbts_6 = rj("gate1/v3/bsgs_p1_metabts_6traj.json")
    t_rsno = np.arange(len(rsno_t0["dm_nrmse"])) * dt
    p05_opt = rj("gate1/v5/bsgs_p05_s50_f51_80st_t0.json")["per_traj"][0]
    dm_p05 = p05_opt["dm_nrmse"]
    t_p05 = np.arange(len(dm_p05)) * dt
    dm_p1 = p1_rem11["per_traj"][0]["dm_nrmse"]
    dm_mb = mbts_6["per_traj"][0]["dm_nrmse"]

    ax_c.axhline(0.40, color=PAL["charcoal"], ls=":", lw=0.9)
    ax_c.text(20.5, 0.44, "VPT threshold (0.40)", fontsize=5.8, color=PAL["charcoal"])
    r_sp = rj("gate1/v5/rsno_spenc_80st_summary.json")["0"]
    dm_sp = r_sp["dm_nrmse"]
    t_sp = np.arange(len(dm_sp)) * dt
    b_sp = rj("gate1/v5/bsgs_p1_spenc_80st_t0.json")["per_traj"][0]
    dm_bsp = b_sp["dm_nrmse"]
    t_bsp = np.arange(len(dm_bsp)) * dt
    ax_c.plot(t_sp, dm_sp, color=PAL["teal"], ls="-", lw=1.7,
              label=f"RSNO SparseEnc ($\\Delta=2^{{58}}$, VPT {float(r_sp['vpt_dm_phys']):.1f})")
    ax_c.plot(t_bsp, dm_bsp, color=PAL["amber"], ls=":", lw=1.45,
              label=f"BSGS $P=1$ SparseEnc ($\\Delta=2^{{49}}$, VPT {float(b_sp['vpt_dm_phys']):.1f})")
    ax_c.plot(t_rsno, rsno_t0["dm_nrmse"], color=PAL["rsno"], ls="-.", lw=1.35,
              label=f"RSNO Uniform ($\\Delta=2^{{50}}$, VPT {rsno_vpt_t0:.1f})")
    ax_c.plot(t_p05, dm_p05, color=PAL["bsgs_p05"], ls="--", lw=1.25,
              label=f"BSGS $P=0.5$ Uniform ($\\Delta=2^{{50}}$, VPT {p05_opt['vpt_dm_phys']:.1f})")
    ax_c.plot(np.arange(len(dm_p1)) * dt, dm_p1, "-o", ms=3.5, color=PAL["bsgs_p1"], lw=1.3,
              label="BSGS $P=1$ Uniform ($L_{\\mathrm{rem}}=11$, fails)")
    ax_c.plot(np.arange(len(dm_mb)) * dt, dm_mb, "-s", ms=3.0, color=PAL["brown"], lw=1.2,
              label="BSGS $P=1$ + Meta-BTS (fails)")
    ax_c.set_xlim(0, 41)
    ax_c.set_ylim(0, 1.65)
    ax_c.set_xlabel("KS time units $t$")
    ax_c.set_ylabel("Demeaned NRMSE vs. PDE")
    ax_c.set_title("OpenFHE Closed-Loop Rollouts (Trajectory 0)")
    ax_c.legend(loc="upper right", fontsize=4.85)
    clean_ax(ax_c, "both")
    add_panel_label(ax_c, "c", x=-0.18, y=1.12)

    ax_d = fig.add_subplot(gs_bot[0, 1])
    ref_epyc = rj("gate1/v4/rsno_epyc_f51_16thr_t0.json")
    p05_ref = rj("gate1/v5/probe_bsgs_p05_s50_f51.json")
    r_sp16 = rj("gate1/v5/probe_rsno_spenc_16thr.json")
    b_sp16 = rj("gate1/v6/e4_bsgs2l_spenc_stream_16thr.json")
    cats = ["RSNO\n(Uniform)", "BSGS $P=0.5$\n(5 boots)", "BSGS $P=1$\n(Uniform)", "RSNO\n(SpEnc*)", "BSGS $P=1$\n(SpEnc*)"]
    lats = [ref_epyc["mean_step_ms"] / 1000.0, p05_ref["mean_step_ms"] / 1000.0, p1_rem11["amortized_step_ms"] / 1000.0,
            r_sp16["mean_step_ms"] / 1000.0, b_sp16["amortized_step_ms"] / 1000.0]
    encs = [0.0, 0.0, 0.0, 0.0, b_sp16["mean_encode_ms"] / 1000.0]
    tots = [l + e for l, e in zip(lats, encs)]
    rams = [ref_epyc["vmhwm_mb"] / 1024.0, p05_ref["vmhwm_mb"] / 1024.0, p1_rem11["vmhwm_mb"] / 1024.0,
            r_sp16["vmhwm_mb"] / 1024.0, b_sp16["vmhwm_mb"] / 1024.0]
    cols_d = [PAL["rsno"], PAL["bsgs_p05"], PAL["bsgs_p1"], PAL["teal"], PAL["amber"]]
    xd = np.arange(len(cats))
    ax_d.bar(xd, lats, width=0.56, color=cols_d)
    ax_d.bar(xd[4], encs[4], width=0.56, bottom=lats[4], color="#B9770E", hatch="///", edgecolor="white", lw=0.4,
             label="Stream diag. encode (+4.8 s)")
    ax_d.axvline(2.5, color="#CBD5E0", ls="--", lw=0.8)
    for xi, lt, tot, rm, col in zip(xd, lats, tots, rams, cols_d):
        lbl_t = f"{tot:.1f} s\n({rm:.1f} GiB)" if xi == 4 else f"{lt:.1f} s\n({rm:.1f} GiB)"
        ax_d.text(xi, tot + 2.2, lbl_t, ha="center", va="bottom",
                  fontsize=5.2, fontweight="bold", color=col)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cats, fontsize=5.4)
    ax_d.set_xlim(-0.55, len(cats) - 0.35)
    ax_d.set_ylim(0, max(tots) * 1.35)
    ax_d.set_ylabel("Single-process step latency (s)")
    ax_d.set_title("16-Thread EPYC Latency & Peak RSS", pad=6)
    ax_d.legend(loc="upper left", fontsize=4.6)
    clean_ax(ax_d, "y")
    add_panel_label(ax_d, "d", x=-0.18, y=1.12)

    save_fig(fig, "fig2_ks_plaintext_and_ciphertext")


if __name__ == "__main__":
    main()
