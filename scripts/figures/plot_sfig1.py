#!/usr/bin/env python3
"""Generate Supplementary Figure 1: 16-trajectory KS VPT distributions and 440-step CKKS residual diagnostics."""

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
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.4,
        "legend.fontsize": 5.8,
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


def add_panel_label(ax, letter, x=-0.16, y=1.12):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="top", ha="left", color="black")


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf/.png", flush=True)


def compute_openfhe_residuals():
    """Reconstruct exact 1-step OpenFHE residuals r_t = h_CT(t+1) - G_PT(h_CT(t)) over all 440 steps."""
    w = rj("gate1/weights/rsno_ks_s256_all16.json")
    M = int(w["meta"]["s"])
    k_res = int(w["meta"]["k_res"])
    j = np.arange(M, dtype=np.float64)
    k = np.arange(1, k_res + 1, dtype=np.float64)
    angles = np.pi * np.outer(2.0 * j + 1.0, k) / (2.0 * M)
    D_fwd_T = (1.0 / M) * np.cos(angles)
    C_syn_T = 2.0 * np.cos(angles).T
    S_syn_T = 2.0 * np.sin(angles).T

    layers = []
    for key in ("layer1", "layer2"):
        L = w[key]
        layers.append({
            "R": np.asarray(L["R"], dtype=np.float64),
            "W_eu": np.asarray(L["W_even_up"], dtype=np.float64),
            "b_e": np.asarray(L["b_e"], dtype=np.float64),
            "W_ed": np.asarray(L["W_even_down"], dtype=np.float64),
            "ge": np.asarray(L["gamma_e"], dtype=np.float64),
            "W_ou": np.asarray(L["W_odd_up"], dtype=np.float64),
            "W_od": np.asarray(L["W_odd_down"], dtype=np.float64),
            "go": np.asarray(L["gamma_o"], dtype=np.float64),
            "b_out": np.asarray(L["b_out"], dtype=np.float64),
            "poly_c": tuple(float(c) for c in L["poly_c"]),
        })

    def rsno_step(x1d):
        x = np.asarray(x1d, dtype=np.float64)[None, :]
        for L in layers:
            m = x @ D_fwd_T
            uhat = np.einsum("oik,ik->ok", L["R"], m)
            u_even = uhat @ C_syn_T
            u_odd = uhat @ S_syn_T
            c0, c1, c2, c3 = L["poly_c"]
            z_e = L["W_eu"] @ u_even + L["b_e"][:, None]
            p_e = c0 + c1 * z_e + c2 * (z_e ** 2) + c3 * (z_e ** 3)
            z_o = L["W_ou"] @ u_odd
            p_o = z_o ** 2
            x = (u_even
                 + L["ge"][:, None] * (L["W_ed"] @ p_e)
                 + L["go"][:, None] * (L["W_od"] @ p_o)
                 + L["b_out"][:, None])
        return x[0]

    all_res = []
    traj_stats = []
    for ti in range(6):
        d = rj(f"gate1/v4/rsno_epyc_f51_80st_t{ti}.json")
        preds = np.asarray(d["pred_norm"], dtype=np.float64)
        n_st = int(d["completed_steps"])
        res = np.array([preds[t + 1] - rsno_step(preds[t]) for t in range(n_st)], dtype=np.float64)
        all_res.append(res)
        lag1 = float(np.corrcoef(res[:-1].ravel(), res[1:].ravel())[0, 1])
        traj_stats.append({
            "traj": ti,
            "n_steps": n_st,
            "rms": float(np.sqrt(np.mean(res ** 2))),
            "max": float(np.max(np.abs(res))),
            "lag1": lag1,
            "band95": float(1.96 / np.sqrt(n_st - 1)),
        })
    return np.concatenate(all_res, axis=0), traj_stats


def main():
    setup_rc()
    d3 = rj("gate1/fno_fair_baselines_v3.json")
    d4 = rj("gate1/v4/fno_diagnosis_v4.json")
    v52 = rj("gate1/v5/v52_unified_verification.json")
    T_lam = float(v52["unified_L50_prop1"]["T_lambda"])

    all_res, traj_stats = compute_openfhe_residuals()

    fig = plt.figure(figsize=(7.95, 5.40))
    gs_top = GridSpec(1, 1, figure=fig, top=0.94, bottom=0.50, left=0.33, right=0.96)
    gs_bot = GridSpec(1, 2, figure=fig, top=0.38, bottom=0.09, left=0.09, right=0.97, wspace=0.30)

    # Panel a: 10-model 16-trajectory VPT distribution
    ax_a = fig.add_subplot(gs_top[0, 0])
    models = [
        ("RSNO (parity poly, no $d_k$) [623]", d3["fair_v3_baselines"]["RSNO-NoHypervisc"]["all16_dm_vpt"], PAL["rsno"]),
        ("DCT+DST-GELU wide (no $d_k$) [4,073]", d3["fair_v3_baselines"]["DCT+DST-GELU-Wide"]["all16_dm_vpt"], PAL["teal"]),
        ("RSNO (parity poly $+d_k$) [623]", d3["rsno_with_dk_ref"]["all16_dm_vpt"], PAL["rsno"]),
        ("DCT+DST-GELU wide $+d_k$ [4,073]", d3["fair_v3_baselines"]["DCT+DST-GELU-Wide+dk"]["all16_dm_vpt"], PAL["teal"]),
        ("DCT+DST-GELU small (no $d_k$) [541]", d3["fair_v3_baselines"]["DCT+DST-GELU-Small"]["all16_dm_vpt"], PAL["teal"]),
        ("Refl.-FNO complex wide $+d_k$ (prop.) [4,930]", d4["models"]["Reflection-FNO-Complex-Wide+dk (FairInit)"]["all16_dm_vpt"], PAL["amber"]),
        ("DCT-GELU wide $+d_k$ (even only) [3,273]", d3["fair_v3_baselines"]["DCT-GELU-Wide+dk"]["all16_dm_vpt"], PAL["amber"]),
        ("Refl.-FNO real wide (prop., DCT) [3,346]", d4["models"]["Reflection-FNO-Real-Wide (FairInit)"]["all16_dm_vpt"], PAL["amber"]),
        ("Refl.-FNO wide $+d_k$ (rand. init) [7,906]", d3["fair_v3_baselines"]["Reflection-FNO-Wide+dk"]["all16_dm_vpt"], PAL["muted"]),
        ("Refl.-FNO small (rand., no $d_k$) [1,234]", d3["fair_v3_baselines"]["Reflection-FNO-Small"]["all16_dm_vpt"], PAL["muted"]),
    ]

    ypos = np.arange(len(models))[::-1]
    data_list = [np.asarray(m[1], dtype=np.float64) for m in models]

    bp = ax_a.boxplot(
        data_list,
        positions=ypos,
        orientation="horizontal",
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops=dict(color=PAL["charcoal"], lw=1.25),
        whiskerprops=dict(color=PAL["muted"], lw=0.8),
        capprops=dict(color=PAL["muted"], lw=0.8),
    )
    for patch, (_, _, col) in zip(bp["boxes"], models):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
        patch.set_linewidth(0.85)

    rng = np.random.default_rng(42)
    for y, (_, arr, col) in zip(ypos, models):
        a = np.asarray(arr, dtype=np.float64)
        jit = rng.uniform(-0.14, 0.14, size=len(a))
        ax_a.scatter(a, np.full(len(a), y) + jit, s=8.5, color=col, alpha=0.80,
                     edgecolors="white", lw=0.25, zorder=4)
        mu = float(np.mean(a))
        med = float(np.median(a))
        ax_a.scatter([mu], [y], marker="D", s=16, color=PAL["charcoal"], edgecolors="white", lw=0.4, zorder=6)
        ax_a.text(103.5, y, f"{mu:5.2f} ({med:4.1f})", va="center", ha="left",
                  fontsize=5.8, color=col if col != PAL["muted"] else PAL["charcoal"], fontweight="bold")

    ax_a.axvline(T_lam, color=PAL["muted"], ls=":", lw=0.85, zorder=1)
    ax_a.axvline(2.0 * T_lam, color=PAL["muted"], ls="--", lw=0.85, zorder=1)
    ax_a.text(T_lam + 0.9, 10.02, "$1\\,T_\\Lambda$", fontsize=5.8, color=PAL["muted"], va="top")
    ax_a.text(2.0 * T_lam + 0.9, 10.02, "$2\\,T_\\Lambda$", fontsize=5.8, color=PAL["muted"], va="top")
    ax_a.text(103.5, 9.75, "Mean (Med.)", fontsize=5.8, fontweight="bold", color=PAL["charcoal"], ha="left", va="bottom")

    ax_a.set_xlim(-2.0, 121.0)
    ax_a.set_ylim(-0.65, 10.30)
    ax_a.set_yticks(ypos)
    ax_a.set_yticklabels([m[0] for m in models], fontsize=6.1)
    ax_a.set_xticks([0, 20, 40, 60, 80, 100])
    ax_a.set_xlabel("Valid prediction time $T_{\\mathrm{VPT}}$ across 16 unseen KS trajectories (KS units; diamonds = mean)")
    ax_a.set_title("16-Trajectory Plaintext KS Horizon Distributions Across Ten Architectures")
    clean_ax(ax_a, "x")
    add_panel_label(ax_a, "a", x=-0.46, y=1.10)

    # Panel b: Empirical histogram + Gaussian fit of 440 real OpenFHE step residuals
    ax_b = fig.add_subplot(gs_bot[0, 0])
    flat_ms = all_res.ravel() * 1e3  # scale by 10^3
    rms_ms = float(np.sqrt(np.mean(flat_ms ** 2)))
    max_ms = float(np.max(np.abs(flat_ms)))
    mu_ms = float(np.mean(flat_ms))
    sd_ms = float(np.std(flat_ms))
    z = (flat_ms - mu_ms) / sd_ms
    skew = float(np.mean(z ** 3))
    ex_kurt = float(np.mean(z ** 4) - 3.0)

    bins = np.linspace(-3.1, 3.1, 49)
    ax_b.hist(flat_ms, bins=bins, density=True, color=PAL["rsno"], alpha=0.45,
              edgecolor=PAL["rsno"], linewidth=0.45, label="OpenFHE residuals (440 steps)")
    xg = np.linspace(-3.1, 3.1, 300)
    gauss = (1.0 / (sd_ms * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xg - mu_ms) / sd_ms) ** 2)
    ax_b.plot(xg, gauss, color=PAL["bsgs_p1"], lw=1.6, ls="-", label=f"Gaussian $\\mathcal{{N}}(0, \\sigma^2)$")

    info = (f"$n = 440$ steps ($112{{,}}640$ slots)\n"
            f"RMS $= {rms_ms:.3f}\\times 10^{{-3}}$\n"
            f"Max $= {max_ms:.3f}\\times 10^{{-3}}$\n"
            f"Skew $= {skew:+.3f}$, Kurt. $= {ex_kurt:+.3f}$")
    ax_b.text(0.97, 0.96, info, transform=ax_b.transAxes, fontsize=5.5, va="top", ha="right",
              bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD5E0", lw=0.6, alpha=0.92))
    ax_b.set_xlim(-3.2, 3.2)
    ax_b.set_ylim(0, 0.72)
    ax_b.set_xlabel("Single-step residual $r_t = h_{\\mathrm{CT}}^{(t+1)} - \\mathcal{G}_{\\mathrm{PT}}(h_{\\mathrm{CT}}^{(t)})$ ($\\times 10^{-3}$)")
    ax_b.set_ylabel("Probability density")
    ax_b.set_title("Empirical Distribution of OpenFHE Step Residuals")
    ax_b.legend(loc="upper left", fontsize=5.5, handlelength=1.6)
    clean_ax(ax_b, "y")
    add_panel_label(ax_b, "b", x=-0.18, y=1.13)

    # Panel c: Per-trajectory lag-1 autocorrelation with 95% white-noise bands
    ax_c = fig.add_subplot(gs_bot[0, 1])
    xs = np.arange(6)
    lags = [s["lag1"] for s in traj_stats]
    bands = [s["band95"] for s in traj_stats]
    n_steps = [s["n_steps"] for s in traj_stats]
    mean_lag = float(np.mean(lags))

    # Shaded per-trajectory 95% step-level white-noise band
    ax_c.fill_between(np.arange(-0.6, 6.0, 0.2), -0.219, 0.219, color="#EDF2F7", alpha=0.85, zorder=0,
                      label="95% white-noise band ($\\pm 1.96/\\sqrt{n-1}$)")
    for xi, bnd in zip(xs, bands):
        ax_c.plot([xi - 0.34, xi + 0.34], [bnd, bnd], color=PAL["muted"], ls="--", lw=0.8, zorder=1)
        ax_c.plot([xi - 0.34, xi + 0.34], [-bnd, -bnd], color=PAL["muted"], ls="--", lw=0.8, zorder=1)

    ax_c.axhline(0.0, color=PAL["charcoal"], lw=0.75, zorder=2)
    ax_c.axhline(mean_lag, color=PAL["teal"], ls=":", lw=1.2, zorder=2,
                 label=f"Cohort mean ($r_1 = {mean_lag:+.4f}$)")

    colors_c = [PAL["rsno"] if v >= 0 else PAL["bsgs_p05"] for v in lags]
    ax_c.bar(xs, lags, width=0.46, color=colors_c, alpha=0.88, edgecolor=PAL["charcoal"], linewidth=0.45, zorder=3)
    for xi, val in zip(xs, lags):
        off = 0.014 if val >= 0 else -0.016
        va = "bottom" if val >= 0 else "top"
        ax_c.text(xi, val + off, f"{val:+.4f}", ha="center", va=va, fontsize=5.6, fontweight="bold", color=PAL["charcoal"])

    ax_c.set_xlim(-0.55, 5.55)
    ax_c.set_ylim(-0.33, 0.40)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([f"Traj {i}\n($n={n_steps[i]}$)" for i in xs], fontsize=6.0)
    ax_c.set_ylabel("Lag-1 temporal autocorrelation $r_1$")
    ax_c.set_title("Per-Trajectory Lag-1 Residual Correlation")
    ax_c.legend(loc="upper right", fontsize=5.3, handlelength=1.7)
    clean_ax(ax_c, "y")
    add_panel_label(ax_c, "c", x=-0.18, y=1.13)

    save_fig(fig, "sfig1_ks_distribution_and_residuals")


if __name__ == "__main__":
    main()
