#!/usr/bin/env python3
"""Generate programmatic components for edfig4."""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Ellipse, Rectangle, FancyBboxPatch, Arc

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures", "components"))
os.makedirs(OUT_DIR, exist_ok=True)

PAL = {
    # Muted publication palette
    "ink": "#1F2D3D",
    "slate": "#3B5268",
    "muted": "#5C6F82",
    "divider": "#CFD9E3",
    "blue": "#2C6B9E",
    "blue_dark": "#1E4F78",
    "blue_soft": "#E5EFF7",
    "card_ice": "#EEF4F8",
    "band_cream": "#FAF6EC",
    "band_ice": "#EFF4F8",
    "teal": "#2B8A78",
    "teal_soft": "#E4F4F0",
    "orange": "#C86428",
    "orange_soft": "#FCECE1",
    "amber": "#D4882A",
    "red_line": "#B83B3B",
    "red_bg": "#FBEBE8",
    "grid": "#E6ECF1",
    "q_blue": "#BFD3E4",
    "p_slate": "#8FA7BE",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.3,
        "axes.titlesize": 7.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "legend.fontsize": 5.5,
        "legend.frameon": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.default": "regular",
    })


def rj(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig, stem):
    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[Saved] {stem}.pdf/.png", flush=True)


def arrow(ax, x0, y0, x1, y1, color="#3B5268", lw=0.88, style="-|>,head_width=0.15,head_length=0.22"):
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=7,
    )


def rbox(ax, x, y, w, h, fc="white", ec="#3B5268", lw=0.75, r=0.008, ls="-", zorder=3):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(b)
    return b


def rect(ax, x, y, w, h, fc="white", ec="#3B5268", lw=0.72, ls="-", zorder=3):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def draw_tiny_lock(ax, cx, cy, s=0.026, aspect=2.65, color="#2C4459"):
    sx, sy = s / aspect, s
    ax.add_patch(FancyBboxPatch((cx - sx * 0.58, cy - sy * 0.52), sx * 1.16, sy * 0.78,
                                boxstyle="round,pad=0.0,rounding_size=0.0018",
                                facecolor=color, edgecolor="none", zorder=6))
    ax.add_patch(Arc((cx, cy + sy * 0.24), sx * 0.72, sy * 0.80,
                     angle=0, theta1=0, theta2=180, color=color, lw=0.95, zorder=5))
    ax.plot([cx], [cy - sy * 0.14], "o", ms=1.0, color="white", zorder=7)


def draw_tiny_key(ax, cx, cy, s=0.024, aspect=3.1, color="#2C4459"):
    sx, sy = s / aspect, s
    ax.add_patch(Ellipse((cx - sx * 0.40, cy), width=sx * 0.62, height=sy * 0.62, fill=False,
                         edgecolor=color, lw=0.95, zorder=6))
    ax.plot([cx - sx * 0.08, cx + sx * 0.65], [cy, cy], color=color, lw=0.95, zorder=6)
    ax.plot([cx + sx * 0.36, cx + sx * 0.36], [cy, cy - sy * 0.30], color=color, lw=0.85, zorder=6)
    ax.plot([cx + sx * 0.58, cx + sx * 0.58], [cy, cy - sy * 0.30], color=color, lw=0.85, zorder=6)


def draw_radix2_butterfly(ax, x0, y0, w, h, n=8, color="#2C6B9E", inverse=False, lw=0.42):
    stages = int(math.log2(n))
    xs = np.linspace(x0 + 0.08 * w, x0 + 0.92 * w, stages + 1)
    ys = np.linspace(y0 + 0.11 * h, y0 + 0.89 * h, n)
    order = range(stages) if not inverse else range(stages - 1, -1, -1)
    for col_idx, st in enumerate(order):
        span = 1 << st
        xa, xb = xs[col_idx], xs[col_idx + 1]
        for base in range(0, n, 2 * span):
            for k in range(span):
                i1, i2 = base + k, base + k + span
                ax.plot([xa, xb], [ys[i1], ys[i1]], color="#7D93A8", lw=lw, alpha=0.55, zorder=4)
                ax.plot([xa, xb], [ys[i2], ys[i2]], color="#7D93A8", lw=lw, alpha=0.55, zorder=4)
                ax.plot([xa, xb], [ys[i1], ys[i2]], color=color, lw=lw + 0.08, alpha=0.82, zorder=5)
                ax.plot([xa, xb], [ys[i2], ys[i1]], color=color, lw=lw + 0.08, alpha=0.82, zorder=5)
    for xv in xs:
        ax.scatter(np.full(n, xv), ys, s=2.0, color=PAL["ink"], zorder=6, lw=0)


def dct2_real(u):
    M = len(u)
    j = np.arange(M, dtype=np.float64)
    k = np.arange(M, dtype=np.float64)[:, None]
    C = np.cos(np.pi * (2.0 * j[None, :] + 1.0) * k / (2.0 * M))
    return (1.0 / M) * (C @ u)


def main():
    setup_rc()
    w_ks = rj("gate1/weights/rsno_ks_s256_all16.json")
    rsno_t0 = rj("gate1/v4/rsno_epyc_f51_80st_t0.json")
    bsgs_p1 = rj("gate1/v4/bsgs_p1_rem11_6traj.json")
    true_ks = np.asarray(w_ks["verification"]["true_phys"][0], dtype=np.float64)
    u0 = true_ks[0] - np.mean(true_ks[0])
    uT = true_ks[70] - np.mean(true_ks[70])
    m_dct = dct2_real(u0)

    # Exact zero-slope even cosine & zero-boundary odd sine synthesis (multi-crest symmetry)
    x_grid = np.linspace(0, 1, 256)
    u_ev = 0.58 * np.cos(4 * np.pi * x_grid) - 0.42 * np.cos(6 * np.pi * x_grid)
    u_od = 0.58 * np.sin(4 * np.pi * x_grid) - 0.42 * np.sin(6 * np.pi * x_grid)
    u_ev /= np.max(np.abs(u_ev))
    u_od /= np.max(np.abs(u_od))

    fig = plt.figure(figsize=(8.65, 5.18))
    gs = GridSpec(2, 2, figure=fig, top=0.955, bottom=0.085, left=0.022, right=0.985,
                  height_ratios=[1.22, 1.0], width_ratios=[2.02, 1.0], hspace=0.22, wspace=0.21)

    # Subtle horizontal and vertical panel dividers
    fig.add_artist(plt.Line2D([0.020, 0.985], [0.468, 0.468], color=PAL["divider"], lw=0.80))
    fig.add_artist(plt.Line2D([0.628, 0.628], [0.040, 0.452], color=PAL["divider"], lw=0.80))

    # ==========================================================================
    # PANEL A: Client-Cloud Workflow & Ring-Spectral Mapping (M = 8)
    # ==========================================================================
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.axis("off")

    ax_a.text(0.002, 1.045, "a", fontsize=10.5, fontweight="bold", color=PAL["ink"], va="top", ha="left")
    ax_a.text(0.022, 1.038, "Client–Cloud Workflow & Ring-Spectral Mapping ($M = 8$)",
              fontsize=7.8, fontweight="bold", color=PAL["ink"], va="top", ha="left")

    # Vertical dashed divider between Client-Cloud (left) and Ring-Spectral Mapping (right)
    ax_a.plot([0.242, 0.242], [0.03, 0.94], color=PAL["divider"], ls="--", lw=0.90, zorder=1)

    # ---------- A-LEFT: Client -> Cloud -> Client cards (Soft ice-blue cards) ----------
    # Top Client card
    rbox(ax_a, 0.004, 0.765, 0.222, 0.175, fc=PAL["card_ice"], ec=PAL["slate"], lw=0.72, r=0.010, zorder=2)
    ax_a.text(0.013, 0.916, "Client", fontsize=5.8, fontweight="bold", color=PAL["ink"], ha="left", va="top", zorder=4)
    ax_a.text(0.013, 0.822, "$u(x,0)$", fontsize=5.6, color=PAL["ink"], ha="left", va="center", zorder=4)
    # Real KS mini wave inline
    xu = np.linspace(0, 1, len(u0))
    u0n = u0 / (np.max(np.abs(u0)) + 1e-12)
    ax_a.plot(0.056 + 0.036 * xu, 0.825 + 0.034 * u0n, color=PAL["blue"], lw=0.95, zorder=5)
    arrow(ax_a, 0.095, 0.825, 0.164, 0.825, color=PAL["slate"], lw=0.80)
    ax_a.text(0.129, 0.850, "KS ($M=256$)", fontsize=4.65, color=PAL["ink"], ha="center", va="bottom", zorder=4)
    rbox(ax_a, 0.166, 0.790, 0.052, 0.072, fc="#D5E3EE", ec=PAL["slate"], lw=0.68, r=0.006, zorder=4)
    ax_a.text(0.183, 0.826, "Enc", fontsize=5.0, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=5)
    draw_tiny_lock(ax_a, 0.207, 0.826, s=0.036, aspect=3.1, color=PAL["ink"])

    arrow(ax_a, 0.115, 0.762, 0.115, 0.678, color=PAL["slate"], lw=0.95)

    # Middle Cloud card with real OpenFHE closed-loop NRMSE plot
    rbox(ax_a, 0.004, 0.268, 0.222, 0.405, fc=PAL["card_ice"], ec=PAL["slate"], lw=0.72, r=0.010, zorder=2)
    ax_a.text(0.013, 0.650, "Cloud (encrypted $u_t$)", fontsize=5.8, fontweight="bold",
              color=PAL["ink"], ha="left", va="top", zorder=4)

    ax_cl = ax_a.inset_axes([0.040, 0.368, 0.174, 0.226])
    dm_r = np.asarray(rsno_t0["dm_nrmse"], dtype=np.float64)
    t_r = np.arange(len(dm_r)) * 0.5
    dm_b = np.asarray(bsgs_p1["per_traj"][0]["dm_nrmse"], dtype=np.float64)
    t_b = np.arange(len(dm_b)) * 0.5
    ax_cl.axhline(0.40, color="#7A8B9A", ls="--", lw=0.60)
    ax_cl.plot(t_r, dm_r, color=PAL["blue"], lw=1.25, label="RSNO ($L_{\\mathrm{rem}}=6$)")
    ax_cl.plot(t_b, dm_b, color=PAL["orange"], lw=1.20, label="BSGS ($L_{\\mathrm{rem}}=11$)")
    ax_cl.text(39.0, 0.45, "$\\tau=0.4$", fontsize=4.3, ha="right", color=PAL["muted"])
    ax_cl.set_xlim(0, 40)
    ax_cl.set_ylim(0, 1.22)
    ax_cl.set_xticks([0, 10, 20, 30, 40])
    ax_cl.set_yticks([0.0, 0.5, 1.0])
    ax_cl.tick_params(labelsize=4.4, length=1.8, width=0.55, pad=1.2)
    ax_cl.set_xlabel("KS time $t$", fontsize=4.8, labelpad=1.2, color=PAL["ink"])
    ax_cl.set_ylabel("NRMSE", fontsize=4.8, labelpad=1.2, color=PAL["ink"])
    ax_cl.legend(loc="upper left", bbox_to_anchor=(0.02, 1.02), fontsize=4.3, handlelength=1.1, labelspacing=0.15)
    for sp in ("top", "right", "bottom", "left"):
        ax_cl.spines[sp].set_color("#8FA4B8")
        ax_cl.spines[sp].set_linewidth(0.60)
    ax_cl.grid(True, color="#E8EEF3", lw=0.45)
    ax_cl.set_facecolor("white")

    arrow(ax_a, 0.115, 0.265, 0.115, 0.185, color=PAL["slate"], lw=0.95)

    # Bottom Client decrypt card
    rbox(ax_a, 0.004, 0.015, 0.222, 0.165, fc=PAL["card_ice"], ec=PAL["slate"], lw=0.72, r=0.010, zorder=2)
    ax_a.text(0.013, 0.158, "Client", fontsize=5.8, fontweight="bold", color=PAL["ink"], ha="left", va="top", zorder=4)
    ax_a.text(0.013, 0.070, "$u(x,T)$", fontsize=5.6, color=PAL["ink"], ha="left", va="center", zorder=4)
    uTn = uT / (np.max(np.abs(uT)) + 1e-12)
    ax_a.plot(0.056 + 0.036 * xu, 0.072 + 0.032 * uTn, color=PAL["blue"], lw=0.95, zorder=5)
    arrow(ax_a, 0.095, 0.072, 0.164, 0.072, color=PAL["slate"], lw=0.80)
    ax_a.text(0.129, 0.095, "$t=35.0$", fontsize=4.65, color=PAL["ink"], ha="center", va="bottom", zorder=4)
    rbox(ax_a, 0.166, 0.038, 0.052, 0.070, fc="#D5E3EE", ec=PAL["slate"], lw=0.68, r=0.006, zorder=4)
    ax_a.text(0.182, 0.073, "Dec", fontsize=5.0, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=5)
    draw_tiny_key(ax_a, 0.207, 0.073, s=0.034, aspect=3.1, color=PAL["ink"])

    # ---------- A-MIDDLE: EXACT M=8 R_{4M} Galois Orbit Unit Circle ----------
    ax_a.text(0.376, 0.942, "$\\mathcal{R}_{4M}$ Galois orbit, $M=8$", fontsize=6.4, fontweight="bold",
              color=PAL["ink"], ha="center", va="top")

    ax_c = ax_a.inset_axes([0.254, 0.145, 0.244, 0.755])
    ax_c.set_aspect("equal")
    ax_c.set_xlim(-1.72, 1.72)
    ax_c.set_ylim(-1.42, 1.44)
    ax_c.axis("off")

    # Clean axes arrows for Re & Im
    ax_c.annotate("", xy=(1.32, 0), xytext=(-1.22, 0),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=PAL["slate"], lw=0.75), zorder=1)
    ax_c.annotate("", xy=(0, 1.32), xytext=(0, -1.22),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=PAL["slate"], lw=0.75), zorder=1)
    ax_c.text(1.30, -0.15, "Re", fontsize=5.4, color=PAL["ink"], ha="center", va="top")
    ax_c.text(0.08, 1.28, "Im", fontsize=5.4, color=PAL["ink"], ha="left", va="center")
    ax_c.add_patch(Circle((0, 0), 1.0, fill=False, edgecolor=PAL["slate"], lw=0.85, zorder=2))

    # Exact Galois orbit p_l = 5^l mod 32 for M = 8 (100% mathematically exact!)
    M8 = 8
    orbit8 = []
    for ell in range(M8):
        p_val = pow(5, ell, 4 * M8)
        if p_val < 2 * M8:
            sig, j_idx = +1, (p_val - 1) // 2
        else:
            sig, j_idx = -1, (4 * M8 - p_val - 1) // 2
        orbit8.append((ell, p_val, sig, j_idx))

    # Conjugate roots -p_l (crisp light-gray hollow dots)
    for _, p_val, _, _ in orbit8:
        ang_c = -2.0 * math.pi * p_val / (4 * M8)
        ax_c.scatter([math.cos(ang_c)], [math.sin(ang_c)], s=16, facecolors="#E5ECF2",
                     edgecolors=PAL["slate"], lw=0.65, zorder=4)

    # Exact custom radial label offsets to prevent any collision around the 32nd-root circle
    label_pos = {
        0: (1.10, 0.34, "left"),     # p0=1  (11.25 deg, j=0)
        1: (0.64, 1.05, "left"),     # p1=5  (56.25 deg, j=2)
        6: (-0.30, 1.20, "right"),   # p6=9  (101.25 deg, j=4)
        7: (-1.04, 0.68, "right"),   # p7=13 (146.25 deg, j=6)
        4: (-1.10, -0.34, "right"),  # p4=17 (191.25 deg, j=7)
        5: (-0.64, -1.10, "right"),  # p5=21 (236.25 deg, j=5)
        2: (0.30, -1.18, "left"),    # p2=25 (281.25 deg, j=3)
        3: (1.02, -0.68, "left"),    # p3=29 (326.25 deg, j=1)
    }
    for ell, p_val, sig, j_idx in orbit8:
        ang = 2.0 * math.pi * p_val / (4 * M8)
        rx, ry = math.cos(ang), math.sin(ang)
        col = PAL["blue"] if sig > 0 else PAL["teal"]
        ax_c.plot([0, rx], [0, ry], color=col, lw=0.80, alpha=0.85, zorder=2)
        ax_c.scatter([rx], [ry], s=26, color=col, edgecolors=PAL["ink"], lw=0.55, zorder=5)
        lx, ly, ha_l = label_pos[ell]
        ax_c.text(lx, ly, f"$p_{ell}={p_val}$\n($j={j_idx}$)", fontsize=4.85,
                  color=PAL["ink"], ha=ha_l, va="center", linespacing=1.05)

    ax_c.text(0.95, 0.78, "$\\sigma_\\ell=+1$", fontsize=5.2, fontweight="bold", color=PAL["blue"], ha="left")
    ax_c.text(-0.95, -0.82, "$\\sigma_\\ell=-1$", fontsize=5.2, fontweight="bold", color=PAL["teal"], ha="right")

    ax_a.text(0.376, 0.115, "$\\zeta_{4M}^{p_\\ell},\\; p_\\ell = 5^\\ell\\,\\mathrm{mod}\\,4M$\n$p_\\ell \\equiv \\sigma_\\ell(2j+1)\\;(\\mathrm{mod}\\;4M)$",
              fontsize=5.2, color=PAL["ink"], ha="center", va="top", linespacing=1.22)

    # Bijection double arrow -> Slot vector
    arrow(ax_a, 0.502, 0.495, 0.568, 0.495, color=PAL["slate"], lw=0.95,
          style="<->,head_width=0.16,head_length=0.22")
    ax_a.text(0.535, 0.528, "$\\ell \\leftrightarrow j(\\ell)$", fontsize=5.4, fontweight="bold",
              color=PAL["ink"], ha="center", va="bottom")

    # ---------- A-MIDDLE-RIGHT: Slot Vector (8 clean contiguous cells) ----------
    vx0, vw = 0.576, 0.068
    vy_top, ch = 0.805, 0.080
    ax_a.text(vx0 + vw / 2, 0.942, "Slot vector", fontsize=6.4, fontweight="bold",
              color=PAL["ink"], ha="center", va="top")

    for j in range(8):
        cy = vy_top - (j + 1) * ch
        fc_j = "#E8EFF6" if (j % 2 == 0) else "#EEF5F3"
        rect(ax_a, vx0, cy, vw, ch, fc=fc_j, ec=PAL["slate"], lw=0.72, zorder=3)
        ax_a.text(vx0 + vw / 2, cy + ch / 2, f"$u(x_{j})$", fontsize=5.3, color=PAL["ink"],
                  ha="center", va="center", zorder=4)

    # Boundary labels neatly at top-right and bottom-right of slot vector
    ax_a.text(vx0 + vw + 0.008, vy_top - 0.010, "$x=0$\n($\\partial_x u=0$)", fontsize=4.65,
              color=PAL["ink"], ha="left", va="top", linespacing=1.12)
    ax_a.text(vx0 + vw + 0.008, vy_top - 8 * ch + 0.008, "$x=L$\n($\\partial_x u=0$)", fontsize=4.65,
              color=PAL["ink"], ha="left", va="bottom", linespacing=1.12)
    ax_a.text(vx0 + vw / 2, vy_top - 8 * ch - 0.025, "Cell-centered grid\n$x_j = \\frac{L}{M}(j+\\frac{1}{2})$",
              fontsize=4.9, color=PAL["muted"], ha="center", va="top", linespacing=1.18)

    # ---------- A-RIGHT: HalfDec + tau_{-1} with crisp orthogonal stepped elbow arrows ----------
    arrow(ax_a, vx0 + vw + 0.006, 0.495, 0.684, 0.495, color=PAL["slate"], lw=0.90)
    rbox(ax_a, 0.686, 0.432, 0.056, 0.126, fc="#F4F7FA", ec=PAL["slate"], lw=0.75, r=0.006, zorder=4)
    ax_a.text(0.714, 0.495, "HalfDec\n$+\\,\\tau_{-1}$", fontsize=5.1, fontweight="bold",
              color=PAL["ink"], ha="center", va="center", linespacing=1.15, zorder=5)

    # Stepped orthogonal elbow branches to Even (top) and Odd (bottom) waves!
    ex_mid = 0.764
    ax_a.plot([0.742, ex_mid], [0.495, 0.495], color=PAL["slate"], lw=0.88, zorder=5)
    ax_a.plot([ex_mid, ex_mid], [0.275, 0.695], color=PAL["slate"], lw=0.88, zorder=5)
    arrow(ax_a, ex_mid, 0.695, 0.788, 0.695, color=PAL["slate"], lw=0.88)
    arrow(ax_a, ex_mid, 0.275, 0.788, 0.275, color=PAL["slate"], lw=0.88)

    # Open-air frameless Even / Odd waves
    ax_a.text(0.890, 0.942, "Even / odd synthesis", fontsize=6.4, fontweight="bold",
              color=PAL["ink"], ha="center", va="top")

    # Even cosine wave (frameless baseline + soft fill)
    wx0, ww = 0.794, 0.194
    wy_ev, wy_od, wamp = 0.695, 0.275, 0.072
    ax_a.plot([wx0 - 0.005, wx0 + ww + 0.005], [wy_ev, wy_ev], color="#8FA4B8", lw=0.65, zorder=2)
    ax_a.fill_between(wx0 + ww * x_grid, wy_ev, wy_ev + wamp * u_ev, color=PAL["blue"], alpha=0.14, zorder=2)
    ax_a.plot(wx0 + ww * x_grid, wy_ev + wamp * u_ev, color=PAL["blue"], lw=1.30, zorder=4)
    ax_a.text(wx0 + ww / 2, wy_ev + wamp + 0.025,
              "$\\mathbf{Even\\;synthesis:}$ $u_{\\mathrm{even}} = w + \\bar{w}$",
              fontsize=5.2, color=PAL["ink"], ha="center", va="bottom")
    ax_a.text(wx0 + ww / 2, wy_ev - wamp - 0.025, "DCT-II ($\\partial_x u|_{0,L}=0$)",
              fontsize=5.0, color=PAL["muted"], ha="center", va="top")

    # Odd sine wave (frameless baseline + soft fill)
    ax_a.plot([wx0 - 0.005, wx0 + ww + 0.005], [wy_od, wy_od], color="#8FA4B8", lw=0.65, zorder=2)
    ax_a.fill_between(wx0 + ww * x_grid, wy_od, wy_od + wamp * u_od, color=PAL["teal"], alpha=0.14, zorder=2)
    ax_a.plot(wx0 + ww * x_grid, wy_od + wamp * u_od, color=PAL["teal"], lw=1.30, zorder=4)
    ax_a.text(wx0 + ww / 2, wy_od + wamp + 0.025,
              "$\\mathbf{Odd\\;synthesis:}$ $u_{\\mathrm{odd}} = (-i\\sigma)(w - \\bar{w})$",
              fontsize=5.2, color=PAL["ink"], ha="center", va="bottom")
    ax_a.text(wx0 + ww / 2, wy_od - wamp - 0.025, "DST-III ($\\propto \\partial_x u$)",
              fontsize=5.0, color=PAL["muted"], ha="center", va="top")

    # ==========================================================================
    # PANEL B: RSNO Fused Operator vs. Separated BSGS + Exact Proportional RNS Towers
    # ==========================================================================
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.axis("off")

    ax_b.text(0.003, 1.075, "b", fontsize=10.5, fontweight="bold", color=PAL["ink"], va="top", ha="left")
    ax_b.text(0.032, 1.066, "RSNO Fused Operator vs. Conventional Separated BSGS",
              fontsize=7.6, fontweight="bold", color=PAL["ink"], va="top", ha="left")

    # Soft tinted borderless lanes
    rbox(ax_b, 0.004, 0.455, 0.728, 0.500, fc=PAL["band_cream"], ec="none", lw=0, r=0.012, zorder=0)
    rbox(ax_b, 0.004, 0.010, 0.728, 0.405, fc=PAL["band_ice"], ec="none", lw=0, r=0.012, zorder=0)

    # ---------- B-TOP: RSNO Fused Lane ----------
    ax_b.text(0.016, 0.930, "RSNO fused ($L_{\\mathrm{rem}} = 6$, 0 extra keys)",
              fontsize=5.7, fontweight="bold", color=PAL["ink"], ha="left", va="top")

    y1c = 0.655
    # Inline real KS input wave u(x)
    ax_b.plot(0.018 + 0.056 * xu, y1c + 0.068 * u0n, color=PAL["blue"], lw=1.05, zorder=4)
    ax_b.text(0.046, y1c + 0.098, "$u(x)$", fontsize=5.1, color=PAL["ink"], ha="center", va="bottom")
    arrow(ax_b, 0.078, y1c, 0.108, y1c, color=PAL["slate"], lw=0.85)

    # HalfEnc (CtS) with crisp radix-2 FFT butterfly
    rbox(ax_b, 0.110, y1c - 0.115, 0.104, 0.230, fc="#EBF1F6", ec=PAL["slate"], lw=0.75, r=0.006, zorder=2)
    draw_radix2_butterfly(ax_b, 0.110, y1c - 0.115, 0.104, 0.230, n=8, color=PAL["blue"], inverse=False, lw=0.40)
    ax_b.text(0.162, y1c + 0.130, "HalfEnc (CtS)", fontsize=5.1, fontweight="bold", color=PAL["ink"], ha="center", va="bottom")

    arrow(ax_b, 0.216, y1c, 0.242, y1c, color=PAL["slate"], lw=0.85)

    # Horizontal compact slot bar [m_0 | ... | m_{M-1}]
    rect(ax_b, 0.244, y1c - 0.046, 0.094, 0.092, fc="white", ec=PAL["slate"], lw=0.72, zorder=3)
    ax_b.text(0.291, y1c, "$m_0 \\mid \\cdots \\mid m_{M-1}$", fontsize=4.65, color=PAL["ink"], ha="center", va="center", zorder=4)

    arrow(ax_b, 0.340, y1c, 0.362, y1c, color=PAL["slate"], lw=0.85)

    # Elementwise multiplication node \odot with real KS spectrum stub R_k above
    cx_m = 0.376
    ax_b.scatter([cx_m], [y1c], s=90, facecolors="white", edgecolors=PAL["slate"], lw=0.85, zorder=5)
    ax_b.text(cx_m, y1c, "$\\odot$", fontsize=7.0, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=6)

    # Real mini spectrum bars R_k above \odot
    ks_b = np.abs(m_dct[1:8])
    ks_b /= ks_b.max() + 1e-12
    bar_cols = [PAL["blue"], PAL["blue"], PAL["orange"], PAL["slate"], PAL["blue"], PAL["orange"], PAL["slate"]]
    for bi, (bv, bc) in enumerate(zip(ks_b, bar_cols)):
        bx = cx_m - 0.020 + bi * 0.0056
        ax_b.plot([bx, bx], [y1c + 0.120, y1c + 0.120 + 0.095 * bv], color=bc, lw=1.55, solid_capstyle="butt", zorder=5)
    ax_b.plot([cx_m - 0.024, cx_m + 0.018], [y1c + 0.120, y1c + 0.120], color=PAL["slate"], lw=0.60, zorder=4)
    ax_b.text(cx_m - 0.028, y1c + 0.168, "$R_k$", fontsize=5.1, fontweight="bold", color=PAL["ink"], ha="right", va="center")
    arrow(ax_b, cx_m, y1c + 0.118, cx_m, y1c + 0.044, color=PAL["slate"], lw=0.72)

    arrow(ax_b, cx_m + 0.015, y1c, 0.414, y1c, color=PAL["slate"], lw=0.85)

    # Folded HalfDec + tau_{-1} with inverse radix-2 butterfly
    rbox(ax_b, 0.416, y1c - 0.115, 0.104, 0.230, fc="#EBF1F6", ec=PAL["slate"], lw=0.75, r=0.006, zorder=2)
    draw_radix2_butterfly(ax_b, 0.416, y1c - 0.115, 0.104, 0.230, n=8, color=PAL["teal"], inverse=True, lw=0.40)
    ax_b.text(0.474, y1c + 0.130, "Folded HalfDec $+\\tau_{-1}$", fontsize=4.85, fontweight="bold",
              color=PAL["ink"], ha="center", va="bottom")

    # Dual even/odd channels -> Parity Poly -> u_{t+1}
    arrow(ax_b, 0.520, y1c + 0.040, 0.556, y1c + 0.040, color=PAL["blue"], lw=0.80)
    arrow(ax_b, 0.520, y1c - 0.040, 0.556, y1c - 0.040, color=PAL["teal"], lw=0.80)
    ax_b.text(0.538, y1c + 0.056, "$u_{\\mathrm{e}}$", fontsize=4.5, color=PAL["blue"], ha="center", va="bottom")
    ax_b.text(0.538, y1c - 0.056, "$u_{\\mathrm{o}}$", fontsize=4.5, color=PAL["teal"], ha="center", va="top")

    rbox(ax_b, 0.558, y1c - 0.095, 0.108, 0.190, fc="#E3EDF5", ec=PAL["slate"], lw=0.75, r=0.008, zorder=3)
    ax_b.text(0.612, y1c + 0.032, "Parity Poly", fontsize=5.15, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=4)
    ax_b.text(0.612, y1c - 0.038, "(4 poly + 1 ref.)", fontsize=4.4, color=PAL["muted"], ha="center", va="center", zorder=4)

    arrow(ax_b, 0.668, y1c, 0.696, y1c, color=PAL["slate"], lw=0.85)
    ax_b.text(0.700, y1c, "$u_{t+1}$", fontsize=5.2, fontweight="bold", color=PAL["ink"], ha="left", va="center")

    # ---------- B-BOTTOM: Separated BSGS Lane ----------
    ax_b.text(0.016, 0.392, "Separated BSGS ($P = 1$, $L_{\\mathrm{rem}} = 11$, 30 extra keys, 9.5 GiB cache)",
              fontsize=5.55, fontweight="bold", color=PAL["ink"], ha="left", va="top")

    y2c = 0.185
    ax_b.plot(0.018 + 0.056 * xu, y2c + 0.062 * u0n, color=PAL["blue"], lw=1.05, zorder=4)
    ax_b.text(0.046, y2c + 0.090, "$u(x)$", fontsize=5.1, color=PAL["ink"], ha="center", va="bottom")
    arrow(ax_b, 0.078, y2c, 0.110, y2c, color=PAL["slate"], lw=0.85)
    ax_b.text(0.094, y2c + 0.024, "CT", fontsize=4.5, color=PAL["muted"], ha="center", va="bottom")

    # Full Boot
    rbox(ax_b, 0.112, y2c - 0.085, 0.104, 0.170, fc="#DEEAF4", ec=PAL["slate"], lw=0.75, r=0.008, zorder=3)
    ax_b.text(0.164, y2c + 0.025, "Full Boot", fontsize=5.15, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=4)
    ax_b.text(0.164, y2c - 0.036, "(CtS $\\to$ StC)", fontsize=4.4, color=PAL["muted"], ha="center", va="center", zorder=4)
    arrow(ax_b, 0.218, y2c, 0.254, y2c, color=PAL["slate"], lw=0.85)

    # Layer 1 BSGS & Layer 2 BSGS (crisp multi-diagonal matrix squares)
    def draw_bsgs_block(x0, label):
        rbox(ax_b, x0, y2c - 0.105, 0.092, 0.210, fc="white", ec=PAL["slate"], lw=0.75, r=0.006, zorder=3)
        # Inner banded diagonal matrix square
        mx, my, mw, mh = x0 + 0.012, y2c - 0.088, 0.068, 0.176
        rect(ax_b, mx, my, mw, mh, fc="#F7F9FB", ec="#8FA4B8", lw=0.55, zorder=4)
        for off in (-0.32, -0.18, -0.06, 0.0, 0.06, 0.18, 0.32):
            xs_d = [mx + mw * max(0.0, off), mx + mw * min(1.0, 1.0 + off)]
            ys_d = [my + mh * (1.0 - max(0.0, -off)), my + mh * (1.0 - min(1.0, 1.0 - off))]
            ax_b.plot(xs_d, ys_d, color=PAL["slate"] if abs(off) > 0.1 else PAL["blue_dark"],
                      lw=0.75 if off == 0 else 0.55, zorder=5)
        ax_b.text(x0 + 0.046, y2c + 0.118, label, fontsize=5.0, fontweight="bold", color=PAL["ink"], ha="center", va="bottom")
        ax_b.text(x0 + 0.046, y2c - 0.122, "+ 4 poly, 5 lvls", fontsize=4.45, color=PAL["muted"], ha="center", va="top")

    draw_bsgs_block(0.256, "Layer 1 BSGS")
    arrow(ax_b, 0.350, y2c, 0.398, y2c, color=PAL["slate"], lw=0.85)
    draw_bsgs_block(0.400, "Layer 2 BSGS")
    arrow(ax_b, 0.494, y2c, 0.542, y2c, color=PAL["slate"], lw=0.85)

    # Refresh box
    rbox(ax_b, 0.544, y2c - 0.085, 0.104, 0.170, fc="#DEEAF4", ec=PAL["slate"], lw=0.75, r=0.008, zorder=3)
    ax_b.text(0.596, y2c + 0.025, "Refresh", fontsize=5.15, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=4)
    ax_b.text(0.596, y2c - 0.036, "($L_{\\mathrm{rem}}=11$)", fontsize=4.5, color=PAL["muted"], ha="center", va="center", zorder=4)

    # ---------- B-RIGHT: Exact Proportional RNS Towers (1,711 b vs 1,741 b <= 1,747 b) ----------
    ax_b.text(0.862, 0.945, "RNS towers ($\\leq 1{,}747$ b)", fontsize=5.65, fontweight="bold",
              color=PAL["ink"], ha="center", va="top")
    t_bot, t_maxh = 0.135, 0.680
    max_bits = 1747.0
    # Red dashed ceiling line at 1,747 bits
    ax_b.plot([0.752, 0.916], [t_bot + t_maxh, t_bot + t_maxh], color=PAL["red_line"], ls="--", lw=0.85, zorder=5)
    ax_b.text(0.834, t_bot + t_maxh + 0.018, "1,747 bits max", fontsize=4.85, fontweight="bold",
              color=PAL["red_line"], ha="center", va="bottom")

    # RSNO exact stack: 27 Q primes (51 + 26*50 = 1351 b) + 6 P primes (360 b) = 1711 b
    x_tr, w_tr = 0.766, 0.052
    y_cur = t_bot
    for idx_q, bp in enumerate([51.0] + [50.0] * 26):
        dh = (bp / max_bits) * t_maxh
        fc_q = "#D7E5F0" if idx_q % 2 == 0 else "#C4D8E8"
        rect(ax_b, x_tr, y_cur, w_tr, dh, fc=fc_q, ec=PAL["slate"], lw=0.35, zorder=3)
        y_cur += dh
    for _ in range(6):
        dh = (60.0 / max_bits) * t_maxh
        rect(ax_b, x_tr, y_cur, w_tr, dh, fc=PAL["p_slate"], ec=PAL["slate"], lw=0.35, zorder=3)
        y_cur += dh
    ax_b.text(x_tr + w_tr / 2, t_bot - 0.024, "RSNO\n50 b", fontsize=4.8, fontweight="bold",
              color=PAL["blue_dark"], ha="center", va="top", linespacing=1.12)

    # BSGS exact stack: 32 Q primes (48 + 31*43 = 1381 b) + 6 P primes (360 b) = 1741 b
    x_tb = 0.844
    y_cur = t_bot
    for idx_q, bp in enumerate([48.0] + [43.0] * 31):
        dh = (bp / max_bits) * t_maxh
        fc_q = "#F9E2D2" if idx_q % 2 == 0 else "#F2CEB5"
        rect(ax_b, x_tb, y_cur, w_tr, dh, fc=fc_q, ec=PAL["slate"], lw=0.35, zorder=3)
        y_cur += dh
    y_q_top = y_cur
    for _ in range(6):
        dh = (60.0 / max_bits) * t_maxh
        rect(ax_b, x_tb, y_cur, w_tr, dh, fc=PAL["p_slate"], ec=PAL["slate"], lw=0.35, zorder=3)
        y_cur += dh
    y_p_top = y_cur
    ax_b.text(x_tb + w_tr / 2, t_bot - 0.024, "BSGS\n43 b", fontsize=4.8, fontweight="bold",
              color=PAL["orange"], ha="center", va="top", linespacing=1.12)

    # Right-side clean brackets for P and Q
    bx = x_tb + w_tr + 0.008
    ax_b.plot([bx, bx + 0.008, bx + 0.008, bx], [y_q_top + 0.006, y_q_top + 0.006, y_p_top - 0.004, y_p_top - 0.004],
              color=PAL["slate"], lw=0.65)
    ax_b.text(bx + 0.014, (y_q_top + y_p_top) / 2, "$\\mathbf{P}$\naux.\nprimes", fontsize=4.4,
              color=PAL["ink"], ha="left", va="center", linespacing=1.08)
    ax_b.plot([bx, bx + 0.008, bx + 0.008, bx], [t_bot + 0.004, t_bot + 0.004, y_q_top - 0.006, y_q_top - 0.006],
              color=PAL["slate"], lw=0.65)
    ax_b.text(bx + 0.014, (t_bot + y_q_top) / 2, "$\\mathbf{Q}$\nmodulus\nprimes", fontsize=4.4,
              color=PAL["ink"], ha="left", va="center", linespacing=1.08)

    # ==========================================================================
    # PANEL C: 128-bit Depth-Precision Trade-off (Exact OpenFHE Measured Data)
    # ==========================================================================
    ax_c = fig.add_subplot(gs[1, 1])
    ab = rj("gate1/ablation/ablation_summary.json")["scaling_ablation_uniform_ternary"]
    bf = rj("gate1/butterfly_boot.json")
    p2 = rj("gate1/bsgs_p2_boot.json")
    rems = [6, 10, 11, 15, 20]
    precs = [
        ab["rsno_rem6_s50_f51"]["FLEXIBLEAUTO"]["boot_prec_bits"],
        ab["bsgs_rem10_s44_f47"]["FLEXIBLEAUTO"]["boot_prec_bits"],
        ab["bsgs_rem11_s43_f48"]["FLEXIBLEAUTO"]["boot_prec_bits"],
        bf["boot_prec_bits"],
        p2["boot_prec_bits"],
    ]
    dot_cols = [PAL["blue"], PAL["amber"], PAL["orange"], PAL["amber"], "#966B47"]
    tag_fcs = [PAL["blue_soft"], "#FDF1DF", PAL["orange_soft"], "#FDF1DF", "#F2EAE2"]
    tag_ecs = [PAL["blue"], PAL["amber"], PAL["orange"], PAL["amber"], "#966B47"]
    deltas = ["$\\Delta=2^{50}$", "$\\Delta=2^{44}$", "$\\Delta=2^{43}$", "$\\Delta=2^{34}$", "$\\Delta=2^{32}$"]
    tag_pos = [
        (7.2, 8.8),
        (11.3, 3.6),
        (12.2, -1.6),
        (16.0, -4.4),
        (17.2, -7.1),
    ]

    ax_c.axhspan(-12.2, 0, color=PAL["red_bg"], alpha=0.80, zorder=0)
    ax_c.axhline(0, color=PAL["slate"], ls="--", lw=0.75, zorder=1)
    ax_c.plot(rems, precs, "-", color=PAL["ink"], lw=1.30, zorder=2)
    for r, pr, dc, tfc, tec, dl, (tx, ty) in zip(rems, precs, dot_cols, tag_fcs, tag_ecs, deltas, tag_pos):
        ax_c.scatter([r], [pr], color=dc, s=36, zorder=4, edgecolors=PAL["ink"], lw=0.55)
        ax_c.text(tx, ty, dl, fontsize=5.3, color=PAL["ink"], fontweight="bold", ha="left", va="center",
                  zorder=5, bbox=dict(boxstyle="round,pad=0.18", fc=tfc, ec=tec, lw=0.55))

    ax_c.text(5.4, -9.8, "Sine-approx. breakdown\n($<0$ bits, $\\Delta\\leq 2^{43}$)",
              fontsize=5.15, color="#8C2D2D", ha="left", va="center", linespacing=1.18)
    ax_c.set_xlabel("Remaining circuit depth $L_{\\mathrm{rem}}$", color=PAL["ink"])
    ax_c.set_ylabel("Bootstrap precision (bits)", color=PAL["ink"])
    ax_c.set_xticks([6, 8, 10, 12, 14, 16, 18, 20])
    ax_c.set_xlim(5.0, 21.3)
    ax_c.set_ylim(-11.6, 11.4)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.spines["left"].set_color(PAL["slate"])
    ax_c.spines["bottom"].set_color(PAL["slate"])
    ax_c.grid(True, axis="both", color=PAL["grid"], lw=0.50, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.text(-0.22, 1.075, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold",
              color=PAL["ink"], va="top", ha="left")
    ax_c.text(-0.12, 1.066, "128-bit Depth–Precision Trade-off ($N = 2^{16}$)",
              transform=ax_c.transAxes, fontsize=7.2, fontweight="bold", color=PAL["ink"], va="top", ha="left")

    save_fig(fig, "edfig4_components")


if __name__ == "__main__":
    main()
