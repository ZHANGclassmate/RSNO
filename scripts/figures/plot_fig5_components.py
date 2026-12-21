#!/usr/bin/env python3
"""Generate programmatic components for fig5."""

import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures", "components"))
os.makedirs(OUT_DIR, exist_ok=True)

PAL = {
    "rsno": "#0072B2",
    "rsno_dark": "#004C78",
    "rsno_fill": "#EDF4FA",
    "teal": "#009E73",
    "bsgs_p1": "#D55E00",
    "bsgs_fill": "#FCF2EA",
    "bsgs_p05": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#7B3294",
    "ink": "#1A1A1A",
    "muted": "#525C65",
    "rule": "#9AA5B1",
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


def load_cohort_curve(rels, field):
    rows = [rj(r)[field] for r in rels if exists_rel(r)]
    mat = np.asarray(rows, dtype=np.float64)
    return mat.mean(axis=0), (mat.std(axis=0, ddof=1) if len(rows) > 1 else np.zeros(mat.shape[1])), len(rows)


def arrow(ax, x0, y0, x1, y1, color="#1A1A1A", lw=0.80):
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", color=color, lw=lw, shrinkA=0, shrinkB=0),
        zorder=7,
    )


def rect(ax, x, y, w, h, fc="white", ec="#1A1A1A", lw=0.70, ls="-", zorder=3):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def draw_radix2_butterfly(ax, x0, y0, w, h, n=8, color="#0072B2", lw=0.40):
    stages = int(math.log2(n))
    xs = np.linspace(x0 + 0.08 * w, x0 + 0.92 * w, stages + 1)
    ys = np.linspace(y0 + 0.12 * h, y0 + 0.88 * h, n)
    for st in range(stages):
        span = 1 << st
        xa, xb = xs[st], xs[st + 1]
        for base in range(0, n, 2 * span):
            for k in range(span):
                i1, i2 = base + k, base + k + span
                ax.plot([xa, xb], [ys[i1], ys[i1]], color="#94A3B8", lw=lw, alpha=0.55, zorder=4)
                ax.plot([xa, xb], [ys[i2], ys[i2]], color="#94A3B8", lw=lw, alpha=0.55, zorder=4)
                ax.plot([xa, xb], [ys[i1], ys[i2]], color=color, lw=lw + 0.08, alpha=0.85, zorder=5)
                ax.plot([xa, xb], [ys[i2], ys[i1]], color=color, lw=lw + 0.08, alpha=0.85, zorder=5)
    for xv in xs:
        ax.scatter(np.full(n, xv), ys, s=1.8, color=PAL["ink"], zorder=6, lw=0)


def build_bsgs_2d_spy(n_rows=8, n_cols=8):
    """Build exact 2D separable BSGS sparsity matrix (block-diagonal intra-row x-DCT
    + stride-n_cols inter-row y-DCT diagonals) for crisp high-density technical spy plot."""
    N = n_rows * n_cols
    mat = np.zeros((N, N), dtype=np.float64)
    # Intra-row x-BSGS dense blocks (each n_cols x n_cols block along main diagonal)
    for r in range(n_rows):
        s = r * n_cols
        mat[s:s + n_cols, s:s + n_cols] = 1.0
    # Stride-n_cols y-BSGS diagonals (connecting same column across all rows)
    for c in range(n_cols):
        idx = np.arange(n_rows) * n_cols + c
        for i in idx:
            for j in idx:
                if mat[i, j] == 0.0:
                    mat[i, j] = 0.55
    return mat


def main():
    setup_rc()
    g2_sum = rj("gate2/v4/gate2_v4_summary.json")["cohorts"]
    wt2d = rj("gate2/weights/rsno_2d_cardiac_v2_64x64.json")
    wave2d = np.asarray(wt2d["verification"]["true_phys"][0][10][0], dtype=np.float64)

    # Genuine 10x64 vertical DCT-II projection matrix D^{(y)}
    j_y = np.arange(64, dtype=np.float64)[None, :]
    k_y = np.arange(10, dtype=np.float64)[:, None]
    D_y = np.cos(np.pi * (2.0 * j_y + 1.0) * k_y / 128.0)

    # Genuine 2D BSGS block-diagonal + stride-M sparsity pattern (64x64 exact structural view)
    spy_mat = build_bsgs_2d_spy(n_rows=8, n_cols=8)

    fig = plt.figure(figsize=(8.25, 5.45))
    gs = GridSpec(2, 3, figure=fig, top=0.96, bottom=0.08, left=0.07, right=0.98,
                  height_ratios=[0.74, 1.0], width_ratios=[1.08, 1.08, 1.24],
                  hspace=0.36, wspace=0.44)

    # ==========================================================================
    # PANEL A: Technical Vector Schematic of 2D Packing (NO rounded UI cards!)
    # ==========================================================================
    ax_p = fig.add_subplot(gs[0, :])
    ax_p.set_xlim(0.0, 1.0)
    ax_p.set_ylim(0.0, 1.0)
    ax_p.axis("off")
    ax_p.text(-0.045, 1.07, "a", transform=ax_p.transAxes, fontsize=10.5, fontweight="bold", va="top")

    # Engineering dash-dot vertical separator
    ax_p.plot([0.502, 0.502], [0.03, 0.96], color=PAL["ink"], ls="-.", lw=0.65, zorder=1)

    # ---------- LEFT: Row-packed RSNO-2D ----------
    ax_p.text(0.004, 0.965, "Row-packed RSNO-2D", fontsize=6.4, fontweight="bold",
              color=PAL["rsno_dark"], ha="left", va="top")
    ax_p.text(0.484, 0.965, "$8.1\\text{–}8.9$ GiB RSS · 443.5 MiB · 0 extra keys",
              fontsize=5.0, color=PAL["muted"], ha="right", va="top")

    # 1. Real 64x64 wavefront sliced by 16 fine horizontal row lines
    ax_w1 = ax_p.inset_axes([0.004, 0.25, 0.086, 0.56])
    ax_w1.imshow(wave2d, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    for ry in np.linspace(2, 61, 16):
        ax_w1.axhline(ry, color="white", lw=0.35, alpha=0.80)
    ax_w1.set_xticks([])
    ax_w1.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_w1.spines[sp].set_color(PAL["ink"])
        ax_w1.spines[sp].set_linewidth(0.70)
    ax_p.text(0.047, 0.205, "$64\\times 64$\n64 row CTs", fontsize=4.85, color=PAL["ink"],
              ha="center", va="top", linespacing=1.12)

    arrow(ax_p, 0.094, 0.53, 0.120, 0.53)

    # 2. Real 10x64 vertical DCT projection matrix D^{(y)}
    ax_dy = ax_p.inset_axes([0.123, 0.36, 0.072, 0.34])
    ax_dy.imshow(D_y, aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax_dy.set_xticks([])
    ax_dy.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_dy.spines[sp].set_color(PAL["ink"])
        ax_dy.spines[sp].set_linewidth(0.68)
    ax_p.text(0.159, 0.725, "$D^{(y)}$", fontsize=5.3, fontweight="bold", color=PAL["ink"], ha="center", va="bottom")
    ax_p.text(0.159, 0.325, "$10\\times 64$", fontsize=4.65, color=PAL["muted"], ha="center", va="top")

    arrow(ax_p, 0.198, 0.53, 0.222, 0.53)

    # 3. Explicit 10-mode vector slot stack + Radix-2 Butterfly fused x-spectral block
    # 10 thin contiguous horizontal rows
    sx0, sw0 = 0.224, 0.036
    sy0, sh0 = 0.28, 0.50
    for k in range(10):
        rect(ax_p, sx0, sy0 + k * (sh0 / 10.0), sw0, sh0 / 10.0,
             fc=PAL["rsno_fill"] if k % 2 == 0 else "white", ec=PAL["ink"], lw=0.45, zorder=3)
    ax_p.text(sx0 + sw0 / 2, 0.230, "$r_y=10$\nmodes", fontsize=4.65, color=PAL["ink"],
              ha="center", va="top", linespacing=1.12)

    arrow(ax_p, sx0 + sw0 + 0.002, 0.53, 0.278, 0.53)

    # Fused x-spectral butterfly box (0-radius)
    bx0, bw0 = 0.280, 0.088
    rect(ax_p, bx0, 0.28, bw0, 0.50, fc=PAL["rsno_fill"], ec=PAL["ink"], lw=0.72, zorder=2)
    draw_radix2_butterfly(ax_p, bx0, 0.28, bw0, 0.50, n=8, color=PAL["rsno"], lw=0.40)
    ax_p.text(bx0 + bw0 / 2, 0.805, "HalfEnc/$R_k$/Dec", fontsize=4.8, fontweight="bold",
              color=PAL["rsno_dark"], ha="center", va="bottom")
    ax_p.text(bx0 + bw0 / 2, 0.230, "$x$-DCT/DST\n(0 keys)", fontsize=4.65, color=PAL["muted"],
              ha="center", va="top", linespacing=1.12)

    arrow(ax_p, bx0 + bw0 + 0.002, 0.53, 0.394, 0.53)
    ax_p.text(0.382, 0.600, "$D^{(y)\\top}$", fontsize=4.4, color=PAL["ink"], ha="center", va="bottom")

    # 4. Explicit stack of 12 thin independent Row MLP blocks (dashed vertical parallel bracket)
    mx0, mw0 = 0.397, 0.068
    my0, mh0 = 0.25, 0.56
    n_show = 8
    gap_r = mh0 / n_show
    for r_i in range(n_show):
        ry_i = my0 + r_i * gap_r + 0.010
        rect(ax_p, mx0, ry_i, mw0, gap_r - 0.018, fc="white", ec=PAL["ink"], lw=0.55, zorder=3)
    ax_p.text(mx0 + mw0 / 2, 0.832, "MLP ($\\times 64$)", fontsize=5.0, fontweight="bold",
              color=PAL["ink"], ha="center", va="bottom")
    ax_p.text(mx0 + mw0 / 2, 0.205, "54% step time\n(row-parallel)", fontsize=4.6, color=PAL["muted"],
              ha="center", va="top", linespacing=1.12)
    # Clean technical bracket on right of row MLPs
    ax_p.plot([mx0 + mw0 + 0.006, mx0 + mw0 + 0.014, mx0 + mw0 + 0.014, mx0 + mw0 + 0.006],
              [my0 + 0.01, my0 + 0.01, my0 + mh0 - 0.01, my0 + mh0 - 0.01],
              color=PAL["rsno"], lw=0.68, ls="--")

    # ---------- RIGHT: Dense BSGS-2D-4096 (with GENUINE BSGS sparse-diagonal spy matrix!) ----------
    ax_p.text(0.518, 0.965, "Dense BSGS-2D-4096", fontsize=6.4, fontweight="bold",
              color=PAL["bsgs_p1"], ha="left", va="top")
    ax_p.text(0.996, 0.965, "$23.2\\text{–}33.6$ GiB RSS · 4.9–14.2 GiB · 36 keys",
              fontsize=5.0, color=PAL["muted"], ha="right", va="top")

    # 1. Real 64x64 wavefront with dense raster-scan path
    ax_w2 = ax_p.inset_axes([0.518, 0.25, 0.086, 0.56])
    ax_w2.imshow(wave2d, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0)
    rx_p, ry_p = [], []
    for k_row, yv in enumerate(np.linspace(57, 7, 6)):
        if k_row % 2 == 0:
            rx_p.extend([5, 58])
        else:
            rx_p.extend([58, 5])
        ry_p.extend([yv, yv])
    ax_w2.plot(rx_p, ry_p, color="white", lw=0.65, alpha=0.88)
    ax_w2.set_xticks([])
    ax_w2.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_w2.spines[sp].set_color(PAL["ink"])
        ax_w2.spines[sp].set_linewidth(0.70)
    ax_p.text(0.561, 0.205, "$C=2$ dense\n4,096 slots", fontsize=4.85, color=PAL["ink"],
              ha="center", va="top", linespacing=1.12)

    arrow(ax_p, 0.608, 0.53, 0.634, 0.53)

    # 2. Explicit vertical 4,096-slot flattened vector [v_0 | ... | v_{4095}]
    fx0, fw0 = 0.636, 0.044
    fy0, fh0 = 0.25, 0.56
    for s_i in range(10):
        rect(ax_p, fx0, fy0 + s_i * (fh0 / 10.0), fw0, fh0 / 10.0,
             fc=PAL["bsgs_fill"] if s_i % 2 == 0 else "white", ec=PAL["ink"], lw=0.45, zorder=3)
    ax_p.text(fx0 + fw0 / 2, fy0 + fh0 - 0.028, "$v_0$", fontsize=4.2, ha="center", va="center", zorder=4)
    ax_p.text(fx0 + fw0 / 2, fy0 + fh0 / 2, "$\\vdots$", fontsize=5.8, ha="center", va="center", zorder=4)
    ax_p.text(fx0 + fw0 / 2, fy0 + 0.028, "$v_{4095}$", fontsize=3.5, ha="center", va="center", zorder=4)
    ax_p.text(fx0 + fw0 / 2, 0.205, "Flatten", fontsize=4.75, color=PAL["muted"], ha="center", va="top")

    arrow(ax_p, fx0 + fw0 + 0.002, 0.53, 0.706, 0.53)

    # 3. GENUINE High-Density 2D BSGS Sparse-Diagonal Structure (spy plot!)
    ax_spy = ax_p.inset_axes([0.708, 0.25, 0.118, 0.56])
    # Render nonzero pattern in crisp burnt-orange (x-blocks) and slate (stride-M y-diagonals)
    rgba = np.ones((spy_mat.shape[0], spy_mat.shape[1], 4), dtype=np.float64)
    # x-BSGS block entries -> crisp terracotta
    mask_x = spy_mat > 0.8
    rgba[mask_x] = [0.835, 0.369, 0.0, 0.88]
    # stride-M y-BSGS entries -> crisp dark slate
    mask_y = (spy_mat > 0.2) & (spy_mat <= 0.8)
    rgba[mask_y] = [0.18, 0.24, 0.32, 0.82]
    ax_spy.imshow(rgba, interpolation="nearest", origin="upper")
    ax_spy.set_xticks([])
    ax_spy.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax_spy.spines[sp].set_color(PAL["ink"])
        ax_spy.spines[sp].set_linewidth(0.72)
    ax_p.text(0.767, 0.832, "2D BSGS sparsity", fontsize=5.0, fontweight="bold",
              color=PAL["bsgs_p1"], ha="center", va="bottom")
    ax_p.text(0.767, 0.205, "1,016 diagonals\n(stride-64 $y$ + $x$)", fontsize=4.65,
              color=PAL["muted"], ha="center", va="top", linespacing=1.12)

    arrow(ax_p, 0.830, 0.53, 0.858, 0.53)

    # 4. Single-pass SIMD MLP block (0-radius sharp black rectangle + explicit \sigma node)
    rect(ax_p, 0.860, 0.31, 0.132, 0.44, fc=PAL["bsgs_fill"], ec=PAL["ink"], lw=0.72, zorder=3)
    ax_p.text(0.926, 0.675, "SIMD MLP", fontsize=5.2, fontweight="bold", color=PAL["ink"], ha="center", va="center", zorder=4)
    # Explicit mini vector bar inside SIMD block
    for c_i in range(6):
        rect(ax_p, 0.874 + c_i * 0.0173, 0.485, 0.0173, 0.080, fc="white", ec=PAL["ink"], lw=0.45, zorder=4)
    ax_p.text(0.926, 0.405, "$\\sigma(\\cdot)$ · 3.1 s", fontsize=4.8, color=PAL["bsgs_p1"],
              fontweight="bold", ha="center", va="center", zorder=4)
    ax_p.text(0.926, 0.205, "38.7 s/step (1L)\n$L_{\\mathrm{rem}}=8/15$", fontsize=4.65,
              color=PAL["muted"], ha="center", va="top", linespacing=1.12)

    # ==========================================================================
    # PANEL B: Matched N=6 10-step ciphertext-vs-plaintext L^inf error growth
    # ==========================================================================
    ax_a = fig.add_subplot(gs[1, 0])
    steps = np.arange(1, 11)

    def mean_std_v4(cohort_key, field):
        mat = np.asarray([x[field] for x in g2_sum[cohort_key]["per_traj"]], dtype=np.float64)
        return mat.mean(axis=0), mat.std(axis=0, ddof=1)

    p0_rels = [f"gate2/v6/bsgs2d_4096_s48_f51_10st_t{t}.json" for t in range(6)]
    p0_mu, p0_sd, p0_n = load_cohort_curve(p0_rels, "step_max_err_V")

    sp_b_rels = ["gate2/v5/bsgs2d_4096_spenc_10st_t0.json"] + [f"gate2/v6/p1_bsgs2d_4096_spenc_10st_t{t}.json" for t in range(1, 6)]
    sp_r_rels = ["gate2/v5/rsno2d_spenc_10st_t0.json"] + [f"gate2/v6/p1_rsno2d_spenc_10st_t{t}.json" for t in range(1, 6)]
    spb_mu, spb_sd, spb_n = load_cohort_curve(sp_b_rels, "step_max_err_V")
    spr_mu, spr_sd, spr_n = load_cohort_curve(sp_r_rels, "step_max_err_V")

    for lbl, mu, sd, col, ls, mk in [
        ("BSGS-4096 $V$ (Unif. 48/51, $N=6$)", p0_mu, p0_sd, PAL["bsgs_p1"], "-", "D"),
        ("RSNO-2D $r$ (Unif., $N=6$)", *mean_std_v4("rsno2d_theta0_N6", "step_r_max_err"), PAL["teal"], "--", "s"),
        ("RSNO-2D $V$ (Unif., $N=6$)", *mean_std_v4("rsno2d_theta0_N6", "step_V_max_err"), PAL["rsno"], "-", "o"),
        ("BSGS Row $V$ (Unif., $N=6$)", *mean_std_v4("bsgs2d_row_N6", "step_V_max_err"), PAL["amber"], "-", "^"),
        (f"BSGS-4096 $V$ (SpEnc, $N={spb_n}$)", spb_mu, spb_sd, PAL["bsgs_p05"], ":", "v"),
        (f"RSNO-2D $V$ (SpEnc, $N={spr_n}$)", spr_mu, spr_sd, PAL["rsno_dark"], "-.", "*"),
    ]:
        ax_a.plot(steps, mu, ls=ls, marker=mk, ms=2.6, color=col, lw=1.25, label=lbl)
        if np.any(sd > 0):
            ax_a.fill_between(steps, np.maximum(mu - sd, 1e-7), mu + sd, color=col, alpha=0.11, lw=0)

    ax_a.set_ylim(4e-7, 1.0)
    ax_a.set_yscale("log")
    ax_a.set_xticks([2, 4, 6, 8, 10])
    ax_a.set_xlabel("Closed-loop step $t$")
    ax_a.set_ylabel("Ciphertext vs. plaintext $L^\\infty$ error")
    ax_a.set_title("10-Step Error Growth ($N=6$)")
    ax_a.legend(loc="center right", bbox_to_anchor=(1.0, 0.43), fontsize=5.1, handlelength=1.7, labelspacing=0.22)
    clean_ax(ax_a, "both")
    add_panel_label(ax_a, "b")

    # ==========================================================================
    # PANEL C: 16-thread EPYC phase breakdown
    # ==========================================================================
    ax_b = fig.add_subplot(gs[1, 1])
    j_th0 = rj("gate2/v3/rsno2d_epyc_1step_t0.json")["phase_times_ms"]
    j_th30 = rj("gate2/v4/rsno2d_th30_epyc_1step_t0.json")["phase_times_ms"]
    j_scar = rj("gate2/v3/rsno2d_scar_1step_t0.json")["phase_times_ms"]
    j_row = rj("gate2/v3/bsgs2d_closed_1step_t0.json")["phase_times_ms"]
    j_4k_list = [rj(r)["phase_times_ms"] for r in p0_rels]
    j_4k = {k: float(np.mean([x[k] for x in j_4k_list])) for k in j_4k_list[0].keys()}

    def phases_with_stream(st, has_encode=False):
        boot = st.get("boot_ms", st.get("halfEnc_ms", 0.0)) / 1000.0
        enc = st.get("encode_ms", 0.0) / 1000.0 if has_encode else 0.0
        spec = (
            st.get("fwdY_ms", 0.0)
            + st.get("specHalfDec_ms", 0.0)
            + st.get("bsgs_ms", 0.0)
            + st.get("xBSGS_ms", 0.0)
            + st.get("invY_ms", 0.0)
            - (st.get("encode_ms", 0.0) if (has_encode and "xBSGS_ms" in st) else 0.0)
        ) / 1000.0
        lin = st.get("rowsLin_ms", st.get("lin_ms", 0.0)) / 1000.0
        poly = st.get("rowsPoly_ms", st.get("poly_ms", 0.0)) / 1000.0
        pure_tot = st["total_ms"] / 1000.0
        stream_tot = pure_tot + enc
        return boot, spec, lin, poly, enc, pure_tot, stream_tot

    b_items = [
        ("RSNO\n$\\theta=0^\\circ$", phases_with_stream(j_th0, False)),
        ("RSNO\n$\\theta=30^\\circ$", phases_with_stream(j_th30, False)),
        ("RSNO\nScar", phases_with_stream(j_scar, False)),
        ("BSGS\nRow", phases_with_stream(j_row, True)),
        ("BSGS\n4096", phases_with_stream(j_4k, True)),
    ]
    xb = np.arange(len(b_items))
    wb = 0.56
    boots = np.array([x[1][0] for x in b_items])
    specs = np.array([x[1][1] for x in b_items])
    lins = np.array([x[1][2] for x in b_items])
    polys = np.array([x[1][3] for x in b_items])
    encs = np.array([x[1][4] for x in b_items])
    stots = np.array([x[1][6] for x in b_items])

    ax_b.bar(xb, boots, wb, color=PAL["rsno"], label="Boot / HalfEnc")
    ax_b.bar(xb, specs, wb, bottom=boots, color=PAL["teal"], label="Spectral / BSGS")
    ax_b.bar(xb, lins, wb, bottom=boots + specs, color=PAL["sky"], label="MLP linear")
    ax_b.bar(xb, polys, wb, bottom=boots + specs + lins, color=PAL["amber"], label="MLP poly")
    ax_b.bar(xb, encs, wb, bottom=boots + specs + lins + polys, color=PAL["bsgs_p1"], label="Stream encode")
    for xi, stot in zip(xb, stots):
        ax_b.text(xi, stot + 13, f"{stot:.0f} s", ha="center", va="bottom", fontsize=5.5, fontweight="bold")

    ax_b.annotate(
        "Spectral stage:\n2.28$\\times$ pure\n(2.50$\\times$ stream)",
        xy=(3.28, boots[3] + specs[3] * 0.55),
        xytext=(4.24, 320),
        fontsize=4.35, fontweight="bold", color=PAL["teal"], ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PAL["teal"], lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([x[0] for x in b_items], fontsize=5.5)
    ax_b.set_xlim(-0.55, 4.95)
    ax_b.set_ylim(0, 755)
    ax_b.set_ylabel("EPYC 16-thread step latency (s)")
    ax_b.set_title("2D Latency Breakdown (Uniform)")
    ax_b.legend(loc="upper left", ncol=2, fontsize=4.4, columnspacing=0.5)
    clean_ax(ax_b, "y")
    add_panel_label(ax_b, "c")

    # ==========================================================================
    # PANEL D: 2D memory-latency trade-off
    # ==========================================================================
    ax_c = fig.add_subplot(gs[1, 2])
    p0_stream = float(np.mean([(rj(r)["mean_step_ms"] + rj(r)["phase_times_ms"]["encode_ms"]) / 1000.0 for r in p0_rels]))
    p0_rss = float(np.mean([rj(r)["vmhwm_mb"] / 1024.0 for r in p0_rels]))

    spb_loaded = [rj(r) for r in sp_b_rels if exists_rel(r)]
    spb_stream = float(np.mean([(x["mean_step_ms"] + x["phase_times_ms"]["encode_ms"]) / 1000.0 for x in spb_loaded]))
    spb_rss = float(np.mean([x["vmhwm_mb"] / 1024.0 for x in spb_loaded]))
    spb_rerr = float(np.mean([x["step_max_err_r"][-1] for x in spb_loaded]))

    spr_loaded = [rj(r) for r in sp_r_rels if exists_rel(r)]
    spr_lat = float(np.mean([x["mean_step_ms"] / 1000.0 for x in spr_loaded]))
    spr_rss = float(np.mean([x["vmhwm_mb"] / 1024.0 for x in spr_loaded]))
    spr_rerr = float(np.mean([x["step_max_err_r"][-1] for x in spr_loaded]))

    r2l = rj("gate2/v6/p3b_rsno2d_2l_spenc_3st.json")
    b2l = rj("gate2/v6/p3b_bsgs2d_4096_2l_spenc_d6_s44_f48_3st.json")
    b2l_stream = (b2l["mean_step_ms"] + float(np.mean(b2l["enc_times_ms"]))) / 1000.0
    b2l_rss = b2l["vmhwm_mb"] / 1024.0
    r2l_lat = r2l["mean_step_ms"] / 1000.0
    r2l_rss = r2l["vmhwm_mb"] / 1024.0

    def sci_lbl(v):
        e = int(math.floor(math.log10(max(v, 1e-12))))
        m = v / (10 ** e)
        return f"${m:.1f}\\times 10^{{{e}}}$"

    pts_c = [
        ("RSNO-2D (Unif. 1L)\n8.7 GiB RSS, 0 keys", 497.25, 443.5, 8.66 * 10, PAL["rsno"], "o", (85, 2050), 4),
        ("BSGS Row (Unif. 1L)\n9.3 GiB RSS, 14 keys", 566.7, 20480.0, 9.29 * 10, PAL["amber"], "s", (265, 56000), 4),
        (f"BSGS-4096 (Unif. 48/51)\n{p0_rss:.1f} GiB RSS, NRMSE$_r$=3.69", p0_stream, 5024.0, p0_rss * 8, PAL["bsgs_p1"], "X", (26, 46000), 6),
        (f"BSGS-4096 (SpEnc 1L)\n{spb_rss:.1f} GiB RSS, $\\Delta r_\\infty$ {sci_lbl(spb_rerr)} (10-st.)", spb_stream, 5024.0, spb_rss * 10, PAL["bsgs_p05"], "D", (26, 680), 4),
        (f"RSNO-2D (SpEnc 1L)\n{spr_rss:.1f} GiB RSS, $\\Delta r_\\infty$ {sci_lbl(spr_rerr)} (10-st.)", spr_lat, 443.5, spr_rss * 10, PAL["teal"], "o", (27, 130), 5),
        (f"BSGS-4096 (SpEnc 2L)\n{b2l_rss:.1f} GiB RSS, $\\Delta r_\\infty$ $2.0\\times 10^{{-3}}$ (3-st.)", b2l_stream, 14500.0, b2l_rss * 10, PAL["purple"], "P", (155, 8400), 4),
        (f"RSNO-2D (SpEnc 2L)\n{r2l_rss:.1f} GiB RSS, $\\Delta r_\\infty$ $7.0\\times 10^{{-7}}$ (3-st.)", r2l_lat, 883.5, r2l_rss * 10, PAL["rsno_dark"], "h", (275, 3600), 4),
    ]

    for lbl, lat, cache_mb, sz, col, mk, (tx, ty), zo in pts_c:
        ax_c.scatter([lat], [cache_mb], s=sz, color=col, marker=mk, alpha=0.88, edgecolors="white", lw=0.75, zorder=zo)
        ax_c.annotate(lbl, xy=(lat, cache_mb), xytext=(tx, ty), fontsize=4.35, fontweight="bold", color=col,
                      arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=2, shrinkB=5))
    ax_c.text(0.97, 0.04, "Area $\\propto$ Peak RSS", transform=ax_c.transAxes,
              fontsize=4.9, ha="right", va="bottom", color=PAL["muted"], style="italic")
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(24, 1550)
    ax_c.set_ylim(95, 115000)
    ax_c.set_xticks([40, 100, 300, 800])
    ax_c.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax_c.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax_c.set_xlabel("EPYC 16-thread streaming latency (s, log)")
    ax_c.set_ylabel("Pre-cached NTT plaintexts (MiB, log)")
    ax_c.set_title("2D Memory-Latency Trade-off", fontsize=7.4)
    clean_ax(ax_c, "both")
    add_panel_label(ax_c, "d")

    save_fig(fig, "fig5_components")


if __name__ == "__main__":
    main()
