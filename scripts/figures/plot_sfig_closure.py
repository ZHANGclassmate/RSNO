#!/usr/bin/env python3
"""Generate Supplementary Figure 1: Two-layer OpenFHE numerical check using folded-slot decoding."""

import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)

PAL = {
    "rsno": "#0072B2",
    "teal": "#009E73",
    "sky": "#56B4E9",
    "grid": "#E5E8EC",
    "bg_box": "#F7F9FB",
}


def setup_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 7.5,
        "axes.titlesize": 8.2,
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


def parse_gate0_probe():
    for rel in (("gate0", "probe_paths.log"), ("build", "gate0", "probe_paths.log")):
        p = os.path.join(ROOT, *rel)
        if os.path.exists(p):
            txt = open(p, "r", encoding="utf-8").read()
            break
    else:
        raise FileNotFoundError("Missing gate0/probe_paths.log (extract rsno-data-and-logs.zip first).")
    rows = []
    cur_path, cur_case = None, None
    for line in txt.splitlines():
        if "PROBE 1:" in line:
            cur_path = "Path 1"
        elif "PROBE 2:" in line:
            cur_path = "Path 2"
        elif "Test Case:" in line:
            cur_case = line.split("Test Case:")[1].strip()
        elif "[Layer " in line and "EvenErr=" in line:
            m = re.search(
                r"\[Layer (\d+)\].*W_AmpErr=([0-9.eE+-]+)\s*\|\s*EvenErr=([0-9.eE+-]+)\s*\|\s*OddErr=([0-9.eE+-]+)",
                line,
            )
            if m and cur_path and cur_case:
                rows.append((cur_path, cur_case, int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    return rows


def main():
    setup_rc()
    rows = parse_gate0_probe()
    p2_rows = [r for r in rows if r[0] == "Path 2"]
    cases = ["DC", "Cosine", "Multi"]
    labels_c = ["DC ($k=0$)", "Single mode ($k=5$)", "Multimodal ($k\\leq 24$)"]
    l1_ev, l2_ev, l2_od = [], [], []
    for c_key in cases:
        sub = [r for r in p2_rows if c_key in r[1]]
        l1_ev.append([r[4] for r in sub if r[2] == 1][0])
        l2_ev.append([r[4] for r in sub if r[2] == 2][0])
        l2_od.append([r[5] for r in sub if r[2] == 2][0])

    def fmt_sci(v):
        exp = int(np.floor(np.log10(abs(v))))
        mant = v / (10.0 ** exp)
        return f"${mant:.1f}\\!\\times\\!10^{{{exp}}}$"

    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    x = np.arange(len(cases))
    w = 0.25
    ax.bar(x - w, l1_ev, w, label="Layer 1 even (cos)", color=PAL["sky"])
    ax.bar(x, l2_ev, w, label="Layer 2 even (cos)", color=PAL["rsno"])
    ax.bar(x + w, l2_od, w, label="Layer 2 odd (sin)", color=PAL["teal"])
    for xi, a1, a2, a3 in zip(x, l1_ev, l2_ev, l2_od):
        ax.text(xi - w, a1 * 1.15, fmt_sci(a1), ha="center", va="bottom", fontsize=4.8, color="#2C7BB6")
        ax.text(xi, a2 * 1.15, fmt_sci(a2), ha="center", va="bottom", fontsize=4.8, color=PAL["rsno"], fontweight="bold")
        ax.text(xi + w, a3 * 1.15, fmt_sci(a3), ha="center", va="bottom", fontsize=4.8, color=PAL["teal"], fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(2.5e-5, 5.2e-3)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Max absolute ciphertext error")
    ax.set_title("Two-Layer OpenFHE Numerical Check (Folded-Slot Decoding)")
    ax.legend(loc="upper right", fontsize=6.0)
    ax.text(0.03, 0.94, "Folded decode: 13.05 s\nStock bootstrap: 17.02 s\nImaginary leakage $\\leq 2.8\\times 10^{-13}$",
            transform=ax.transAxes, fontsize=5.8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.25", fc=PAL["bg_box"], ec="#D0D7DE", lw=0.6))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=PAL["grid"], linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)

    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"sfig_two_layer_closure.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("[Saved] sfig_two_layer_closure.pdf/.png", flush=True)


if __name__ == "__main__":
    main()
