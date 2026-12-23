#!/usr/bin/env python3
"""Build Figure 3 for LANSA v2: Chen et al. (2023) anatomical audit & capacitive-buffering prediction."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "results/anatomy/chen2023_summary.json"
OUT_PNG = ROOT / "paper/_archive/jomission_lansa_v2/figures/fig_v2_chen2023_anatomy_audit.png"


def check_text_overlaps(fig: plt.Figure) -> int:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bboxes = []
    for ax in fig.axes:
        for txt in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if txt.get_visible() and txt.get_text().strip():
                bboxes.append(txt.get_window_extent(renderer))
    overlaps = 0
    for i in range(len(bboxes)):
        for j in range(i + 1, len(bboxes)):
            if bboxes[i].overlaps(bboxes[j]):
                overlaps += 1
    return overlaps


def main() -> int:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    mmc5 = data["target_areas_mmc5"]
    portal = data["target_areas_portal_f001"]["areas"]

    areas = ["V1", "V2", "V4", "MT", "TEO", "LIPd", "8Ad", "46d", "F1"]
    pv_pct = [100.0 * mmc5[a]["neuronal_composition"]["PV"] for a in areas]
    sst_pct = [100.0 * mmc5[a]["neuronal_composition"]["SST"] for a in areas]
    vip_pct = [100.0 * mmc5[a]["neuronal_composition"]["VIP_total"] for a in areas]
    chc_pct = [100.0 * mmc5[a]["neuronal_composition"]["CHC"] for a in areas]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    plt.subplots_adjust(wspace=0.30, bottom=0.18, top=0.84, left=0.06, right=0.98)

    # Panel A: Interneuron composition across visual & fixation areas (mmc5.xlsx, 3 monkeys)
    ax = axes[0]
    x = np.arange(len(areas))
    w = 0.26
    ax.bar(x - w, pv_pct, width=w, label="PV", color="#2b5c8f")
    ax.bar(x, sst_pct, width=w, label="SST", color="#c0392b")
    ax.bar(x + w, vip_pct, width=w, label="VIP+VIP_RELN", color="#16a085")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("% of Neurons (mmc5.xlsx)")
    ax.set_title("A: Macaque Area Interneuron Composition", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Laminar SST/PV (n=1 monkey_f001) vs LANSA prescribed ramp
    ax = axes[1]
    mods = ["S (L2+L3)", "M (L4)", "D (L5+L6)"]
    xm = np.arange(3)
    lansa_rho = [0.25, 1.00, 2.00]
    ax.plot(xm, lansa_rho, "k--o", lw=2.0, label="LANSA prescribed (0.25/1/2)")
    for area, col, ls in [("V1", "#2b5c8f", "-s"), ("V4", "#8e44ad", "-^"), ("8Ad", "#d35400", "-d"), ("46d", "#27ae60", "-v")]:
        m = portal[area]["modules"]
        vals = [m["S"]["R_sst_pvalb"], m["M"]["R_sst_pvalb"], m["D"]["R_sst_pvalb"]]
        ax.plot(xm, vals, ls, color=col, lw=1.7, label=f"{area} (n=1 f001)")
    ax.set_xticks(xm)
    ax.set_xticklabels(mods, fontsize=9)
    ax.set_ylim(0.15, 2.45)
    ax.set_ylabel("SST / PVALB Ratio (R)")
    ax.set_title("B: U-Shaped Laminar SST/PV vs LANSA Ramp", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Frequency-dependent capacitive susceptance omega*C_d vs Stage 2A delta g_SST
    ax = axes[2]
    freqs = np.linspace(10.0, 100.0, 181)
    # C_d = 100 pF -> omega * C_d = 2*pi*f * 0.1 nF = 50.27 nS at 80 Hz
    c_d_nF = 50.26548245743669 / (2.0 * np.pi * 80.0)
    omega_cd = 2.0 * np.pi * freqs * c_d_nF
    dg_sst = 12.822
    ax.plot(freqs, omega_cd, color="#2c3e50", lw=2.2, label=r"$\omega C_d$ (nS)")
    ax.axhline(dg_sst, color="#c0392b", ls="--", lw=1.8, label=r"Stage 2A $\Delta g_{\mathrm{SST}} = 12.822$ nS")
    ax.scatter([20.0, 80.0], [2.0 * np.pi * 20.0 * c_d_nF, 50.265], color=["#27ae60", "#7f8c8d"], zorder=5, s=45)
    ax.annotate("20 Hz: 12.57 nS\n(O(1) shunting)", xy=(20.0, 12.57), xytext=(12.0, 32.0),
                arrowprops=dict(arrowstyle="->", color="#27ae60"), fontsize=8, color="#1e8449")
    ax.annotate("80 Hz: 50.27 nS\n(Stage 2A null)", xy=(80.0, 50.27), xytext=(52.0, 55.0),
                arrowprops=dict(arrowstyle="->", color="#7f8c8d"), fontsize=8, color="#566573")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Conductance / Susceptance (nS)")
    ax.set_title("C: P-SST-1 Capacitive Buffering Prediction", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    n_overlaps = check_text_overlaps(fig)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"BUILT {OUT_PNG} check_text_overlaps={n_overlaps}")
    if n_overlaps > 0:
        raise RuntimeError(f"Detected {n_overlaps} text overlaps")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
