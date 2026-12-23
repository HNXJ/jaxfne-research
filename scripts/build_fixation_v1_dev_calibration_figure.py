"""Build Fixation v1 Figure 6: Stage 0 V0 Calibrated Schematic, V1 1s Spiking Raster, and R1-R4 / P1-N1 Qualification."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/dev_calibration_r1_r4_and_v1.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_dev_calibration_v0_v1.png"


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=300)

    # Panel A: V0 Calibrated dev-100 Circuit & Closed-Loop Schematic
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title(r"A. $V_0$ Calibrated dev-100 circuit ($g_d^*=2.0$)")

    boxes = [
        (0.4, 7.0, 4.0, 2.0, "#EBF5FB", "#0072B2", "Sensory Drive\n$e=\\|p\\|$, $z=p+\\tau_v v$\n$g_d^* = 2.0$ (was $24.0$)"),
        (5.4, 7.0, 4.2, 2.0, "#EAFAF1", "#009E73", "dev-100 LIF (9900 edges)\nE: 0-79 (motor 0-19)\nPV: 80-99, drive=0"),
        (5.4, 3.6, 4.2, 2.0, "#FEF5E7", "#E69F00", "Opponent Mean Decoder\n$a_x = F_0(\\bar{r}_{+x}-\\bar{r}_{-x})/60$\n$|u|\\leq 6.0$"),
        (0.4, 3.6, 4.0, 2.0, "#FDEDEC", "#D55E00", "2D Boat Plant ($k=0.0$)\n$\\beta=0.5\\,\\mathrm{s}^{-1}$, $\\Delta t=0.02$ s\n$[-10, 10]^2$"),
    ]
    for x0, y0, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.25", facecolor=fc, edgecolor=ec, lw=1.4)
        ax.add_patch(rect)
        ax.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=7.0)

    arrows = [
        ((4.55, 8.0), (5.25, 8.0)),
        ((7.5, 6.85), (7.5, 5.75)),
        ((5.25, 4.6), (4.55, 4.6)),
        ((2.4, 5.75), (2.4, 6.85)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#333333"})

    cl = payload["closed_loop_dev_2025"]
    ax.text(
        5.0, 1.35,
        f"JaxFNE {payload['jaxfne_version']} ({payload['jaxfne_git_sha'][:8]}) | seed 2025\n"
        f"P1 acq: {cl['P1']['acquisition_rate']*100:.0f}% (20/20) vs. N1: {cl['N1_zero_action']['acquisition_rate']*100:.0f}% (0/20)\n"
        f"Measured steady ep: {cl['P1']['steady_median_episode_wall_s']:.1f} s (GPU)",
        ha="center", va="center", fontsize=6.9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # Panel B: V1 1-s Spiking Raster at calibrated g_d = 2.0 (R3 p(-5, 0))
    ax = axes[1]
    rast = payload["v1_1s_raster"]
    t_ms = np.asarray(rast["spike_times_ms"], dtype=float)
    n_id = np.asarray(rast["spike_neurons"], dtype=int)
    colors = np.where(n_id < 5, "#0072B2", np.where(n_id < 20, "#E69F00", np.where(n_id < 80, "#009E73", "#D55E00")))
    ax.scatter(t_ms, n_id, c=colors, s=2.2, alpha=0.85, linewidths=0)
    ax.axhline(4.5, color="#555555", ls=":", lw=0.7)
    ax.axhline(19.5, color="#555555", ls="--", lw=0.8)
    ax.axhline(79.5, color="#555555", ls="--", lw=0.8)
    ax.set_xlim(0, 1000)
    ax.set_ylim(-1, 100)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron index")
    ax.set_title(r"B. $V_1$ 1 s raster ($R_3$ $p(-5,0)$, $g_d^*=2.0$)")
    for c, lbl in [("#0072B2", "+x (0-4)"), ("#E69F00", "Other motor"), ("#009E73", "Non-motor E"), ("#D55E00", "PV (80-99)")]:
        ax.scatter([], [], c=c, s=14, label=lbl)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")

    # Panel C: g_d screening sweep (R2_E & R4_max vs. 100 Hz ceiling)
    ax = axes[2]
    sw = payload["screening_sweep"]
    gds = np.asarray([r["g_d"] for r in sw], dtype=float)
    r2_e = np.asarray([r["R2"]["E_rate_Hz"] for r in sw], dtype=float)
    r4_m = np.asarray([r["R4"]["max_neuron_rate_Hz"] for r in sw], dtype=float)
    ax.plot(gds, r2_e, color="#0072B2", lw=1.9, marker="o", ms=4.2, label=r"$R_2$ mean E rate")
    ax.plot(gds, r4_m, color="#D55E00", lw=1.9, marker="s", ms=4.2, label=r"$R_4$ max neuron rate")
    ax.axhline(100.0, color="#111111", ls="--", lw=1.0, label=r"$R_4$ ceiling (100 Hz)")
    ax.axvline(payload["calibrated_g_d"], color="#009E73", ls=":", lw=1.3, label=rf"Calibrated $g_d^*={payload['calibrated_g_d']:.1f}$")
    ax.annotate("Historical\n(250 / 325 Hz)", xy=(24.0, 325.0), xytext=(15.5, 295.0),
                arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#111111"}, fontsize=6.9)
    ax.set_xlabel(r"Drive gain $g_d$")
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_title(r"C. $R_1$–$R_4$ calibration ($g_d=2.0$ vs. $24.0$)")
    ax.set_xlim(1.0, 25.0)
    ax.set_ylim(0.0, 355.0)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    fig.tight_layout(w_pad=1.5)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
