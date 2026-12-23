#!/usr/bin/env python3
"""Generate Figure for Fixation v4 from results/fixation_boat/stage1_acquisition_vs_retention_2025.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results/fixation_boat/stage1_acquisition_vs_retention_2025.json"
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v4/figures/fig_fixation_v4_acquisition_vs_retention.png"


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    p1 = d["part1_differentiator_and_constructive"]
    p2 = d["part2_acquisition_vs_retention_arms"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.2,
        "figure.dpi": 220,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)

    # Panel A: Band-limited differentiator |H(f)|
    ax = axes[0]
    freqs = np.logspace(-1, 2.2, 600)
    omega = 2.0 * math.pi * freqs
    tau_f = 0.020
    g_diff = float(p1["gain_diff"])
    colors_a = ["#1f77b4", "#2ca02c", "#9467bd"]
    for row, col in zip(p1["tau_s_sweep"], colors_a):
        tau_s = float(row["tau_slow_ms"]) * 1e-3
        H = g_diff * (1.0 / (1.0 + 1j * omega * tau_f) - 1.0 / (1.0 + 1j * omega * tau_s))
        mag = np.abs(H)
        f_pk = float(row["f_peak_analytical_hz"])
        sust = float(row["constructive_control"]["sustained_fixation_rate"])
        ax.semilogx(
            freqs,
            mag,
            color=col,
            lw=1.8,
            label=f"$\\tau_s={row['tau_slow_ms']:.0f}$ ms ($f_*={f_pk:.2f}$ Hz, sust={sust:.2f})",
        )
        ax.plot(f_pk, float(row["peak_gain_mag"]), "o", color=col, ms=5.5)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(r"Differentiator gain $|H(f)|$")
    ax.set_ylim(0.0, 5.35)
    ax.set_title("A. Band-limited differentiator & $T_1$ control")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: 80-ep learning & retention trajectories
    ax = axes[1]
    arm_meta = [
        ("B2_baseline_node_pert", "B2: Baseline node-pert", "#7f7f7f", "--", "o"),
        ("B3_freeze_ep40_diagnostic", "B3: Freeze ep40 (diag.)", "#ff7f0e", ":", "s"),
        ("B4_annealed_eta", "B4: Annealed $\\eta$", "#1f77b4", "-", "^"),
        ("B5_annealed_sigma_xi", "B5: Annealed $\\sigma_\\xi$", "#d62728", "-.", "v"),
        ("B6_local_synaptic_consolidation", "B6: Local consolidation", "#2ca02c", "-", "D"),
    ]
    for key, label, col, ls, mk in arm_meta:
        arm = p2[key]
        eps = [p["ep"] for p in arm["probes_10ep"]]
        sust = [p["sustained_fixation_rate"] for p in arm["probes_10ep"]]
        ax.plot(eps, sust, color=col, ls=ls, marker=mk, ms=4.2, lw=1.6, label=label)
        # Full 20x400 eval markers at ep=40, 60, 80
        fe = arm["full_eval_20x400"]
        ax.scatter(
            [40, 60, 80],
            [fe["ep40"]["sustained_fixation_rate"], fe["ep60"]["sustained_fixation_rate"], fe["ep80"]["sustained_fixation_rate"]],
            color=col,
            edgecolors="black",
            linewidths=0.6,
            s=36,
            zorder=5,
        )
    ax.axvline(40, color="gray", ls=":", lw=0.9, alpha=0.7)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Sustained fixation rate")
    ax.set_ylim(-0.05, 1.36)
    ax.set_title("B. Acquisition vs. retention (lines: 10-ep probe; dots: 20x400)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.4, ncol=2)

    # Panel C: Weight displacement & closed-loop linear stability abscissa
    ax = axes[2]
    for key, label, col, ls, mk in arm_meta:
        arm = p2[key]
        eps = [p["ep"] for p in arm["probes_10ep"]]
        dw = [p["block_weight_displacement"] for p in arm["probes_10ep"]]
        ax.plot(eps, dw, color=col, ls=ls, marker=mk, ms=4.0, lw=1.5, label=label.split(":")[0])
    ax.axvline(40, color="gray", ls=":", lw=0.9, alpha=0.7)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(r"10-ep block weight drift $\|\Delta W\|_F$")
    ax.set_title("C. Synaptic drift across 80 episodes ($k_v=0$, seed 2025)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88, ncol=2)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
