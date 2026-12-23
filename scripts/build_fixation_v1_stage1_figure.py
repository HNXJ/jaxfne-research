"""Build Figure 7 (V2/V3) for Fixation v1: Stage 1 spiking dev qualification (seed 2025 ONLY)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = json.loads((ROOT / "results/fixation_boat/stage1_dev_qualification_2025.json").read_text(encoding="utf-8"))
    arms = data["arms"]

    arm_order = [
        "P1",
        "S4_rpe_homeostatic",
        "S3_rpe_centered",
        "S5_fast_stdp_20ms",
        "S1_static",
        "S2_uncentered_hebbian",
        "S6_case1_unsigned",
        "S7_case3_scalar",
        "Case3_active_probe",
        "N1_zero_action",
    ]
    short_labels = [
        "P1",
        "S4\n(RPE+H)",
        "S3\n(RPE)",
        "S5\n(20ms)",
        "S1\n(Static)",
        "S2\n(Hebb)",
        "S6\n(C1)",
        "S7\n(C3)",
        "C3\nProbe",
        "N1\n(Zero)",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.97, top=0.92, bottom=0.09)

    # Panel A: Behavioral separation across all 10 arms
    ax = axes[0, 0]
    x = np.arange(len(arm_order))
    w = 0.25
    acq = [arms[k]["acquisition_rate"] for k in arm_order]
    sust = [arms[k]["sustained_fixation_rate"] for k in arm_order]
    occ = [arms[k]["mean_occupancy"] for k in arm_order]
    esc = [arms[k]["escape_probability_overall"] for k in arm_order]

    ax.bar(x - 1.5 * w, acq, width=w, label="Acquisition", color="#2b6cb0")
    ax.bar(x - 0.5 * w, sust, width=w, label="Sustained (1.0 s)", color="#2f855a")
    ax.bar(x + 0.5 * w, occ, width=w, label="Occupancy", color="#d69e2e")
    ax.bar(x + 1.5 * w, esc, width=w, label="Escape (overall)", color="#c53030")
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Rate / Fraction")
    ax.set_title("A. Stage 1 Behavioral Separation (dev_starts_2025, n=20, 10 s)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Spiking learning curves (kp_eff) for S1..S7
    ax = axes[0, 1]
    curve_arms = [
        ("S4_rpe_homeostatic", "S4 (RPE+Hom)", "#2f855a", "-"),
        ("S3_rpe_centered", "S3 (RPE)", "#2b6cb0", "--"),
        ("S5_fast_stdp_20ms", "S5 (20ms)", "#d69e2e", "-."),
        ("S1_static", "S1 (Static)", "#718096", ":"),
        ("S2_uncentered_hebbian", "S2 (Hebb drift)", "#c53030", "-"),
        ("S6_case1_unsigned", "S6 (Case 1)", "#805ad5", ":"),
    ]
    for key, lbl, col, ls in curve_arms:
        lc = arms[key].get("learning_curve", [])
        if lc:
            eps = [pt["episode"] for pt in lc]
            kps = [pt["kp_eff_restoring"] for pt in lc]
            ax.plot(eps, kps, marker="o", markersize=3.5, linewidth=1.7, color=col, linestyle=ls, label=lbl)
    ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xlabel("Training Episode (150 intervals each)")
    ax.set_ylabel(r"Learned Restoring Gain $K_p^{\mathrm{eff}}$")
    ax.set_title("B. Spiking Three-Factor Plasticity Learning Curves", fontsize=9.5, fontweight="bold")
    ax.legend(loc="best", fontsize=7.5, frameon=False)
    ax.grid(alpha=0.25)

    # Panel C: 10 s RMST (survival) & actual GPU time
    ax = axes[1, 0]
    rmsts = [arms[k]["rmst_10s_s"] for k in arm_order]
    rmst_se = [arms[k]["rmst_10s_se_s"] for k in arm_order]
    colors_c = ["#2b6cb0" if k == "P1" else "#2f855a" if k == "S4_rpe_homeostatic" else "#4a5568" for k in arm_order]
    ax.bar(x, rmsts, yerr=rmst_se, capsize=3, color=colors_c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=7.5)
    ax.set_ylim(0.0, 11.2)
    ax.set_ylabel("10 s Fixation Survival RMST (s)")
    ax.set_title("C. Right-Censored 10 s Survival RMST (± SE)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: V2 1 s spiking raster of trained S4_rpe_homeostatic
    ax = axes[1, 1]
    rast = data["v2_s4_1s_raster"]
    ts = np.asarray(rast["spike_times_ms"], dtype=np.float64)
    ns = np.asarray(rast["spike_neurons"], dtype=np.int64)
    e_mask = ns < 80
    pv_mask = ns >= 80
    ax.scatter(ts[e_mask], ns[e_mask], s=2.5, color="#2b6cb0", label="E (0..79)", alpha=0.8)
    ax.scatter(ts[pv_mask], ns[pv_mask], s=3.0, color="#c53030", label="PV (80..99)", alpha=0.85)
    ax.axhline(19.5, color="#2f855a", linestyle="--", linewidth=0.9, label="Motor pools (0..19)")
    ax.set_xlim(0, 1000)
    ax.set_ylim(-1, 100)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron Index")
    ax.set_title("D. V2: Trained S4_rpe_homeostatic 1 s Spiking Raster (start 0)", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.85)
    ax.grid(alpha=0.2)

    out_path = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_stage1_qualification.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
