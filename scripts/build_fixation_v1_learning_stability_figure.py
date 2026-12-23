"""Build Figure 12 for Fixation v1: controlled learning-stability interventions L0-L4 at k_v=0.0."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/stage1_learning_stability_study_2025.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_learning_stability.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    arms = data["arms"]
    order = [
        ("L0_baseline_replay", "L0: Baseline", "#455a64", "-"),
        ("L1_opponent_paired_plasticity", "L1: Opp-Paired", "#d84315", "--"),
        ("L2_settling_plasticity_anneal", "L2: Eta-Anneal", "#2e7d32", "-"),
        ("L3_settling_exploration_anneal", "L3: Xi-Anneal", "#6a1b9a", "-."),
        ("L4_combined_intervention", "L4: Combined", "#1565c0", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # Panel A: Spectral abscissa alpha(A_n) every 5 episodes
    for ak, lbl, col, ls in order:
        probes = arms[ak]["jacobian_probes"]
        eps = [p["episode"] for p in probes]
        alphas = [p["max_real_eig_kv0"] for p in probes]
        axes[0, 0].plot(eps, alphas, ls=ls, color=col, lw=1.8, marker="o", ms=3.0, label=f"{lbl} (occ={arms[ak]['estimands']['stability_occupancy']:.2f})")
    axes[0, 0].axhline(0.0, color="#111111", lw=1.0, ls="--", label="Stability boundary alpha=0")
    axes[0, 0].set_xlabel("Training Episode (seed 2025, k_v = 0.0)")
    axes[0, 0].set_ylabel("Spectral Abscissa alpha(A) (s^-1)")
    axes[0, 0].set_title("A: Closed-Loop Spectral Abscissa Across Training", fontsize=9.2, fontweight="bold")
    axes[0, 0].legend(fontsize=7.2, frameon=True, loc="upper left", ncol=2)
    axes[0, 0].grid(alpha=0.25)

    # Panel B: Common-mode energy fraction vs 50% c >= |d| bound
    x = np.arange(len(order))
    w = 0.36
    short_lbl = [lbl.split(":")[0] for _, lbl, _, _ in order]
    cm_tot = [100.0 * arms[ak]["estimands"]["final_cm_frac_total"] for ak, _, _, _ in order]
    ex_cm = [100.0 * arms[ak]["estimands"]["final_excess_cm_frac"] for ak, _, _, _ in order]
    axes[0, 1].bar(x - w / 2, cm_tot, width=w, color="#1565c0", label="Common-Mode ||W_cm||^2/||W||^2 (%)")
    axes[0, 1].bar(x + w / 2, ex_cm, width=w, color="#ef6c00", label="Excess Common-Mode (%)")
    axes[0, 1].axhline(50.0, color="#c62828", lw=1.2, ls="--", label="Nonnegative c >= |d| lower bound (50%)")
    axes[0, 1].set_xticks(x, short_lbl)
    axes[0, 1].set_ylim(0, 112)
    axes[0, 1].set_ylabel("Weight Energy Fraction (%)")
    axes[0, 1].set_title("B: (c, d) Common-Mode vs Excess Energy (L1/L4 -> ~50% Bound)", fontsize=9.2, fontweight="bold")
    axes[0, 1].legend(fontsize=7.3, frameon=True, loc="upper right")
    axes[0, 1].grid(alpha=0.25, axis="y")

    # Panel C: Late differential diffusion ||Delta d_n||_F & zero-boundary return events
    late_dd = [arms[ak]["estimands"]["late_diff_update_norm_80_120"] for ak, _, _, _ in order]
    ret_ev = [arms[ak]["estimands"]["total_boundary_return_events"] for ak, _, _, _ in order]
    ax_c2 = axes[1, 0].twinx()
    b1 = axes[1, 0].bar(x - w / 2, late_dd, width=w, color="#2e7d32", label="Late ||Delta d_n||_F (ep 80-120)")
    b2 = ax_c2.bar(x + w / 2, ret_ev, width=w, color="#8e24aa", alpha=0.85, label="Boundary-Return Events (W=0 -> >1e-3)")
    axes[1, 0].set_xticks(x, short_lbl)
    axes[1, 0].set_ylim(0.0, 0.56)
    ax_c2.set_ylim(0.0, 78.0)
    axes[1, 0].set_ylabel("Late Differential Step Norm ||Delta d_n||_F", color="#2e7d32")
    ax_c2.set_ylabel("Zero-Boundary Return Events", color="#8e24aa")
    axes[1, 0].set_title("C: Differential Diffusion & Nonnegative Boundary Reflections", fontsize=9.2, fontweight="bold")
    lines1, labels1 = axes[1, 0].get_legend_handles_labels()
    lines2, labels2 = ax_c2.get_legend_handles_labels()
    axes[1, 0].legend(lines1 + lines2, labels1 + labels2, fontsize=7.2, frameon=True, loc="upper left")
    axes[1, 0].grid(alpha=0.25, axis="y")

    # Panel D: Autonomous k_v = 0.0 Acquisition, Sustained Fixation & Normative J
    acq = [arms[ak]["estimands"]["acquisition_rate"] for ak, _, _, _ in order]
    sust = [arms[ak]["estimands"]["sustained_fixation_rate"] for ak, _, _, _ in order]
    j_vals = [arms[ak]["estimands"]["normative_J_mean"] for ak, _, _, _ in order]
    axes[1, 1].bar(x - w / 2, acq, width=w, color="#1565c0", label="Acquisition Rate")
    axes[1, 1].bar(x + w / 2, sust, width=w, color="#2e7d32", label="Sustained Fixation (1.0 s)")
    for xi, jv, av in zip(x, j_vals, acq):
        axes[1, 1].text(xi, max(av, 0.05) + 0.03, f"J={jv:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[1, 1].set_xticks(x, short_lbl)
    axes[1, 1].set_ylim(0.0, 0.65)
    axes[1, 1].set_ylabel("Behavioral Rate (k_v = 0.0)")
    axes[1, 1].set_title("D: Autonomous k_v=0.0 Behavior & Normative Cost J", fontsize=9.2, fontweight="bold")
    axes[1, 1].legend(fontsize=7.6, frameon=True, loc="upper left")
    axes[1, 1].grid(alpha=0.25, axis="y")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
