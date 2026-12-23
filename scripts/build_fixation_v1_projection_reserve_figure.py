"""Build Figure 13 for Fixation v1: projection-resolved variance, boundary reserve B_n, S vs F, and L2 annealing audit."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/stage1_projection_and_reserve_audit_2025.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_projection_and_reserve.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    p1 = data["priority1_projection_variance_by_arm"]
    p2 = data["priority2_boundary_reserve_Bn"]
    p3 = data["priority3_S_vs_F_correspondence"]
    p4 = data["priority4_annealing_trigger_audit"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # Panel A: Projection-Resolved Variance Decomposition (log10 scale + amp ratio annotations)
    order = ["L0_baseline_replay", "L1_opponent_paired_plasticity", "L2_settling_plasticity_anneal", "L3_settling_exploration_anneal", "L4_combined_intervention"]
    short = ["L0", "L1", "L2", "L3", "L4"]
    v_raw = [p1[k]["episode_var_decomp"]["var_raw"] for k in order]
    v_proj = [p1[k]["episode_var_decomp"]["var_proj"] for k in order]
    v_tot = [p1[k]["episode_var_decomp"]["var_total"] for k in order]
    amps = [p1[k]["episode_var_decomp"]["amplification_ratio_tot_over_raw"] for k in order]
    x = np.arange(len(order))
    w = 0.26
    axes[0, 0].bar(x - w, v_raw, width=w, color="#1565c0", label="Var(dd_raw)")
    axes[0, 0].bar(x, v_proj, width=w, color="#ef6c00", label="Var(dd_proj)")
    axes[0, 0].bar(x + w, v_tot, width=w, color="#2e7d32", label="Var(dd_total)")
    for xi, vr, amp in zip(x, v_raw, amps):
        axes[0, 0].text(xi, max(vr, 0.01) * 1.25, f"{amp:.2f}x", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylim(5e-4, 6.0)
    axes[0, 0].set_xticks(x, short)
    axes[0, 0].set_ylabel("Episode Variance (log scale)")
    axes[0, 0].set_title("A: Projection-Resolved Variance Decomposition (Var_tot / Var_raw)", fontsize=9.1, fontweight="bold")
    axes[0, 0].legend(fontsize=7.5, frameon=True, loc="upper left")
    axes[0, 0].grid(alpha=0.25, axis="y")

    # Panel B: Boundary Reserve B_min < 1 vs >= 1 (clip0 & next-probe instability)
    cats = ["B_min < 1\n(n=406 ep)", "B_min >= 1\n(n=194 ep)"]
    clip_rates = [100.0 * p2["mean_clip0_given_B_min_lt_1"], 100.0 * p2["mean_clip0_given_B_min_ge_1"]]
    instab_rates = [100.0 * p2["next_probe_instability_given_B_min_lt_1"], 100.0 * p2["next_probe_instability_given_B_min_ge_1"]]
    xb = np.arange(2)
    wb = 0.34
    axes[0, 1].bar(xb - wb / 2, clip_rates, width=wb, color="#d84315", label="Zero-Clip Rate (%)")
    axes[0, 1].bar(xb + wb / 2, instab_rates, width=wb, color="#6a1b9a", label="Next-Probe Instability alpha>=0 (%)")
    for xi, c_v, i_v in zip(xb, clip_rates, instab_rates):
        axes[0, 1].text(xi - wb / 2, c_v + 1.5, f"{c_v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        axes[0, 1].text(xi + wb / 2, i_v + 1.5, f"{i_v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0, 1].set_xticks(xb, cats)
    axes[0, 1].set_ylim(0, 75)
    axes[0, 1].set_ylabel("Percentage (%)")
    axes[0, 1].set_title(f"B: Boundary Reserve B_min Predictor (Spearman rho={p2['spearman_B_min_vs_clip0']['rho']:.3f})", fontsize=9.1, fontweight="bold")
    axes[0, 1].legend(fontsize=7.5, frameon=True, loc="upper right")
    axes[0, 1].grid(alpha=0.25, axis="y")

    # Panel C: S vs F Correspondence across all 26 evaluated controllers
    ctrls = p3["controllers"]
    alphas = [c["alpha"] for c in ctrls]
    susts = [c["sustained_fixation_rate"] for c in ctrls]
    cols_c = ["#2e7d32" if (c["alpha"] < -1e-6 and c["sustained_fixation_rate"] >= 0.10) else ("#1565c0" if c["alpha"] < -1e-6 else "#9e9e9e") for c in ctrls]
    axes[1, 0].axvline(0.0, color="#111111", lw=1.0, ls="--", label="Hurwitz boundary alpha=0")
    axes[1, 0].axhline(0.50, color="#c62828", lw=1.0, ls=":", label="Task F threshold (sust >= 0.50: 0/26)")
    axes[1, 0].scatter(alphas, susts, c=cols_c, s=65, edgecolors="k", alpha=0.9, zorder=4)
    # Highlight L2@ep100
    l2_100 = next(c for c in ctrls if c["id"] == "ckpt::L2_settling_plasticity_anneal@ep100")
    axes[1, 0].annotate(f"L2@ep100 (sust={l2_100['sustained_fixation_rate']:.2f})", xy=(l2_100["alpha"], l2_100["sustained_fixation_rate"]), xytext=(l2_100["alpha"] + 0.10, l2_100["sustained_fixation_rate"] + 0.05), arrowprops=dict(arrowstyle="->", lw=1.0), fontsize=7.6, fontweight="bold", color="#2e7d32")
    axes[1, 0].set_xlim(-0.55, 1.25)
    axes[1, 0].set_ylim(-0.04, 0.60)
    axes[1, 0].set_xlabel("Closed-Loop Spectral Abscissa alpha(A) (s^-1)")
    axes[1, 0].set_ylabel("Sustained Fixation Rate (k_v = 0.0)")
    axes[1, 0].set_title(f"C: Hurwitz S ({p3['n_in_S_hurwitz']}/26) vs Qualified F ({p3['n_in_F_task_sust_ge_0p50']}/26 Task, {p3['n_in_F_exp_sust_ge_0p10']}/26 Exp)", fontsize=9.1, fontweight="bold")
    axes[1, 0].legend(fontsize=7.4, frameon=True, loc="upper right")
    axes[1, 0].grid(alpha=0.25)

    # Panel D: L2 Annealing Trigger Audit (ep 20, 60, 100, 120)
    l2_ev = p4["L2_intermediate_evals"] + [{
        "episode": 120,
        "sustained_fixation_rate": next(c["sustained_fixation_rate"] for c in ctrls if c["id"] == "ls::L2_settling_plasticity_anneal"),
        "acquisition_rate": next(c["acquisition_rate"] for c in ctrls if c["id"] == "ls::L2_settling_plasticity_anneal"),
    }]
    eps_d = [e["episode"] for e in l2_ev]
    sust_d = [e["sustained_fixation_rate"] for e in l2_ev]
    acq_d = [e["acquisition_rate"] for e in l2_ev]
    axes[1, 1].plot(eps_d, acq_d, "o--", color="#1565c0", lw=1.8, label="L2 Acquisition Rate")
    axes[1, 1].plot(eps_d, sust_d, "s-", color="#2e7d32", lw=2.0, label="L2 Sustained Fixation")
    axes[1, 1].axvline(p4["L2_first_ep_eta_lt_075"], color="#ef6c00", lw=1.2, ls=":", label=f"eta_eff < 0.75*eta0 (ep {p4['L2_first_ep_eta_lt_075']}, min={p4['L2_min_eta_ratio']:.2f})")
    axes[1, 1].set_xlim(10, 128)
    axes[1, 1].set_ylim(-0.04, 0.50)
    axes[1, 1].set_xlabel("Training Episode (L2_settling_plasticity_anneal)")
    axes[1, 1].set_ylabel("Evaluated Behavioral Rate (k_v = 0.0)")
    axes[1, 1].set_title("D: L2 Annealing Audit (Peak sust=0.35 at ep 100 Lost by ep 120)", fontsize=9.1, fontweight="bold")
    axes[1, 1].legend(fontsize=7.4, frameon=True, loc="upper left")
    axes[1, 1].grid(alpha=0.25)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
