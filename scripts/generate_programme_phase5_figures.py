#!/usr/bin/env python3
"""Generate 4 publication-grade 300-DPI Phase 5 figures from verified Phase 5 JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase5_p5_decomp_v1.json"
FIX_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase5_2025_v1.json"

LANSA_FIG_DIR = ROOT / "docs" / "laminar_motif" / "figures"
FIX_FIG_DIR = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"


def _make_lansa_p5_figures(data: dict) -> None:
    LANSA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    arms = data["arms"]
    con = data["factorial_contrasts_8seed"]["P0_V1_r_ab"]

    arm_keys = [
        "F00_H3_baseline",
        "F10_WDD_only",
        "F01_tauAMPA_colwide_only",
        "F11_full_P5_rehomeo",
        "F11_no_rehomeo_fixed_ext",
        "F11_deep_only_tauAMPA_D",
    ]
    arm_lbls = ["F00\nBase", "F10\nW_DD", "F01\ntau6", "F11\nFull P5", "F11\nNoHomeo", "F11\nDeepTau"]

    # --- Figure L5.1: P5 2x2 Factorial & Homeostasis (8 seeds) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)
    xa = np.arange(len(arm_keys))
    w = 0.36

    ax = axes[0]
    ab_m = [arms[k]["metrics"]["P0_V1_r_ab"]["mean"] for k in arm_keys]
    ab_s = [arms[k]["metrics"]["P0_V1_r_ab"]["sem"] for k in arm_keys]
    gm_m = [arms[k]["metrics"]["P0_V1_r_gm40"]["mean"] for k in arm_keys]
    gm_s = [arms[k]["metrics"]["P0_V1_r_gm40"]["sem"] for k in arm_keys]
    ax.bar(xa - w / 2, ab_m, w, yerr=ab_s, capsize=2.5, color="#1f77b4", label=r"V1 LFP $r_{\alpha\beta}$")
    ax.bar(xa + w / 2, gm_m, w, yerr=gm_s, capsize=2.5, color="#ff7f0e", label=r"V1 LFP $r_{\gamma}$")
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_lbls, fontsize=7.5)
    ax.set_ylabel("V1 LFP Correlation (P0 op.)")
    ax.set_ylim(-0.20, 0.50)
    ax.set_title("A. 6-Arm LFP Decomposition (n=8)")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    c_keys = [
        "main_effect_W_DD",
        "main_effect_tau_AMPA_colwide",
        "interaction_W_DD_x_tau_AMPA",
        "homeostasis_effect",
        "deep_only_vs_colwide_tau",
    ]
    c_lbls = ["W_DD\nMain", "tau_AMPA\nMain", "W_DD x\ntau", "ReHomeo\nEffect", "Deep-Only\nvs Col"]
    c_m = [con[k]["mean"] for k in c_keys]
    c_s = [con[k]["sem"] for k in c_keys]
    c_p = [con[k]["exact_sign_flip_p_two_sided"] for k in c_keys]
    cols = ["#1f77b4" if p < 0.05 else "#7f7f7f" for p in c_p]
    xc = np.arange(len(c_keys))
    ax.bar(xc, c_m, yerr=c_s, capsize=3, color=cols, alpha=0.88)
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    for i, (m, s, p) in enumerate(zip(c_m, c_s, c_p)):
        y_txt = (m + s + 0.018) if m >= 0 else (m - s - 0.045)
        ax.text(i, y_txt, f"p={p:.3f}", ha="center", va="bottom" if m >= 0 else "top", fontsize=7.2)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=7.5)
    ax.set_ylabel(r"$\Delta r_{\alpha\beta}$ (n=8 paired)")
    ax.set_ylim(-0.28, 0.42)
    ax.set_title(r"B. 8-Seed Paired Contrasts ($p_{\mathrm{sf}}$)")

    ax = axes[2]
    ds_m = [arms[k]["metrics"]["D_over_S_ab_herrera"]["mean"] for k in arm_keys]
    ds_s = [arms[k]["metrics"]["D_over_S_ab_herrera"]["sem"] for k in arm_keys]
    md_m = [arms[k]["metrics"]["M_over_D_gm50_80_herrera"]["mean"] for k in arm_keys]
    md_s = [arms[k]["metrics"]["M_over_D_gm50_80_herrera"]["sem"] for k in arm_keys]
    ax.bar(xa - w / 2, ds_m, w, yerr=ds_s, capsize=2.5, color="#9467bd", label=r"Spike $D/S_{\alpha\beta}$")
    ax.bar(xa + w / 2, md_m, w, yerr=md_s, capsize=2.5, color="#2ca02c", label=r"Spike $M/D_{\gamma}$")
    ax.axhline(1.0, color="#d62728", ls="--", lw=1.1, label="Herrera > 1.0")
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_lbls, fontsize=7.5)
    ax.set_ylabel("Herrera Spiking Ratio")
    ax.set_ylim(0.0, 2.8)
    ax.set_title("C. Re-Homeostasis Preserves Spiking Motif")
    ax.legend(fontsize=7.2, loc="upper left")

    fig.savefig(LANSA_FIG_DIR / "fig_l5_1_p5_factorial_and_homeostasis_8seed.png", dpi=300)
    plt.close(fig)

    # --- Figure L5.2: Layer Kinetics, External Drive & Per-Seed Pairing ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)

    ax = axes[0]
    pops = ["S_E", "M_E", "D_E", "M_PV"]
    p_cols = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e"]
    w4 = 0.19
    for pi, (pn, col) in enumerate(zip(pops, p_cols)):
        vals = [arms[k]["calibrated_lam_pop_hz"][pn] for k in arm_keys]
        ax.bar(xa + (pi - 1.5) * w4, vals, w4, color=col, label=pn)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_lbls, fontsize=7.5)
    ax.set_ylabel("External Drive Rate (Hz)")
    ax.set_title("A. Calibrated Homeostatic External Drive")
    ax.legend(fontsize=7.5, loc="lower left", ncol=2)

    ax = axes[1]
    w3 = 0.26
    for pi, (met, lbl, col) in enumerate([("S_E_hz", "S_E", "#1f77b4"), ("M_E_hz", "M_E", "#2ca02c"), ("D_E_hz", "D_E", "#9467bd")]):
        vals = [arms[k]["metrics"][met]["mean"] for k in arm_keys]
        errs = [arms[k]["metrics"][met]["sem"] for k in arm_keys]
        ax.bar(xa + (pi - 1) * w3, vals, w3, yerr=errs, capsize=2, color=col, label=lbl)
    ax.set_xticks(xa)
    ax.set_xticklabels(arm_lbls, fontsize=7.5)
    ax.set_ylabel("Mean Firing Rate (Hz)")
    ax.set_title("B. Realized Excitatory Firing Rates")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    s_idx = np.arange(8)
    v_f00 = arms["F00_H3_baseline"]["metrics"]["P0_V1_r_ab"]["values"]
    v_dp = arms["F11_deep_only_tauAMPA_D"]["metrics"]["P0_V1_r_ab"]["values"]
    v_f11 = arms["F11_full_P5_rehomeo"]["metrics"]["P0_V1_r_ab"]["values"]
    ax.plot(s_idx, v_f00, "o--", color="#7f7f7f", lw=1.5, label="F00 Baseline")
    ax.plot(s_idx, v_dp, "s-", color="#2ca02c", lw=1.8, label="F11 Deep-Only tau6")
    ax.plot(s_idx, v_f11, "^-", color="#1f77b4", lw=1.8, label="F11 Full P5")
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(s_idx)
    ax.set_xticklabels([f"s{i}" for i in s_idx], fontsize=8)
    ax.set_xlabel("Random Seed")
    ax.set_ylabel(r"V1 LFP $r_{\alpha\beta}$")
    ax.set_title("C. Per-Seed Pairing (8/8 Positive)")
    ax.legend(fontsize=7.5, loc="lower right")

    fig.savefig(LANSA_FIG_DIR / "fig_l5_2_p5_layer_kinetics_and_external_drive.png", dpi=300)
    plt.close(fig)


def _make_fixation_p5_figures(data: dict) -> None:
    FIX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pa = data["partA_adaptation_diagnosis_and_stopping_rule"]
    pb = data["partB_learned_vs_assigned_context"]

    # --- Figure G5.1: Online Adaptation Diagnosis, Repair & Stopping-Rule Qualification ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)

    ax = axes[0]
    r_keys = ["beta0.50_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"]
    r_lbls = [r"$\beta=.50$", r"$\beta=.00$", r"$m=2.0$", r"$40$ ms"]
    a_keys = [
        ("A0_Frozen_ZeroShot", "A0 Frozen", "#7f7f7f"),
        ("A1_Phase4_Unconstrained_Online", "A1 Unconst", "#d62728"),
        ("A2_LowNoise_ExplorationGated", "A2 ExpGate", "#ff7f0e"),
        ("A3_DampingRatio_Preserving_Online", "A3 CapOnly", "#9467bd"),
        ("A4_PerformanceGated_Consolidation", "A4 PerfGate", "#1f77b4"),
    ]
    xr = np.arange(len(r_keys))
    w5 = 0.15
    for ai, (ak, albl, col) in enumerate(a_keys):
        vals = [pa["regimes"][rk][ak]["valid_reward_rate"] for rk in r_keys]
        ax.bar(xr + (ai - 2.0) * w5, vals, w5, color=col, label=albl)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=8)
    ax.set_ylabel("Valid Reward Rate (n=30)")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("A. Adaptation Laws Across 4 Regimes")
    ax.legend(fontsize=6.8, loc="upper right", ncol=2)

    ax = axes[1]
    b0 = pa["regimes"]["beta0.00_m1.0_d0ms"]
    eps = np.arange(1, 31)
    r_a1 = [pt["gain_to_damp_ratio"] for pt in b0["A1_Phase4_Unconstrained_Online"]["weight_trajectory"]]
    r_a4 = [pt["gain_to_damp_ratio"] for pt in b0["A4_PerformanceGated_Consolidation"]["weight_trajectory"]]
    r_a0 = pa["initial_W_t2_stats"]["gain_to_damp_ratio"]
    ax.plot(eps, r_a1, "o-", ms=3, color="#d62728", lw=1.8, label=f"A1 Unconstrained ({r_a1[-1]:.2f})")
    ax.plot(eps, r_a4, "s-", ms=3, color="#1f77b4", lw=1.8, label=f"A4 Perf-Gated ({r_a4[-1]:.2f})")
    ax.axhline(r_a0, color="#7f7f7f", ls="--", lw=1.2, label=f"A0 Anchor ({r_a0:.2f})")
    ax.set_xlabel("Online Adaptation Episode (beta=0.00)")
    ax.set_ylabel(r"Stiffness-to-Damping Ratio $\bar{w}_{\mathrm{pos}}/(\bar{w}_{\mathrm{on}}+\bar{w}_{\mathrm{off}})$")
    ax.set_title("B. Gain-to-Damping Drift Diagnosis")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    sr = pa["stopping_rule_qualification_phase4_960r"]
    b_keys = ["Block_A_480r", "Block_B_480r", "RRRR_120"]
    b_lbls = ["Block A\n(480/573)", "Block B\n(480/584)", "RRRR\n(101/120)"]
    xb = np.arange(3)
    mles = [sr[k]["p_mle"] for k in b_keys]
    mvues = [sr[k]["p_mvue"] for k in b_keys]
    lo_err = [sr[k]["p_mvue"] - sr[k]["ci95_exact"][0] for k in b_keys]
    hi_err = [sr[k]["ci95_exact"][1] - sr[k]["p_mvue"] for k in b_keys]
    ax.errorbar(xb - 0.1, mvues, yerr=[lo_err, hi_err], fmt="o", color="#1f77b4", capsize=4, lw=2.0, label="MVUE + Exact 95% CI")
    ax.plot(xb + 0.1, mles, "s", color="#ff7f0e", ms=6, label="Naive MLE (r/n)")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls, fontsize=8)
    ax.set_ylabel("Reward Probability Estimate")
    ax.set_ylim(0.70, 0.94)
    ax.set_title("C. Stopping-Rule MVUE & Exact NB CI")
    ax.legend(fontsize=7.5, loc="lower left")

    fig.savefig(FIX_FIG_DIR / "fig_g5_1_online_adaptation_diagnosis_and_repair.png", dpi=300)
    plt.close(fig)

    # --- Figure G5.2: Learned vs. Assigned Contextual Representation ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)
    m1 = pb["M1_Assigned_Hierarchy_Ref"]
    m2 = pb["M2_Unassigned_Plastic_RNN"]
    m3 = pb["M3_Unassigned_Static_RNN_Control"]

    ax = axes[0]
    cats = ["M1\nH_seq", "M1\nH_err", "M2 Pop\nMean", "M2 CV\nReadout", "M3 CV\nStatic"]
    means = [
        m1["H_seq_matched_history"]["mean_delta_hz"],
        m1["H_err_matched_history"]["mean_delta_hz"],
        m2["matched_history_pop_mean"]["mean_delta_hz"],
        m2["matched_history_cv_readout"]["mean_delta_hz"],
        m3["matched_history_cv_readout"]["mean_delta_hz"],
    ]
    sems = [
        m1["H_seq_matched_history"]["sem_delta_hz"],
        m1["H_err_matched_history"]["sem_delta_hz"],
        m2["matched_history_pop_mean"]["sem_delta_hz"],
        m2["matched_history_cv_readout"]["sem_delta_hz"],
        m3["matched_history_cv_readout"]["sem_delta_hz"],
    ]
    cols = ["#1f77b4", "#1f77b4", "#2ca02c", "#2ca02c", "#7f7f7f"]
    xc = np.arange(len(cats))
    ax.bar(xc, means, yerr=sems, capsize=3, color=cols, alpha=0.88)
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.5)
    ax.set_ylabel("Matched-History Global Delta (Hz)")
    ax.set_title(r"A. Assigned vs. Unassigned Plastic RNN ($n=8$)")

    ax = axes[1]
    seeds = np.arange(8)
    d_m2 = m2["matched_history_cv_readout"]["per_seed_deltas"]
    d_m3 = m3["matched_history_cv_readout"]["per_seed_deltas"]
    for i in range(8):
        ax.plot([0, 1], [d_m3[i], d_m2[i]], "o-", color="#2ca02c", alpha=0.75, lw=1.4)
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["M3 Static RNN", "M2 Plastic RNN"], fontsize=8.5)
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylabel("Cross-Validated Oddball Delta (Hz)")
    ax.set_title(r"B. Paired Plasticity Gain (+0.989 Hz, $p_{\mathrm{sf}}=0.0078$)")

    ax = axes[2]
    preds = ["stim_A", "local_alt", "global_oddball", "local_x_global"]
    p_lbls = ["Stim A", "Local Alt", "Global Odd", "Loc x Glob"]
    xp = np.arange(4)
    w3 = 0.25
    r2_m1 = [m1["H_err_partial_R2"][p] for p in preds]
    r2_m2 = [m2["per_neuron_partial_R2"][p]["mean"] for p in preds]
    r2_m3 = [m3["per_neuron_partial_R2"][p]["mean"] for p in preds]
    ax.bar(xp - w3, r2_m1, w3, color="#1f77b4", label="M1 H_err (assigned)")
    ax.bar(xp, r2_m2, w3, color="#2ca02c", label="M2 Plastic (per-neuron)")
    ax.bar(xp + w3, r2_m3, w3, color="#7f7f7f", label="M3 Static (per-neuron)")
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=7.8)
    ax.set_ylabel(r"Partial $R^2$")
    ax.set_ylim(0.0, 0.78)
    ax.set_title(r"C. Modular vs. Distributed Coding ($R^2$)")
    ax.legend(fontsize=7.2, loc="upper left")

    fig.savefig(FIX_FIG_DIR / "fig_g5_2_learned_vs_assigned_context_emergence.png", dpi=300)
    plt.close(fig)


def main() -> None:
    lansa = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    fix = json.loads(FIX_JSON.read_text(encoding="utf-8"))
    _make_lansa_p5_figures(lansa)
    _make_fixation_p5_figures(fix)
    print("GENERATED 4 PHASE 5 FIGURES -> OK")


if __name__ == "__main__":
    main()
