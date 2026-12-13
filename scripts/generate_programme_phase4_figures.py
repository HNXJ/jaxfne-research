#!/usr/bin/env python3
"""Generate 6 publication-grade 300-DPI Phase 4 figures from verified Phase 4 JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase4_v1.json"
FIX_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"

LANSA_FIG_DIR = ROOT / "docs" / "laminar_motif" / "figures"
FIX_FIG_DIR = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"


def _make_lansa_figures(data: dict) -> None:
    LANSA_FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = data["part1_ephaptic_positive_control_audit"]
    p2 = data["part2_quadratic_kappa_D_derivation"]
    p3 = data["part3_physiological_realizations"]

    # --- Figure L4.1: Ephaptic Positive-Control Audit ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300, constrained_layout=True)
    k_keys = [
        "kick_0.0pA", "kick_0.0001pA", "kick_0.01pA",
        "kick_1.0pA", "kick_10.0pA", "kick_100.0pA", "kick_10000.0pA",
    ]
    k_lbls = ["0", "1e-4", "1e-2", "1", "10", "100", "1e4"]
    kl = p1["kick_ladder_alpha0"]
    dv0 = [max(kl[k]["max_abs_dV_neuron0_500_505ms_mV"]["mean"], 1e-6) for k in k_keys]
    diffs_k = [kl[k]["n_spike_diffs_eval"]["mean"] for k in k_keys]
    vr_k = [kl[k]["van_rossum_norm"]["mean"] for k in k_keys]

    ax = axes[0]
    x = np.arange(len(k_keys))
    ax.bar(x, dv0, color="#1f77b4", alpha=0.85, label=r"$|\Delta V_0|$ (mV)")
    ax.set_yscale("log")
    ax.set_ylim(5e-7, 1.2e2)
    ax.set_xticks(x)
    ax.set_xticklabels(k_lbls, fontsize=8)
    ax.set_xlabel("Single-Neuron Kick Amplitude (pA)")
    ax.set_ylabel(r"$\max|\Delta V_0|$ (500–505 ms, mV)")
    ax.set_title("A. Membrane Perturbation & Threshold")
    ax.axhline(3.8e-6, color="#7f7f7f", ls="--", lw=1.0, label="float32 ULP")
    for xi, dk in zip(x, diffs_k):
        if dk > 0:
            lbl = f"{dk:.2f} diffs" if dk < 10 else f"{int(round(dk)):,} diffs"
            ax.text(xi, dv0[xi] * 1.45, lbl, ha="center", va="bottom", fontsize=7, color="#d62728", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left")

    e_keys = ["alpha_0.0", "alpha_0.01", "alpha_0.1", "alpha_1.0", "alpha_10.0", "alpha_50.0"]
    e_lbls = ["0", "0.01", "0.1", "1.0", "10", "50"]
    el = p1["eph1_ladder_zero_kick"]
    vr_e = [el[k]["van_rossum_norm"]["mean"] for k in e_keys]

    ax = axes[1]
    xe = np.arange(len(e_keys))
    ax.plot(xe, vr_e, "o-", color="#ff7f0e", lw=2.0, label="Ephaptic ladder (VR norm)")
    ax.plot(x, vr_k, "s--", color="#2ca02c", lw=1.5, label="Single-neuron kick (VR norm)")
    ax.set_xticks(x)
    ax.set_xticklabels(["0\n(0)", "0.01\n(1e-4)", "0.1\n(1e-2)", "1.0\n(1)", "10\n(10)", "50\n(100)", "—\n(1e4)"], fontsize=7.2)
    ax.set_xlabel(r"$\alpha_{\mathrm{eph}}$ (top) / Kick pA (bottom)")
    ax.set_ylabel("Normalized Van Rossum Distance")
    ax.set_title("B. Trajectory Decorrelation Saturation")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    ds_e = [el[k]["D_over_S_ab_herrera"]["mean"] for k in e_keys]
    ds_e_sem = [el[k]["D_over_S_ab_herrera"]["sem"] for k in e_keys]
    ds_k = [kl[k]["D_over_S_ab_herrera"]["mean"] for k in k_keys]
    ax.errorbar(xe, ds_e, yerr=ds_e_sem, fmt="o-", color="#9467bd", capsize=3, lw=2.0, label=r"$\alpha_{\mathrm{eph}}$ sweep")
    ax.axhline(ds_k[-1], color="#2ca02c", ls="--", lw=1.5, label=f"10,000 pA kick ({ds_k[-1]:.2f})")
    ax.axhline(1.0, color="#7f7f7f", ls=":", lw=1.0)
    ax.set_xticks(xe)
    ax.set_xticklabels(e_lbls, fontsize=8)
    ax.set_xlabel(r"Ephaptic Coupling $\alpha_{\mathrm{eph}}$")
    ax.set_ylabel(r"Herrera $D/S_{\alpha\beta}$")
    ax.set_ylim(0.8, 1.8)
    ax.set_title("C. Macroscopic Functional Invariance")
    ax.legend(fontsize=7.5, loc="upper right")

    fig.savefig(LANSA_FIG_DIR / "fig_l4_1_ephaptic_positive_control_audit.png", dpi=300)
    plt.close(fig)

    # --- Figure L4.2: Quadratic kappa_D Derivation & Cancellation ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300, constrained_layout=True)
    kc = p2["kappa_curves"]
    k_ord = sorted(kc.keys(), key=lambda s: float(s.split("_")[1]))
    kvals = [float(s.split("_")[1]) for s in k_ord]
    r_full = [kc[k]["full_r_ab"]["mean"] for k in k_ord]
    r_full_sem = [kc[k]["full_r_ab"]["sem"] for k in k_ord]
    r_amp = [kc[k]["amp_only_no_cross_r_ab"]["mean"] for k in k_ord]
    r_fixc = [kc[k]["fixed_cross_r_ab"]["mean"] for k in k_ord]

    ax = axes[0]
    ax.errorbar(kvals, r_full, yerr=r_full_sem, fmt="o-", color="#1f77b4", lw=2.0, capsize=3, label="Full quadratic")
    ax.plot(kvals, r_amp, "s--", color="#d62728", lw=1.6, label="Amp-only (no cross)")
    ax.plot(kvals, r_fixc, "^:", color="#2ca02c", lw=1.6, label="Fixed cross-spectrum")
    ax.axhline(0.0, color="#7f7f7f", ls=":", lw=1.0)
    ax.set_xlabel(r"Deep Current Scaling $\kappa_D$")
    ax.set_ylabel(r"V1 LFP $r_{\alpha\beta}$")
    ax.set_title(f"A. Exact Quadratic Closure (err={p2['max_quad_closure_rel_err']:.1e})")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    f_non = [kc[k]["frac_nonD_ab"]["mean"] for k in k_ord]
    f_2k = [kc[k]["frac_2k_cross_ab"]["mean"] for k in k_ord]
    f_k2 = [kc[k]["frac_k2_D_ab"]["mean"] for k in k_ord]
    ax.plot(kvals, f_non, "o-", color="#7f7f7f", lw=1.8, label=r"$\kappa_D^0$ non-D")
    ax.plot(kvals, f_2k, "s-", color="#ff7f0e", lw=1.8, label=r"$2\kappa_D$ cross")
    ax.plot(kvals, f_k2, "^-", color="#9467bd", lw=1.8, label=r"$\kappa_D^2$ deep")
    ax.axhline(0.0, color="#000000", ls=":", lw=0.8)
    ax.set_xlabel(r"Deep Current Scaling $\kappa_D$")
    ax.set_ylabel("Fraction of Total V1 Alpha/Beta Power")
    ax.set_title("B. Quadratic Power Budget Fractions")
    ax.legend(fontsize=7.5, loc="center right")

    ax = axes[2]
    d_non = [kc[k]["deep_ab_nonD"]["mean"] / 1e4 for k in k_ord]
    d_2k = [kc[k]["deep_ab_2k_cross"]["mean"] / 1e4 for k in k_ord]
    d_k2 = [kc[k]["deep_ab_k2_D"]["mean"] / 1e4 for k in k_ord]
    s_2k = [kc[k]["sup_ab_2k_cross"]["mean"] / 1e4 for k in k_ord]
    ax.plot(kvals, d_k2, "o-", color="#9467bd", lw=1.8, label=r"Deep $\kappa_D^2$ ($\times 10^4$)")
    ax.plot(kvals, d_2k, "s-", color="#ff7f0e", lw=1.8, label=r"Deep $2\kappa_D$ cross")
    ax.plot(kvals, s_2k, "^--", color="#d62728", lw=1.8, label=r"Sup $2\kappa_D$ cross")
    ax.plot(kvals, d_non, "d:", color="#7f7f7f", lw=1.5, label=r"Deep $\kappa_D^0$ non-D")
    ax.axhline(0.0, color="#000000", ls=":", lw=0.8)
    ax.set_xlabel(r"Deep Current Scaling $\kappa_D$")
    ax.set_ylabel(r"Band Power ($\times 10^4$ a.u.)")
    ax.set_title("C. Deep vs. Superficial Cross-Terms")
    ax.legend(fontsize=7.5, loc="upper left")

    fig.savefig(LANSA_FIG_DIR / "fig_l4_2_quadratic_kappa_and_cancellation.png", dpi=300)
    plt.close(fig)

    # --- Figure L4.3: Physiological Deep Realizations ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=300, constrained_layout=True)
    froz = p3["frozen_H3_realizations"]
    r_keys = [
        "P0_baseline_K_V1_macaque",
        "P1_stellate_L4_and_thick_tufted_L5",
        "P2_distal_apical_tuft_targeting_D",
        "P3_chen2023_excitatory_composition",
        "P4_combined_physiological_P1_P2_P3",
        "P4_sensitivity_D_plus15pct",
        "P4_sensitivity_D_minus15pct",
    ]
    r_lbls = ["P0\nBase", "P1\nMorph", "P2\nTuft", "P3\nChen23", "P4\nComb", "P4\n+15%D", "P4\n-15%D"]
    ab_m = [froz[k]["V1_r_ab"]["mean"] for k in r_keys]
    ab_s = [froz[k]["V1_r_ab"]["sem"] for k in r_keys]
    gm_m = [froz[k]["V1_r_gm40"]["mean"] for k in r_keys]
    gm_s = [froz[k]["V1_r_gm40"]["sem"] for k in r_keys]

    xr = np.arange(len(r_keys))
    w = 0.36
    ax = axes[0]
    ax.bar(xr - w / 2, ab_m, w, yerr=ab_s, capsize=2.5, color="#1f77b4", label=r"$r_{\alpha\beta}$")
    ax.bar(xr + w / 2, gm_m, w, yerr=gm_s, capsize=2.5, color="#ff7f0e", label=r"$r_{\gamma}$")
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.5)
    ax.set_ylabel("V1 LFP Template Correlation")
    ax.set_ylim(-1.05, 1.05)
    ax.set_title("A. Frozen H3 Physiological Realizations")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    ds_m = [froz[k]["ds_ab"]["mean"] for k in r_keys]
    sd_m = [froz[k]["sd_gm40"]["mean"] for k in r_keys]
    ax.bar(xr - w / 2, ds_m, w, color="#9467bd", label=r"LFP $D/S_{\alpha\beta}$")
    ax.bar(xr + w / 2, sd_m, w, color="#2ca02c", label=r"LFP $S/D_{\gamma}$")
    ax.axhline(1.0, color="#7f7f7f", ls="--", lw=1.0)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.5)
    ax.set_ylabel("Extracellular Laminar Power Ratio")
    ax.set_title("B. Kirchhoff-Conserved Power Ratios")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[2]
    p5 = p3["P5_live_deep_slow_rec"]
    p5_lbls = [r"Spike $D/S_{\alpha\beta}$", r"Spike $M/D_{\gamma}$", r"P0 $r_{\alpha\beta}$", r"P0 $r_{\gamma}$", r"P4 $r_{\alpha\beta}$", r"P4 $r_{\gamma}$"]
    p5_vals = [
        p5["D_over_S_ab_herrera"]["mean"],
        p5["M_over_D_gm50_80_herrera"]["mean"],
        p5["P0_V1_r_ab"]["mean"],
        p5["P0_V1_r_gm40"]["mean"],
        p5["P4_V1_r_ab"]["mean"],
        p5["P4_V1_r_gm40"]["mean"],
    ]
    p5_errs = [
        p5["D_over_S_ab_herrera"]["sem"],
        p5["M_over_D_gm50_80_herrera"]["sem"],
        p5["P0_V1_r_ab"]["sem"],
        p5["P0_V1_r_gm40"]["sem"],
        p5["P4_V1_r_ab"]["sem"],
        p5["P4_V1_r_gm40"]["sem"],
    ]
    cols = ["#7f7f7f", "#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c"]
    xp5 = np.arange(len(p5_lbls))
    ax.bar(xp5, p5_vals, yerr=p5_errs, capsize=3, color=cols, alpha=0.88)
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(xp5)
    ax.set_xticklabels(p5_lbls, fontsize=7.5, rotation=20, ha="right")
    ax.set_ylabel("Ratio / Correlation")
    ax.set_title(r"C. Live P5 Slow Recurrence ($\tau_{\mathrm{AMPA}}=6$ ms)")

    fig.savefig(LANSA_FIG_DIR / "fig_l4_3_physiological_deep_realizations.png", dpi=300)
    plt.close(fig)


def _make_fixation_figures(data: dict) -> None:
    FIX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    pa = data["partA_stability_and_T2_adaptive"]
    pb = data["partB_continuous_unsignaled_reversal"]
    pc = data["partC_unified_960r_closed_loop"]

    # --- Figure G4.1: Stability Boundaries & Plant-Agnostic T2 Adaptation ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)
    sb = pa["stability_boundaries"]["regimes"]
    sb_keys = [
        "beta0.50_m1.0_d0ms", "beta0.05_m1.0_d0ms", "beta0.10_m2.0_d0ms",
        "beta0.15_m1.0_d40ms", "beta0.15_m1.0_d80ms", "beta0.15_m1.0_d120ms",
    ]
    sb_lbls = [r"$\beta=.50$", r"$\beta=.05$", r"$m=2$", r"40 ms", r"80 ms", r"120 ms"]
    xs = np.arange(len(sb_keys))
    w = 0.26
    ax = axes[0]
    ax.bar(xs - w, [sb[k]["P_only_stable_frac"] for k in sb_keys], w, color="#7f7f7f", label="P-only")
    ax.bar(xs, [sb[k]["T1_halfwave_stable_frac"] for k in sb_keys], w, color="#ff7f0e", label="T1 half-wave")
    ax.bar(xs + w, [sb[k]["T2_fullwave_stable_frac"] for k in sb_keys], w, color="#1f77b4", label="T2 ON/OFF")
    ax.set_xticks(xs)
    ax.set_xticklabels(sb_lbls, fontsize=7.5)
    ax.set_ylabel("Stable Gain-Grid Fraction (PM > 5°)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title(r"A. Nyquist Stability ($\tau_{\mathrm{crit}}$: P=55 vs T2=200 ms)")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1]
    myo = pa["myopic_unconstrained_T2_diagnostic"]
    wsum = pa["learned_W_t2_summary"]
    m_lbls = ["Myopic\n(b=0.50)", "Myopic\n(b=0.05)", "Push-Pull\nW_pos", "Push-Pull\nW_on", "Push-Pull\nW_off"]
    m_vals = [myo["beta0.50_valid_reward_rate"], myo["beta0.05_valid_reward_rate"], wsum["mean_w_pos"], wsum["mean_w_on"], wsum["mean_w_off"]]
    m_cols = ["#d62728", "#d62728", "#1f77b4", "#2ca02c", "#9467bd"]
    xm = np.arange(len(m_lbls))
    ax.bar(xm, m_vals, color=m_cols, alpha=0.88)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls, fontsize=7.5)
    ax.set_ylabel("Valid Reward Rate / Mean Weight")
    ax.set_title("B. Myopic Failure vs. Push-Pull T2 Weights")

    ax = axes[2]
    reg = pa["plant_agnostic_T2_vs_baselines"]
    r_keys = ["beta0.50_m1.0_d0ms", "beta0.05_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"]
    r_lbls = [r"$\beta=.50$", r"$\beta=.05$", r"$\beta=0$", r"$m=2$", r"40 ms"]
    xr = np.arange(len(r_keys))
    w4 = 0.19
    ax.bar(xr - 1.5 * w4, [reg[k]["Best_Position_only_P"]["valid_reward_rate"] for k in r_keys], w4, color="#7f7f7f", label="Best P")
    ax.bar(xr - 0.5 * w4, [reg[k]["Learned_T1_B6_spiking"]["valid_reward_rate"] for k in r_keys], w4, color="#ff7f0e", label="T1+B6")
    ax.bar(xr + 0.5 * w4, [reg[k]["T2_ON_OFF_Adaptive"]["valid_reward_rate"] for k in r_keys], w4, color="#1f77b4", label="T2 ON/OFF")
    ax.bar(xr + 1.5 * w4, [reg[k]["Matched_Linear_PD_oracle_ref"]["valid_reward_rate"] for k in r_keys], w4, color="#2ca02c", label="PD oracle")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.5)
    ax.set_ylabel("Valid Reward Rate (n=30)")
    ax.set_ylim(0.0, 1.12)
    ax.set_title(r"C. Zero-Shot Plant-Agnostic T2 ($k_v=0$)")
    ax.legend(fontsize=7.2, loc="upper right", ncol=2)

    fig.savefig(FIX_FIG_DIR / "fig_g4_1_stability_boundaries_and_t2_adaptation.png", dpi=300)
    plt.close(fig)

    # --- Figure G4.2: Continuous Unsignaled Reversal & Functional Identity ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)
    intact = pb["Intact_Continuous_Stream"]
    m_curve = np.asarray(intact["m_ctx_curve_240"], dtype=np.float64)
    trials = np.arange(1, 241)

    ax = axes[0]
    ax.plot(trials, m_curve[:, 0], color="#d62728", lw=1.8, label=r"$m_{\mathrm{ctx, alt}}$ (AAAB)")
    ax.plot(trials, m_curve[:, 1], color="#1f77b4", lw=1.8, label=r"$m_{\mathrm{ctx, rep}}$ (AAAA)")
    ax.axvline(80, color="#000000", ls="--", lw=1.1, label="Unsignaled flip (t=80)")
    ax.axvline(160, color="#7f7f7f", ls=":", lw=1.1, label="RRRR start (t=160)")
    lag = intact["reversal_crossover_lag_trials"]
    ax.annotate(f"lag={lag}", xy=(80 + lag, 0.5), xytext=(98, 0.25),
                arrowprops=dict(arrowstyle="->", color="#000000", lw=1.0), fontsize=8, fontweight="bold")
    ax.set_xlabel("Continuous Trial Index (Zero Block Resets)")
    ax.set_ylabel("Context Belief $m_{\\mathrm{ctx}}$")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("A. Continuous Unsignaled Reversal")
    ax.legend(fontsize=7.2, loc="center right")

    ax = axes[1]
    streams = ["Intact_Continuous_Stream", "Context_Input_Removed", "TopDown_Ablated"]
    s_lbls = ["Intact", "Ctx Removed", "TD Ablated"]
    pools = ["V1_E", "H_seq", "H_err"]
    p_cols = ["#7f7f7f", "#ff7f0e", "#1f77b4"]
    x_s = np.arange(len(streams))
    ws = 0.25
    for pi, pl in enumerate(pools):
        means = [pb[st]["matched_history_control"][pl]["pooled_matched_history"]["mean_delta_hz"] for st in streams]
        sems = [pb[st]["matched_history_control"][pl]["pooled_matched_history"]["sem_delta_hz"] for st in streams]
        ax.bar(x_s + (pi - 1) * ws, means, ws, yerr=sems, capsize=2.5, color=p_cols[pi], label=pl)
    ax.axhline(0.0, color="#000000", ls=":", lw=0.9)
    ax.set_xticks(x_s)
    ax.set_xticklabels(s_lbls, fontsize=8)
    ax.set_ylabel(r"Matched-History Global $\Delta$ Rate (Hz)")
    ax.set_title(r"B. Matched-History Inference ($n=8$, $p_{\mathrm{sf}}=0.0078$)")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    fpools = ["V1_E", "H_alt", "H_rep", "H_seq", "H_err"]
    preds = ["stim_A", "local_alt", "global_oddball", "local_x_global"]
    p_lbls = ["Stim A", "Local Alt", "Global Odd", "Loc x Glob"]
    mat = np.array([[intact["functional_identity_matrix"][fp]["partial_R2"][pr] for pr in preds] for fp in fpools])
    im = ax.imshow(mat, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(preds)))
    ax.set_xticklabels(p_lbls, fontsize=7.5, rotation=20, ha="right")
    ax.set_yticks(np.arange(len(fpools)))
    ax.set_yticklabels(fpools, fontsize=8)
    for i in range(len(fpools)):
        for j in range(len(preds)):
            val = mat[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.5, color="white" if val < 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"Partial $R^2$")
    ax.set_title(r"C. Data-Driven Functional Identity ($R^2$)")

    fig.savefig(FIX_FIG_DIR / "fig_g4_2_unsignaled_reversal_and_functional_identity.png", dpi=300)
    plt.close(fig)

    # --- Figure G4.3: Unified Closed-Loop 960r & 2x2 Ablations ---
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=300, constrained_layout=True)
    ba, bb, br = pc["Block_A_480r"], pc["Block_B_480r"], pc["RRRR_120"]

    ax = axes[0]
    b_lbls = ["Block A\n(480/573)", "Block B\n(480/584)", "RRRR\n(101/120)"]
    xb = np.arange(3)
    rews = [ba["rewards"], bb["rewards"], br["rewards"]]
    acqs = [ba["acq_failures"], bb["acq_failures"], br["acq_failures"]]
    brks = [ba["hold_breaks"], bb["hold_breaks"], br["hold_breaks"]]
    ax.bar(xb, rews, color="#2ca02c", label="Valid Rewards")
    ax.bar(xb, acqs, bottom=rews, color="#ff7f0e", label="Acq Failures")
    ax.bar(xb, brks, bottom=np.array(rews) + np.array(acqs), color="#d62728", label="Hold Breaks")
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls, fontsize=8)
    ax.set_ylabel("Trial Count (err=0)")
    ax.set_title(f"A. Unified 960/960 GLO Conservation")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1]
    xp = np.arange(3)
    wp = 0.35
    odd_a = [ba["V1_E_odd_minus_std_hz"], ba["H_seq_odd_minus_std_hz"], ba["H_err_odd_minus_std_hz"]]
    odd_b = [bb["V1_E_odd_minus_std_hz"], bb["H_seq_odd_minus_std_hz"], bb["H_err_odd_minus_std_hz"]]
    ax.bar(xp - wp / 2, odd_a, wp, color="#1f77b4", label="Block A (AAAA-AAAB)")
    ax.bar(xp + wp / 2, odd_b, wp, color="#9467bd", label="Block B (BBBB-BBBA)")
    ax.set_xticks(xp)
    ax.set_xticklabels([r"$\mathrm{V1\_E}$", r"$\mathrm{H}_{\mathrm{seq}}$", r"$\mathrm{H}_{\mathrm{err}}$"], fontsize=8.5)
    ax.set_ylabel("Oddball - Standard Rate (Hz)")
    ax.set_title(f"B. Live Spiking Oddball (|d_r|={abs(ba['p4_rad_A_vs_B_diff']):.4f})")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    ab = pc["ablation_2x2_temporal_x_context"]
    conds = ["P_only_no_ctx", "P_only_with_ctx", "T2_no_ctx", "T2_with_ctx"]
    c_lbls = ["P\nno ctx", "P\n+ctx", "T2\nno ctx", "T2\n+ctx"]
    xc = np.arange(4)
    v50 = [ab["beta_0.5"][c]["valid_reward_rate"] for c in conds]
    v05 = [ab["beta_0.05"][c]["valid_reward_rate"] for c in conds]
    ax.bar(xc - wp / 2, v50, wp, color="#1f77b4", label=r"$\beta=0.50$")
    ax.bar(xc + wp / 2, v05, wp, color="#ff7f0e", label=r"$\beta=0.05$")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=8)
    ax.set_ylabel("Valid Reward Rate")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("C. 2x2 Temporal x Context Behavioral Ablation")
    ax.legend(fontsize=7.5, loc="upper left")

    fig.savefig(FIX_FIG_DIR / "fig_g4_3_unified_closed_loop_960r_and_ablations.png", dpi=300)
    plt.close(fig)


def main() -> None:
    lansa_data = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    fix_data = json.loads(FIX_JSON.read_text(encoding="utf-8"))
    _make_lansa_figures(lansa_data)
    _make_fixation_figures(fix_data)
    print("GENERATED 6 PHASE 4 FIGURES -> OK")


if __name__ == "__main__":
    main()
