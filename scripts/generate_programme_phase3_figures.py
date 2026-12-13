#!/usr/bin/env python3
"""Generate the 6 human-facing Phase 3 figures for G-LANSA and G-FIXATION-GLO."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LANSA_P3 = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase3_v1.json"
GLO_P3 = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_2025_v1.json"

OUT_LANSA_DIR = ROOT / "docs" / "laminar_motif" / "figures"
OUT_GLO_DIR = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 180,
})


def _plot_lansa_phase3(data: dict) -> None:
    OUT_LANSA_DIR.mkdir(parents=True, exist_ok=True)
    p1 = data["part1_frozen_decomposition"]
    p2 = data["part2_eph1_10pt_sweep"]
    chaos = data["part2_chaos_control_1e4pA_kick"]

    # --- Fig L3-1: Spectral/Operator Decomposition & Counterfactuals ---
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), constrained_layout=True)

    # Panel A: D0 (Diag) vs D1 (Mag0) vs P_mean_K vs P_endog
    stages = ["D0\nDiag Power", "D1\nMag (Zero Phase)", "P_mean_K\nFull Complex", "P_endog\nHeterog. LFP"]
    keys = ["D0_diag", "D1_mag0", "P_mean_K", "P_endog"]
    ab_m = [p1[f"{k}_V1_r_ab"]["mean"] for k in keys]
    ab_s = [p1[f"{k}_V1_r_ab"]["sem"] for k in keys]
    gm_m = [
        p1["D0_diag_V1_r_gm40"]["mean"],
        p1["D1_mag0_V1_r_gm40"]["mean"],
        p1["P_endog_V1_r_gm40"]["mean"],  # fallback if P_mean_K_gm40 not saved separately
        p1["P_endog_V1_r_gm40"]["mean"],
    ]
    gm_s = [
        p1["D0_diag_V1_r_gm40"]["sem"],
        p1["D1_mag0_V1_r_gm40"]["sem"],
        p1["P_endog_V1_r_gm40"]["sem"],
        p1["P_endog_V1_r_gm40"]["sem"],
    ]
    x = np.arange(4)
    axes[0, 0].bar(x[:3] - 0.18, ab_m[:3], 0.34, yerr=ab_s[:3], capsize=3, color="#7c3aed", label=r"V1 LFP $r_{\alpha\beta}$")
    axes[0, 0].bar(x[3] - 0.18, ab_m[3], 0.34, yerr=ab_s[3], capsize=3, color="#7c3aed")
    axes[0, 0].bar(x[[0, 1, 3]] + 0.18, [gm_m[0], gm_m[1], gm_m[3]], 0.34, yerr=[gm_s[0], gm_s[1], gm_s[3]], capsize=3, color="#0891b2", label=r"V1 LFP $r_{\gamma}$")
    axes[0, 0].axhline(0.0, color="#334155", lw=0.8)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(stages)
    axes[0, 0].set_ylim(-0.35, 0.68)
    axes[0, 0].set_ylabel("Kirchhoff V1 LFP Correlation")
    axes[0, 0].set_title(f"A. Cross-Spectral Decomposition (closure err={p1['max_closure_rel_err']:.1e})")
    axes[0, 0].legend(loc="upper right")

    # Panel B: Phase-cancellation & Dispersion Fractions
    metrics_b = ["D2 / D0\nPower", "D2 / D1\nPower", "Morphology\nDispersion", "E–I Cross\nCancel"]
    vals_ab = [
        p1["phase_cancel_ratio_D2_over_D0_ab"]["mean"],
        p1["phase_cancel_ratio_D2_over_D1_ab"]["mean"],
        p1["dispersion_frac_ab"]["mean"],
        p1["EI_cross_cancel_frac_ab"]["mean"],
    ]
    vals_gm = [
        p1["phase_cancel_ratio_D2_over_D0_gm40"]["mean"],
        p1["phase_cancel_ratio_D2_over_D1_gm40"]["mean"],
        p1["dispersion_frac_gm40"]["mean"],
        p1["EI_cross_cancel_frac_gm40"]["mean"],
    ]
    xb = np.arange(4)
    axes[0, 1].bar(xb - 0.18, vals_ab, 0.34, color="#dc2626", label=r"$\alpha/\beta$ (10–30 Hz)")
    axes[0, 1].bar(xb + 0.18, vals_gm, 0.34, color="#16a34a", label=r"$\gamma$ (40–100 Hz)")
    axes[0, 1].axhline(0.0, color="#334155", lw=0.7)
    axes[0, 1].axhline(1.0, color="#64748b", ls="--", lw=0.7)
    axes[0, 1].set_xticks(xb)
    axes[0, 1].set_xticklabels(metrics_b)
    axes[0, 1].set_ylabel("Ratio / Fraction")
    axes[0, 1].set_title("B. Phase Cancellation, Dispersion & E–I Cross-Terms")
    axes[0, 1].legend(loc="upper right")

    # Panel C: Counterfactual Deep Amplitude Scaling kappa_D
    kappas = [1, 2, 4, 8]
    kkeys = [f"kappa_{k}" for k in kappas]
    axes[1, 0].errorbar(kappas, [p1["counterfactual_kappa_D"][k]["V1_r_ab"]["mean"] for k in kkeys],
                        yerr=[p1["counterfactual_kappa_D"][k]["V1_r_ab"]["sem"] for k in kkeys], fmt="s-", color="#7c3aed", capsize=3, label=r"$r_{\alpha\beta}$")
    axes[1, 0].errorbar(kappas, [p1["counterfactual_kappa_D"][k]["V1_r_gm40"]["mean"] for k in kkeys],
                        yerr=[p1["counterfactual_kappa_D"][k]["V1_r_gm40"]["sem"] for k in kkeys], fmt="o-", color="#0891b2", capsize=3, label=r"$r_{\gamma}$")
    axes[1, 0].axhline(0.0, color="#334155", lw=0.7)
    axes[1, 0].set_xticks(kappas)
    axes[1, 0].set_xlabel(r"Frozen Deep Current Scale $\kappa_D$")
    axes[1, 0].set_ylabel("Kirchhoff V1 LFP Correlation")
    axes[1, 0].set_title("C. Frozen-Trajectory Deep Amplitude Counterfactual")
    axes[1, 0].legend(loc="best")

    # Panel D: Within-layer Coherence rho Counterfactual
    rhos = [0.0, 0.02, 0.05, 0.15, 0.30]
    rkeys = [f"rho_{r}" for r in rhos]
    axes[1, 1].errorbar(rhos, [p1["counterfactual_rho"][k]["V1_r_ab"]["mean"] for k in rkeys],
                        yerr=[p1["counterfactual_rho"][k]["V1_r_ab"]["sem"] for k in rkeys], fmt="s-", color="#7c3aed", capsize=3, label=r"$r_{\alpha\beta}$")
    axes[1, 1].errorbar(rhos, [p1["counterfactual_rho"][k]["V1_r_gm40"]["mean"] for k in rkeys],
                        yerr=[p1["counterfactual_rho"][k]["V1_r_gm40"]["sem"] for k in rkeys], fmt="o-", color="#0891b2", capsize=3, label=r"$r_{\gamma}$")
    axes[1, 1].axhline(0.0, color="#334155", lw=0.7)
    axes[1, 1].set_xlabel(r"Within-Layer Coherence $\rho$ ($M_{\mathrm{eff}}=500$)")
    axes[1, 1].set_ylabel("Kirchhoff V1 LFP Correlation")
    axes[1, 1].set_title("D. Frozen-Trajectory Within-Layer Coherence Sweep")
    axes[1, 1].legend(loc="best")

    fig.savefig(OUT_LANSA_DIR / "fig_l3_1_spectral_operator_decomp.png")
    plt.close(fig)

    # --- Fig L3-2: Current Components & Morphology Swaps ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    cnames = ["AMPA_ext", "AMPA_rec", "GABA_PV", "GABA_SST", "Exc_only", "Inh_only", "Full (H3)"]
    ckeys = ["AMPA_ext", "AMPA_rec", "GABA_PV", "GABA_SST", "Exc_only", "Inh_only"]
    cab_m = [p1["current_components"][k]["V1_r_ab"]["mean"] for k in ckeys] + [p1["P_endog_V1_r_ab"]["mean"]]
    cab_s = [p1["current_components"][k]["V1_r_ab"]["sem"] for k in ckeys] + [p1["P_endog_V1_r_ab"]["sem"]]
    cgm_m = [p1["current_components"][k]["V1_r_gm40"]["mean"] for k in ckeys] + [p1["P_endog_V1_r_gm40"]["mean"]]
    cgm_s = [p1["current_components"][k]["V1_r_gm40"]["sem"] for k in ckeys] + [p1["P_endog_V1_r_gm40"]["sem"]]
    xc = np.arange(len(cnames))
    axes[0].bar(xc - 0.18, cab_m, 0.34, yerr=cab_s, capsize=3, color="#7c3aed", label=r"$r_{\alpha\beta}$")
    axes[0].bar(xc + 0.18, cgm_m, 0.34, yerr=cgm_s, capsize=3, color="#0891b2", label=r"$r_{\gamma}$")
    axes[0].axhline(0.0, color="#334155", lw=0.8)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(cnames, rotation=20)
    axes[0].set_ylabel("Kirchhoff V1 LFP Correlation")
    axes[0].set_title("A. 4-Component Current Decomposition (Frozen H3)")
    axes[0].legend(loc="upper right")

    mnames = ["K_V1_macaque", "K_uniform_dipole", "K_deep_apical_extended", "K_sink_only_monopole", "K_synaptic_depth_proxy"]
    mlbls = ["V1 Macaque\nDipole", "Uniform\nDipole", "Extended\nDeep Apical", "Sink-Only\nMonopole", "Synaptic\nDepth Proxy"]
    xm = np.arange(len(mnames))
    axes[1].bar(xm - 0.18, [p1["morphology_swaps"][m]["V1_r_ab"]["mean"] for m in mnames], 0.34,
                yerr=[p1["morphology_swaps"][m]["V1_r_ab"]["sem"] for m in mnames], capsize=3, color="#7c3aed", label=r"$r_{\alpha\beta}$")
    axes[1].bar(xm + 0.18, [p1["morphology_swaps"][m]["V1_r_gm40"]["mean"] for m in mnames], 0.34,
                yerr=[p1["morphology_swaps"][m]["V1_r_gm40"]["sem"] for m in mnames], capsize=3, color="#0891b2", label=r"$r_{\gamma}$")
    axes[1].axhline(0.0, color="#334155", lw=0.8)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(mlbls)
    axes[1].set_ylabel("V1 LFP Correlation")
    axes[1].set_title("B. Observation-Operator Swaps on Frozen H3 Currents")
    axes[1].legend(loc="upper left")

    fig.savefig(OUT_LANSA_DIR / "fig_l3_2_morphology_and_current_components.png")
    plt.close(fig)

    # --- Fig L3-3: 10-Point Ephaptic Divergence vs Function ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    alphas = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    akeys = [f"alpha_{a}" for a in alphas]
    ax0 = axes[0]
    ax0_r = ax0.twinx()
    xa = np.arange(len(alphas))
    dv_m = [p2[k]["dV_eph_rms_D_mV"]["mean"] for k in akeys]
    vr_m = [p2[k]["van_rossum_dist"]["mean"] for k in akeys]
    vr_s = [p2[k]["van_rossum_dist"]["sem"] for k in akeys]
    ax0.errorbar(xa, vr_m, yerr=vr_s, fmt="o-", color="#2563eb", capsize=3, label="Van Rossum Dist (vs α=0)")
    ax0.axhline(chaos["van_rossum_dist"]["mean"], color="#64748b", ls=":", lw=1.2, label="1e-4 pA Chaos Control")
    ax0_r.plot(xa, dv_m, "s--", color="#dc2626", label=r"Deep $dV_{\mathrm{eph}}$ RMS (mV)")
    ax0.set_xticks(xa)
    ax0.set_xticklabels([str(a) for a in alphas], rotation=30)
    ax0.set_xlabel(r"Ephaptic Coupling Gain $\alpha_{\mathrm{eph}}$")
    ax0.set_ylabel("Microscopic Spike Divergence (VR)", color="#2563eb")
    ax0_r.set_ylabel("Deep Ephaptic RMS (mV)", color="#dc2626")
    ax0.set_title("A. Microscopic Trajectory Divergence & Polarization")
    l1, lb1 = ax0.get_legend_handles_labels()
    l2, lb2 = ax0_r.get_legend_handles_labels()
    ax0.legend(l1 + l2, lb1 + lb2, loc="center right")

    ds_m = [p2[k]["D_over_S_ab_herrera"]["mean"] for k in akeys]
    ds_s = [p2[k]["D_over_S_ab_herrera"]["sem"] for k in akeys]
    md_m = [p2[k]["M_over_D_gm50_80_herrera"]["mean"] for k in akeys]
    md_s = [p2[k]["M_over_D_gm50_80_herrera"]["sem"] for k in akeys]
    axes[1].errorbar(xa, ds_m, yerr=ds_s, fmt="s-", color="#dc2626", capsize=3, label=r"$D/S_{\alpha\beta}$ (10–30 Hz)")
    axes[1].errorbar(xa, md_m, yerr=md_s, fmt="o-", color="#16a34a", capsize=3, label=r"$M/D_{\gamma}$ (50–80 Hz)")
    axes[1].axhline(1.0, color="#334155", ls="--", lw=0.8)
    axes[1].set_xticks(xa)
    axes[1].set_xticklabels([str(a) for a in alphas], rotation=30)
    axes[1].set_xlabel(r"Ephaptic Coupling Gain $\alpha_{\mathrm{eph}}$")
    axes[1].set_ylabel("Macroscopic Herrera Layer Ratio")
    axes[1].set_title("B. Macroscopic Functional Stability Across α = 0..50")
    axes[1].legend(loc="upper right")

    fig.savefig(OUT_LANSA_DIR / "fig_l3_3_ephaptic_divergence_vs_function.png")
    plt.close(fig)


def _plot_glo_phase3(data: dict) -> None:
    OUT_GLO_DIR.mkdir(parents=True, exist_ok=True)
    pa = data["partA_5axis_demand_sweep"]
    pb = data["partB_8seed_spiking_hierarchy"]

    # --- Fig G3-1: 5-Axis Computational Demand Sweep + Low-Damp Trajectories ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), constrained_layout=True)

    def _plot_axis(ax, dict_obj: dict, keys: list[str], xlabels: list[str], xlabel: str, title: str) -> None:
        xp = np.arange(len(keys))
        p_best = [dict_obj[k]["Best_Position_only_P"]["valid_reward_rate"] * 100.0 for k in keys]
        t1_b6 = [dict_obj[k]["Learned_T1_B6_spiking"]["valid_reward_rate"] * 100.0 for k in keys]
        pd_ref = [dict_obj[k]["Matched_Linear_PD_oracle_ref"]["valid_reward_rate"] * 100.0 for k in keys]
        ax.plot(xp, pd_ref, "^--", color="#16a34a", label="Linear PD (oracle)")
        ax.plot(xp, t1_b6, "o-", color="#2563eb", lw=2.0, label="Learned T1+B6")
        ax.plot(xp, p_best, "s-", color="#f59e0b", lw=2.0, label="Best Pos-only P")
        ax.set_xticks(xp)
        ax.set_xticklabels(xlabels)
        ax.set_ylim(-5, 110)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Valid Reward Rate (%)")
        ax.set_title(title)

    ax1 = pa["axis1_plant_damping_W_lowdamp"]
    _plot_axis(axes[0, 0], ax1, ["beta_0.5", "beta_0.2", "beta_0.05", "beta_0.0"], ["0.50", "0.20", "0.05", "0.00"],
               r"Plant Damping $\beta$", "A. Axis 1: Plant Damping (W_lowdamp)")
    axes[0, 0].legend(loc="lower left", fontsize=7)

    ax2 = pa["axis2_inertia"]
    _plot_axis(axes[0, 1], ax2, ["mass_1.0", "mass_2.0", "mass_4.0"], ["1.0", "2.0", "4.0"],
               "Plant Inertia m (beta=0.10)", "B. Axis 2: Plant Inertia")

    ax3 = pa["axis3_sensory_delay"]
    _plot_axis(axes[0, 2], ax3, ["delay_0ms", "delay_40ms", "delay_80ms", "delay_120ms"], ["0", "40", "80", "120"],
               "Sensory Delay (ms, beta=0.15)", "C. Axis 3: Sensory Delay")

    ax4 = pa["axis4_disturbance_spectrum"]
    _plot_axis(axes[1, 0], ax4, ["white", "colored_OU_tau300ms", "narrowband_1p5Hz"], ["White", "OU 300ms", "1.5 Hz"],
               "Disturbance Spectrum (beta=0.10)", "D. Axis 4: Disturbance Spectrum")

    ax5 = pa["axis5_actuator_saturation"]
    _plot_axis(axes[1, 1], ax5, ["umax_6.0", "umax_3.0", "umax_1.5"], ["6.0", "3.0", "1.5"],
               r"Actuator Limit $u_{\max}$ (beta=0.10)", "E. Axis 5: Actuator Saturation")

    # Panel F: 2D Trajectory at beta=0.05
    trajs = ax1["beta_0.05"]["sample_trajectories"]
    th = np.linspace(0, 2 * np.pi, 100)
    axes[1, 2].plot(np.cos(th), np.sin(th), "k--", lw=1.0, label="Target (r=1)")
    for k, col, lbl in (
        ("Best_Position_only_P", "#f59e0b", "Best Pos-only P"),
        ("Learned_T1_B6_spiking", "#2563eb", "Learned T1+B6"),
        ("Matched_Linear_PD_oracle_ref", "#16a34a", "Linear PD (oracle)"),
    ):
        arr = np.asarray(trajs[k])
        axes[1, 2].plot(arr[:, 0], arr[:, 1], color=col, lw=1.5, label=lbl)
    axes[1, 2].set_xlim(-3.2, 3.2)
    axes[1, 2].set_ylim(-3.2, 3.2)
    axes[1, 2].set_aspect("equal")
    axes[1, 2].set_xlabel("x")
    axes[1, 2].set_ylabel("y")
    axes[1, 2].set_title(r"F. Low-Damping Trajectory ($\beta=0.05$)")
    axes[1, 2].legend(loc="upper right", fontsize=7)

    fig.savefig(OUT_GLO_DIR / "fig_g3_1_computational_demand_regimes.png")
    plt.close(fig)

    # --- Fig G3-2: 8-Seed Hierarchy PSTHs, Adaptation Control & Context Reversal ---
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.6), constrained_layout=True)
    t_bins = np.arange(27) * 20.0 + 10.0

    for ax, pool, title in (
        (axes[0, 0], "H_seq", "A. H_seq P4 PSTH (n=8 Dev Seeds, Physical A)"),
        (axes[0, 1], "H_err", "B. H_err Mismatch PSTH (n=8 Dev Seeds, Physical A)"),
    ):
        pd_p = pb["P1_Main_GLO"]["p4_psth_20ms"][pool]
        for cname, col, lbl in (
            ("AAAA", "#dc2626", "AAAA (Global Oddball)"),
            ("RRRR_AA", "#2563eb", "RRRR_AA (Matched Repeat)"),
            ("RRRR_BA", "#16a34a", "RRRR_BA (Matched Alt)"),
        ):
            mu = np.asarray(pd_p[cname]["mean"])
            sem = np.asarray(pd_p[cname]["sem"])
            ax.plot(t_bins, mu, color=col, lw=1.8, label=lbl)
            ax.fill_between(t_bins, mu - sem, mu + sem, color=col, alpha=0.2)
        ax.set_xlabel("Time in P4 (ms)")
        ax.set_ylabel("Firing Rate (Hz)")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=7.5)

    # Panel C: Adaptation Control (P1 vs P2 ContextFrozen)
    pools = ["V1_E", "H_seq", "H_err"]
    xp = np.arange(3)
    p1_go = [pb["P1_Main_GLO"]["contrasts"][p]["global_oddball_pooled"]["mean_delta_hz"] for p in pools]
    p1_go_s = [pb["P1_Main_GLO"]["contrasts"][p]["global_oddball_pooled"]["sem_delta_hz"] for p in pools]
    p2_go = [pb["P2_Adaptation_Control_ContextFrozen"]["contrasts"][p]["global_oddball_pooled"]["mean_delta_hz"] for p in pools]
    p2_go_s = [pb["P2_Adaptation_Control_ContextFrozen"]["contrasts"][p]["global_oddball_pooled"]["sem_delta_hz"] for p in pools]
    axes[1, 0].bar(xp - 0.18, p1_go, 0.34, yerr=p1_go_s, capsize=3, color="#dc2626", label="P1 Main GLO")
    axes[1, 0].bar(xp + 0.18, p2_go, 0.34, yerr=p2_go_s, capsize=3, color="#94a3b8", label="P2 Context-Frozen (STD only)")
    axes[1, 0].axhline(0.0, color="#334155", lw=0.8)
    axes[1, 0].set_xticks(xp)
    axes[1, 0].set_xticklabels(["V1_E", "H_seq", "H_err"])
    axes[1, 0].set_ylabel(r"Global Oddball $\Delta$ Rate (Hz)")
    axes[1, 0].set_title("C. Adaptation Control (Context-Frozen STD Only)")
    axes[1, 0].legend(loc="upper left")

    # Panel D: Identical-Sequence Context Reversal (P1 oddball vs P3 standard)
    rev = pb["P3_identical_sequence_reversal_contrasts"]
    r_a = [rev[p]["AAAA_odd_minus_std"]["mean_delta_hz"] for p in pools]
    r_as = [rev[p]["AAAA_odd_minus_std"]["sem_delta_hz"] for p in pools]
    r_p = [rev[p]["pooled_identical_seq_global"]["mean_delta_hz"] for p in pools]
    r_ps = [rev[p]["pooled_identical_seq_global"]["sem_delta_hz"] for p in pools]
    axes[1, 1].bar(xp - 0.18, r_a, 0.34, yerr=r_as, capsize=3, color="#7c3aed", label="AAAA (20% Odd - 80% Std)")
    axes[1, 1].bar(xp + 0.18, r_p, 0.34, yerr=r_ps, capsize=3, color="#0891b2", label="Pooled AAAA/BBBB Reversal")
    axes[1, 1].axhline(0.0, color="#334155", lw=0.8)
    axes[1, 1].set_xticks(xp)
    axes[1, 1].set_xticklabels(["V1_E", "H_seq", "H_err"])
    axes[1, 1].set_ylabel(r"Identical-Sequence $\Delta$ Rate (Hz)")
    axes[1, 1].set_title("D. Context Reversal (Identical Physical Sequence)")
    axes[1, 1].legend(loc="upper left")

    fig.savefig(OUT_GLO_DIR / "fig_g3_2_hierarchy_controls_and_reversals.png")
    plt.close(fig)

    # --- Fig G3-3: Causal Circuit Ablations & 8-Seed Power ---
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), constrained_layout=True)

    # Panel A: Causal Ablations (Intact P1 vs Ablate H context inh vs Ablate top-down H->V1)
    ab_int_go = [pb["P1_Main_GLO"]["contrasts"][p]["global_oddball_pooled"]["mean_delta_hz"] for p in pools]
    ab_ctx_go = [pb["P4_ablate_H_context_inh"]["contrasts"][p]["global_oddball_pooled"]["mean_delta_hz"] for p in pools]
    ab_td_go = [pb["P4_ablate_topdown_H_to_V1"]["contrasts"][p]["global_oddball_pooled"]["mean_delta_hz"] for p in pools]
    ab_int_s = [pb["P1_Main_GLO"]["contrasts"][p]["global_oddball_pooled"]["sem_delta_hz"] for p in pools]
    ab_ctx_s = [pb["P4_ablate_H_context_inh"]["contrasts"][p]["global_oddball_pooled"]["sem_delta_hz"] for p in pools]
    ab_td_s = [pb["P4_ablate_topdown_H_to_V1"]["contrasts"][p]["global_oddball_pooled"]["sem_delta_hz"] for p in pools]
    axes[0].bar(xp - 0.25, ab_int_go, 0.24, yerr=ab_int_s, capsize=3, color="#dc2626", label="Intact P1")
    axes[0].bar(xp, ab_ctx_go, 0.24, yerr=ab_ctx_s, capsize=3, color="#94a3b8", label="Ablate H Context Inh")
    axes[0].bar(xp + 0.25, ab_td_go, 0.24, yerr=ab_td_s, capsize=3, color="#2563eb", label="Ablate Top-Down H->V1")
    axes[0].axhline(0.0, color="#334155", lw=0.8)
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(["V1_E", "H_seq", "H_err"])
    axes[0].set_ylabel(r"Global Oddball $\Delta$ Rate (Hz)")
    axes[0].set_title("A. Causal Circuit Interventions (n=8 Dev Seeds)")
    axes[0].legend(loc="upper left")

    # Panel B: 8-Seed Per-Seed Strip Plot (Global Oddball, Reversal, Local Oddball in H_err & H_seq)
    strip_items = [
        ("H_seq\nGlobal Odd", pb["P1_Main_GLO"]["contrasts"]["H_seq"]["global_oddball_pooled"]),
        ("H_err\nGlobal Odd", pb["P1_Main_GLO"]["contrasts"]["H_err"]["global_oddball_pooled"]),
        ("H_seq\nReversal", pb["P3_identical_sequence_reversal_contrasts"]["H_seq"]["pooled_identical_seq_global"]),
        ("H_err\nReversal", pb["P3_identical_sequence_reversal_contrasts"]["H_err"]["pooled_identical_seq_global"]),
        ("V1_E\nLate Global", pb["P1_Main_GLO"]["contrasts"]["V1_E"]["global_oddball_late_window"]),
    ]
    xs = np.arange(len(strip_items))
    for idx_i, (lbl, obj) in enumerate(strip_items):
        vals = obj["per_seed_deltas"]
        axes[1].scatter(np.full(len(vals), idx_i) + np.linspace(-0.12, 0.12, len(vals)), vals, color="#2563eb", s=26, alpha=0.85, zorder=3)
        axes[1].errorbar(idx_i, obj["mean_delta_hz"], yerr=obj["sem_delta_hz"], fmt="D", color="#dc2626", capsize=4, zorder=4)
        axes[1].text(idx_i, obj["mean_delta_hz"] + obj["sem_delta_hz"] + 0.3, f"p_sf={obj['exact_sign_flip_p_two_sided']:.4f}", ha="center", va="bottom", fontsize=6.8)
    axes[1].axhline(0.0, color="#334155", ls="--", lw=0.8)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels([x[0] for x in strip_items])
    axes[1].set_ylabel(r"Per-Seed $\Delta$ Rate (Hz, n=8)")
    axes[1].set_title(r"B. 8-Seed Inference (floor $p_{\mathrm{sf}} = 2/256 = 0.0078$)")

    fig.savefig(OUT_GLO_DIR / "fig_g3_3_causal_ablations_and_8seed_power.png")
    plt.close(fig)


def main() -> None:
    lansa = json.loads(LANSA_P3.read_text(encoding="utf-8"))
    glo = json.loads(GLO_P3.read_text(encoding="utf-8"))
    _plot_lansa_phase3(lansa)
    _plot_glo_phase3(glo)
    print("Generated 6 Phase 3 figures successfully.")


if __name__ == "__main__":
    main()
