#!/usr/bin/env python3
"""Generate publication-grade figures for LANSA v2.9 strictly from sealed v2 Option A JSONs."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
EM_V2_JSON = ROOT / "results" / "lansa_emergence" / "emergence_e0_e4_v2_summary.json"
DIV_V2_JSON = ROOT / "results" / "lansa_divergence" / "proxy_lfp_divergence_and_raglio_v2_summary.json"
DECOMP_JSON = ROOT / "results" / "lansa_divergence" / "spectral_decomp_and_fir_controls_summary.json"

V29_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_9"
MAIN_FIG_DIR = V29_DIR / "figures"
SUPP_FIG_DIR = V29_DIR / "supplement_figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.4,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.1,
    "figure.titlesize": 11.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def make_fig3_emergence(em: dict) -> None:
    arms_order = ["E0", "E1", "E2", "E3", "E4"]
    arm_labels = ["E0\nUntrained", "E1\nBPTT", "E2\nHDP", "E3\nBPTT+VIP", "E4\nHDP+VIP"]
    arms = em["arms"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), constrained_layout=True)

    # Panel A: Rate error convergence
    ax = axes[0, 0]
    rate_errs = [arms[a]["baseline"]["mean_abs_log_rate_err"] for a in arms_order]
    colors_a = ["#7f8c8d", "#c0392b", "#2980b9", "#e67e22", "#16a085"]
    ax.bar(np.arange(len(arms_order)), rate_errs, color=colors_a, width=0.56, edgecolor="#222222", lw=0.7)
    for idx, val in enumerate(rate_errs):
        ax.text(idx, val + 0.010, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.annotate(
        "Operational BPTT (finite grads,\nΔlog_m > 0, 1 s noisy rollout)",
        xy=(1, rate_errs[1]),
        xytext=(1.55, 0.355),
        fontsize=7.0,
        color="#922b21",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )
    ax.set_xticks(np.arange(len(arms_order)))
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(0, 0.44)
    ax.set_ylabel("Mean |log(rate / target)|")
    ax.set_title("A. Spectrum-blind rate convergence (p_floor = 0, sync = 0.0)")

    # Panel B: Neuronal firing-rate SL correlations (mean +/- SD, n=3)
    ax = axes[0, 1]
    x = np.arange(len(arms_order))
    w = 0.20
    rab_base = [arms[a]["baseline"]["neuronal_sl_mean"]["r_ab"] for a in arms_order]
    rab_base_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_ab"] for a in arms_order]
    rgm_base = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in arms_order]
    rgm_base_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in arms_order]
    rab_ho = [arms[a]["held_out_1p5x"]["neuronal_sl_mean"]["r_ab"] for a in arms_order]
    rab_ho_sd = [arms[a]["held_out_1p5x"]["neuronal_sl_sd"]["r_ab"] for a in arms_order]
    rgm_ho = [arms[a]["held_out_1p5x"]["neuronal_sl_mean"]["r_gm_40_100"] for a in arms_order]
    rgm_ho_sd = [arms[a]["held_out_1p5x"]["neuronal_sl_sd"]["r_gm_40_100"] for a in arms_order]

    ax.bar(x - 1.5 * w, rab_base, yerr=rab_base_sd, width=w, capsize=2.2, color="#1f77b4", label=r"$r_{\alpha\beta}$ base", error_kw=dict(lw=0.8))
    ax.bar(x - 0.5 * w, rab_ho, yerr=rab_ho_sd, width=w, capsize=2.2, color="#7fb3d5", label=r"$r_{\alpha\beta}$ 1.5x", error_kw=dict(lw=0.8))
    ax.bar(x + 0.5 * w, rgm_base, yerr=rgm_base_sd, width=w, capsize=2.2, color="#d62728", label=r"$r_\gamma$ base (40-100 Hz)", error_kw=dict(lw=0.8))
    ax.bar(x + 1.5 * w, rgm_ho, yerr=rgm_ho_sd, width=w, capsize=2.2, color="#f1948a", label=r"$r_\gamma$ 1.5x (40-100 Hz)", error_kw=dict(lw=0.8))
    ax.axhline(0.60, color="#2c3e50", ls="--", lw=1.0, label="Full SL threshold (0.60)")
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(-1.42, 1.08)
    ax.set_ylabel("Neuronal SL correlation (mean ± SD, n=3)")
    ax.set_title("B. Neuronal firing-rate SL: partial gamma, no full emergence")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95)

    # Panel C: Signal-class separation on E0-E4 (corrected gt200 at z=-0.80 mm)
    ax = axes[1, 0]
    w2 = 0.16
    rws_rab = [arms[a]["baseline"]["synaptic_proxy_rws_mean"]["r_ab"] for a in arms_order]
    lfp_uni = [arms[a]["baseline"]["physical_lfp_mean"]["unipolar_inf"]["r_ab"] for a in arms_order]
    lfp_gt = [arms[a]["baseline"]["physical_lfp_mean"]["ref_guide_tube_200um"]["r_ab"] for a in arms_order]
    lfp_pia = [arms[a]["baseline"]["physical_lfp_mean"]["ref_pia_0um"]["r_ab"] for a in arms_order]

    ax.bar(x - 2.0 * w2, rab_base, width=w2, color="#34495e", label="Neuronal rate")
    ax.bar(x - 1.0 * w2, rws_rab, width=w2, color="#27ae60", label="RWS synaptic proxy")
    ax.bar(x + 0.0 * w2, lfp_uni, width=w2, color="#8e44ad", label="LFP unipolar")
    ax.bar(x + 1.0 * w2, lfp_gt, width=w2, color="#e67e22", label="LFP 200 um (z=-0.80)")
    ax.bar(x + 2.0 * w2, lfp_pia, width=w2, color="#f39c12", label="LFP 0 um pia")
    ax.axhline(0.60, color="#2c3e50", ls="--", lw=1.0)
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(-1.10, 0.90)
    ax.set_ylabel(r"Alpha/beta profile correlation $r_{\alpha\beta}$")
    ax.set_title("C. Signal-class divergence (corrected gt200 at z=-0.80 mm)")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95)

    # Panel D: Causal perturbations (L4-only kinetic swap, VIP & PV silencing)
    ax = axes[1, 1]
    pert_arms = ["E1", "E2", "E3", "E4"]
    px = np.arange(len(pert_arms))
    wp = 0.19
    rgm_b = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    rgm_b_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    rgm_swap = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    rgm_swap_sd = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    rgm_vip = [
        arms[a]["perturbations"]["vip_silence"]["neuronal_sl_mean"]["r_gm_40_100"] if "vip_silence" in arms[a]["perturbations"] else np.nan
        for a in pert_arms
    ]
    rgm_vip_sd = [
        arms[a]["perturbations"]["vip_silence"]["neuronal_sl_sd"]["r_gm_40_100"] if "vip_silence" in arms[a]["perturbations"] else np.nan
        for a in pert_arms
    ]
    rab_pv = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_mean"]["r_ab"] for a in pert_arms]
    rab_pv_sd = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_sd"]["r_ab"] for a in pert_arms]

    ax.bar(px - 1.5 * wp, rgm_b, yerr=rgm_b_sd, width=wp, capsize=2.2, color="#d62728", label=r"Baseline $r_\gamma$", error_kw=dict(lw=0.8))
    ax.bar(px - 0.5 * wp, rgm_swap, yerr=rgm_swap_sd, width=wp, capsize=2.2, color="#e67e22", label=r"L4-only swap $r_\gamma$", error_kw=dict(lw=0.8))
    for i in range(len(pert_arms)):
        if not np.isnan(rgm_vip[i]):
            ax.bar(px[i] + 0.5 * wp, rgm_vip[i], yerr=rgm_vip_sd[i], width=wp, capsize=2.2, color="#16a085",
                   label=r"VIP silence $r_\gamma$" if i == 2 else None, error_kw=dict(lw=0.8))
    ax.bar(px + 1.5 * wp, rab_pv, yerr=rab_pv_sd, width=wp, capsize=2.2, color="#2980b9", label=r"PV silence $r_{\alpha\beta}$", error_kw=dict(lw=0.8))
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.set_xticks(px)
    ax.set_xticklabels(["E1 (BPTT)", "E2 (HDP)", "E3 (BPTT+VIP)", "E4 (HDP+VIP)"])
    ax.set_ylim(-1.32, 1.05)
    ax.set_ylabel("Perturbed SL correlation (mean ± SD, n=3)")
    ax.set_title("D. Causal perturbations: L4-only swap, VIP & PV silencing")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle("Spectrum-blind physiological optimization (E0-E4, v2): homeostasis without full SL emergence", fontsize=11.0, fontweight="bold")
    fig.savefig(MAIN_FIG_DIR / "fig3_spectrum_blind_emergence.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_divergence(div: dict, decomp: dict) -> None:
    b1 = div["part_b1_frozen_7rung"]["rungs"]
    b2 = div["part_b2_currents_and_raglio"]
    p1 = decomp["part1_spectral_decomposition"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), constrained_layout=True)

    # Panel A: Frozen-activity ladder R0 -> R3b (n=10, mean +/- SD)
    ax = axes[0, 0]
    keys_a = [
        ("R0_rws_Lminus_s015", "R0\nRWS L-"),
        ("R1a_rws_unsigned_Lplus", "R1a\nUnsigned"),
        ("R1b_rws_biophys_signed", "R1b\nSigned"),
        ("R2_monopole_1overr", "R2\n1/r Monop."),
        ("R3a_closed_somatic_uni", "R3a\nClosed Som."),
        ("R3b_closed_apical_uni", "R3b\nClosed Apic."),
    ]
    xa = np.arange(len(keys_a))
    rab_a = [b1[k]["r_ab_stats"]["mean"] for k, _ in keys_a]
    rab_sd = [b1[k]["r_ab_stats"]["sd"] for k, _ in keys_a]
    rgm_a = [b1[k]["r_gm_40_100_stats"]["mean"] for k, _ in keys_a]
    rgm_sd = [b1[k]["r_gm_40_100_stats"]["sd"] for k, _ in keys_a]
    w = 0.34
    ax.bar(xa - w / 2, rab_a, yerr=rab_sd, width=w, capsize=2.2, color="#1f77b4", label=r"$r_{\alpha\beta}$ (10-30 Hz)", error_kw=dict(lw=0.8))
    ax.bar(xa + w / 2, rgm_a, yerr=rgm_sd, width=w, capsize=2.2, color="#d62728", label=r"$r_\gamma$ (40-100 Hz)", error_kw=dict(lw=0.8))
    ax.axhline(0.60, color="#2c3e50", ls="--", lw=0.9)
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.annotate(
        "Conserved dipole\n(Δr_αβ = -1.344)",
        xy=(4.85, -0.666),
        xytext=(2.3, -0.68),
        fontsize=7.2,
        color="#1b4f72",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.0),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in keys_a])
    ax.set_ylim(-0.92, 1.05)
    ax.set_ylabel("Laminar correlation (mean ± SD, n=10)")
    ax.set_title("A. Frozen-activity ladder (R0-R3b, DPSS 2.0 s)")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: R4 coherence, R5 distributed apical return, R6 referencing (n=10, mean +/- SD)
    ax = axes[0, 1]
    keys_b = [
        ("R4a_apical_diag_only", "R4a\nDiag"),
        ("R4b_apical_within_only", "R4b\nWithin"),
        ("dist_apical_L015", "R5\n0.15mm"),
        ("dist_apical_L030", "R5\n0.30mm"),
        ("dist_apical_L060", "R5\n0.60mm"),
        ("dist_apical_L100", "R5\n1.00mm"),
        ("R6c_apical_car", "R6\nCAR"),
        ("R6d_apical_bipolar", "R6\nBipol."),
        ("R6a_apical_gt200", "R6\n200um"),
        ("R6e_apical_csd1d", "R6\n1D CSD"),
        ("R6b_apical_pia0", "R6\nPia 0um"),
    ]
    xb = np.arange(len(keys_b))
    rab_b = [b1[k]["r_ab_stats"]["mean"] for k, _ in keys_b]
    rab_b_sd = [b1[k]["r_ab_stats"]["sd"] for k, _ in keys_b]
    colors_b = ["#8e44ad", "#8e44ad"] + ["#16a085"] * 4 + ["#e67e22"] * 5
    ax.bar(xb, rab_b, yerr=rab_b_sd, width=0.60, capsize=2.0, color=colors_b, edgecolor="#222222", lw=0.5, error_kw=dict(lw=0.8))
    ax.axhline(0.60, color="#2c3e50", ls="--", lw=0.9)
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in keys_b], fontsize=6.8)
    ax.set_ylim(-0.85, 0.70)
    ax.set_ylabel(r"$r_{\alpha\beta}$ (mean ± SD, n=10)")
    ax.set_title("B. Coherence (R4), apical spread (R5), and referencing (R6)")

    # Panel C: 1-comp AdEx sub-component current proxies (repaired gt200 z=-0.80 mm; all_transmembrane withdrawn)
    ax = axes[1, 0]
    fc = b2["frozen_current_replay_gt200"]
    ia = b2["interactive_adapt_ablation_gt200"]
    c_items = [
        (fc["syn_fix"]["r_ab"], fc["syn_fix"]["r_gm_40_100"], "I_syn(V0)"),
        (fc["syn_dyn"]["r_ab"], fc["syn_dyn"]["r_gm_40_100"], "I_syn(V)"),
        (fc["syn_plus_leak"]["r_ab"], fc["syn_plus_leak"]["r_gm_40_100"], "+I_leak"),
        (fc["syn_plus_adapt"]["r_ab"], fc["syn_plus_adapt"]["r_gm_40_100"], "+I_adapt"),
        (fc["syn_plus_exp"]["r_ab"], fc["syn_plus_exp"]["r_gm_40_100"], "+I_exp"),
        (ia["r_ab"], ia["r_gm_40_100"], "No adapt\n(a=0,b=0)"),
    ]
    xc = np.arange(len(c_items))
    ax.bar(xc - w / 2, [it[0] for it in c_items], width=w, color="#1f77b4", label=r"$r_{\alpha\beta}$")
    ax.bar(xc + w / 2, [it[1] for it in c_items], width=w, color="#d62728", label=r"$r_\gamma$ (40-100 Hz)")
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.axvline(4.5, color="#7f8c8d", ls=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([it[2] for it in c_items], fontsize=7.3)
    ax.set_ylim(-0.55, 0.50)
    ax.set_ylabel("Repaired 200 um LFP r (z=-0.80 mm)")
    ax.set_title("C. 1-comp AdEx KCL closes (I_m === 0); sub-component proxies")
    ax.legend(loc="upper right", frameon=True)

    # Panel D: Exact within-neuron source-return cancellation (R3b, 10-30 Hz)
    ax = axes[1, 1]
    sr = p1["R3b_syn_ret_ab"]
    locs = ["S_-0.40mm", "M_0.00mm", "D_+0.30mm"]
    xl = np.arange(len(locs))
    wc = 0.20
    ax.bar(xl - 1.5 * wc, [sr[l]["P_syn"] for l in locs], width=wc, color="#2980b9", label=r"$P_{\mathrm{syn}}$")
    ax.bar(xl - 0.5 * wc, [sr[l]["P_ret"] for l in locs], width=wc, color="#16a085", label=r"$P_{\mathrm{ret}}$")
    ax.bar(xl + 0.5 * wc, [sr[l]["P_cross"] for l in locs], width=wc, color="#c0392b", label=r"$2\mathrm{Re}(K_{\mathrm{syn}}K_{\mathrm{ret}}^* S)$")
    ax.bar(xl + 1.5 * wc, [sr[l]["P_closed"] for l in locs], width=wc, color="#2c3e50", label=r"$P_{\mathrm{closed}}$")
    for i, l in enumerate(locs):
        ax.text(i, sr[l]["P_ret"] + 4.0, f"-{sr[l]['cancel_frac']*100:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#922b21")
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xticks(xl)
    ax.set_xticklabels(["L2/3 (-0.40 mm)", "L4 (0.00 mm)", "L5/6 (+0.30 mm)"])
    ax.set_ylim(-130, 105)
    ax.set_ylabel("Alpha/beta power (a.u.)")
    ax.set_title("D. Exact source-return cancellation (84-90%, D/S = 0.042)")
    ax.legend(loc="lower right", ncol=2, frameon=True)

    fig.suptitle("Mechanistic localization of proxy-LFP divergence: exact KCL & source-return cancellation", fontsize=11.0, fontweight="bold")
    fig.savefig(MAIN_FIG_DIR / "fig5_proxy_lfp_divergence_and_adex_currents.png", bbox_inches="tight")
    plt.close(fig)


def make_figS28_emergence(em: dict) -> None:
    arms_order = ["E0", "E1", "E2", "E3", "E4"]
    arms = em["arms"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), constrained_layout=True)

    # Panel A: Realized firing rates vs targets
    ax = axes[0, 0]
    pops = ["S_E", "S_PV", "S_SST", "M_E", "M_PV", "M_SST", "D_E", "D_PV", "D_SST"]
    targets = [2.0 if p.endswith("_E") else (15.0 if p.endswith("_PV") else 8.0) for p in pops]
    xp = np.arange(len(pops))
    for a, col, marker in [("E0", "#7f8c8d", "o"), ("E1", "#c0392b", "s"), ("E2", "#2980b9", "^"), ("E4", "#16a085", "D")]:
        rates = [arms[a]["baseline"]["pop_rates_hz_mean"][p] for p in pops]
        ax.plot(xp, rates, marker=marker, color=col, lw=1.2, ms=4.8, label=a)
    ax.plot(xp, targets, "k--", lw=1.4, label="Target rate")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 75.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(pops, rotation=30, ha="right")
    ax.set_ylabel("Firing rate (Hz, log scale)")
    ax.set_title("A. Realized population rates vs. targets (p_floor = 0)")
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # Panel B: 40-100 Hz vs 50-150 Hz + dt=0.1 check on E2/E4
    ax = axes[0, 1]
    xa = np.arange(len(arms_order))
    w = 0.27
    g40 = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in arms_order]
    g40_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in arms_order]
    g50 = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_50_150"] for a in arms_order]
    g50_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_50_150"] for a in arms_order]
    ax.bar(xa - w / 2, g40, yerr=g40_sd, width=w, capsize=2.3, color="#c0392b", label="40-100 Hz (dt=0.2 ms)")
    ax.bar(xa + w / 2, g50, yerr=g50_sd, width=w, capsize=2.3, color="#e67e22", label="50-150 Hz (dt=0.2 ms)")
    dt_chk = em["dt_0p1_check"]
    for idx_e, aname in ((2, "E2"), (4, "E4")):
        ax.errorbar(idx_e + 1.15 * w, dt_chk[aname]["neuronal_sl_mean"]["r_gm_40_100"], yerr=dt_chk[aname]["neuronal_sl_sd"]["r_gm_40_100"],
                    fmt="D", color="#16a085", capsize=2.5, ms=5.0, label="40-100 Hz (dt=0.1 ms)" if idx_e == 2 else None)
    ax.axhline(0.60, color="#2c3e50", ls="--", lw=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(arms_order)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(r"Neuronal $r_\gamma$ (mean ± SD, n=3)")
    ax.set_title("B. Band & timestep sensitivity (dt=0.2 vs 0.1 ms)")
    ax.legend(loc="upper left", frameon=True)

    # Panel C: Perturbation matrix on r_gamma
    ax = axes[1, 0]
    pert_arms = ["E1", "E2", "E3", "E4"]
    px = np.arange(len(pert_arms))
    wp = 0.18
    base_g = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    base_g_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    swap_g = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    swap_g_sd = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    sst_g = [arms[a]["perturbations"]["sst_silence"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    sst_g_sd = [arms[a]["perturbations"]["sst_silence"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    pv_g = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    pv_g_sd = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]

    ax.bar(px - 1.5 * wp, base_g, yerr=base_g_sd, width=wp, capsize=2.0, color="#34495e", label="Baseline")
    ax.bar(px - 0.5 * wp, swap_g, yerr=swap_g_sd, width=wp, capsize=2.0, color="#e67e22", label="L4-only swap")
    ax.bar(px + 0.5 * wp, sst_g, yerr=sst_g_sd, width=wp, capsize=2.0, color="#27ae60", label="SST silence")
    ax.bar(px + 1.5 * wp, pv_g, yerr=pv_g_sd, width=wp, capsize=2.0, color="#2980b9", label="PV silence")
    ax.axhline(0.0, color="#555555", lw=0.6)
    ax.set_xticks(px)
    ax.set_xticklabels(pert_arms)
    ax.set_ylim(-0.15, 1.25)
    ax.set_ylabel(r"Neuronal $r_\gamma$ (40-100 Hz, mean ± SD)")
    ax.set_title("C. Perturbation matrix: gamma correlation")
    ax.legend(loc="upper left", ncol=2, frameon=True)

    # Panel D: Absolute L4 isolate spectra (dB over 1/f, 40-100 Hz)
    ax = axes[1, 1]
    base_db = [arms[a]["baseline"]["l4_absolute_spectra_mean"]["l4_peak_db_over_1overf_40_100"] for a in pert_arms]
    base_db_sd = [arms[a]["baseline"]["l4_absolute_spectra_sd"]["l4_peak_db_over_1overf_40_100"] for a in pert_arms]
    iso_db = [arms[a]["perturbations"]["l4_isolate"]["l4_absolute_spectra_mean"]["l4_peak_db_over_1overf_40_100"] for a in pert_arms]
    iso_db_sd = [arms[a]["perturbations"]["l4_isolate"]["l4_absolute_spectra_sd"]["l4_peak_db_over_1overf_40_100"] for a in pert_arms]
    wi = 0.32
    ax.bar(px - wi / 2, base_db, yerr=base_db_sd, width=wi, capsize=2.3, color="#34495e", label="Baseline L4")
    ax.bar(px + wi / 2, iso_db, yerr=iso_db_sd, width=wi, capsize=2.3, color="#8e44ad", label="Isolated L4")
    ax.set_xticks(px)
    ax.set_xticklabels(pert_arms)
    ax.set_ylim(0, 7.5)
    ax.set_ylabel("L4 gamma peak over 1/f (dB)")
    ax.set_title("D. Absolute L4 spectral estimand (40-100 Hz dB over 1/f)")
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Supplementary Figure S28: Seed-level variability, dt=0.1 ms, and L4 absolute spectra (v2)", fontsize=11.0, fontweight="bold")
    fig.savefig(SUPP_FIG_DIR / "figS28_emergence_seed_variability_and_perturbations.png", bbox_inches="tight")
    plt.close(fig)


def make_figS29_raglio(div: dict) -> None:
    b2 = div["part_b2_currents_and_raglio"]
    rag = b2["raglio_causal_fir"]
    synth = b2["synthetic_positive_control"]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), constrained_layout=True)

    # Panel A: Qualified out-of-sample R2_test (k=0 vs k=1) + synthetic positive control
    ax = axes[0]
    regimes = [("base_rws_k0", "Base RWS\n(k=0)"), ("base_syn_lfp_k0", "Syn LFP\n(k=0)"), ("base_syn_lfp_k1", "Syn LFP\n(k=1)"), ("elev_syn_lfp_k0", "1.5x LFP\n(k=0)")]
    models = [("rates_only", "Rates"), ("rates_plus_syn", "+Syn"), ("rates_plus_adapt", "+Adapt")]
    x = np.arange(len(regimes))
    w = 0.24
    cols = ["#34495e", "#2980b9", "#16a085"]
    for idx, (mkey, mlbl) in enumerate(models):
        vals = [rag[r][mkey]["r2_test"] for r, _ in regimes]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=cols[idx], label=mlbl)
    ax.axhline(synth["snr_10"]["r2_test"], color="#c0392b", ls="--", lw=1.0, label=f"Synth SNR10 ({synth['snr_10']['r2_test']:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$")
    ax.set_title("A. Qualified FIR (5 ms, CV ridge, zero negative R2)")
    ax.legend(loc="upper left", ncol=2, frameon=True)

    # Panel B: Out-of-sample RhoTest
    ax = axes[1]
    for idx, (mkey, mlbl) in enumerate(models):
        vals = [rag[r][mkey]["rho_test"] for r, _ in regimes]
        ax.bar(x + (idx - 1) * w, vals, width=w, color=cols[idx], label=mlbl)
    ax.axhline(synth["snr_10"]["rho_test"], color="#c0392b", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Out-of-sample Pearson r (RhoTest)")
    ax.set_title("B. Out-of-sample correlation (+Adapt adds < 0.01)")

    # Panel C: Fast (0-30 ms) vs Slow (30-300 ms) kernel energy share
    ax = axes[2]
    fast_shares = [rag[r]["rates_plus_adapt"]["fast_0_30ms_share"] * 100.0 for r, _ in regimes]
    slow_shares = [rag[r]["rates_plus_adapt"]["slow_30_300ms_share"] * 100.0 for r, _ in regimes]
    ax.bar(x, fast_shares, width=0.52, color="#e67e22", label="Fast lags (0-30 ms)")
    ax.bar(x, slow_shares, bottom=fast_shares, width=0.52, color="#2c3e50", label="Slow lags (30-300 ms)")
    for i, f in enumerate(fast_shares):
        ax.text(i, f / 2, f"{f:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Kernel L2 energy share (%)")
    ax.set_title("C. Fast 0-30 ms lags dominate qualified FIR")
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Supplementary Figure S29: Qualified causal FIR (Raglio et al., 2026) with 5 ms CV ridge & positive control", fontsize=10.5, fontweight="bold")
    fig.savefig(SUPP_FIG_DIR / "figS29_raglio_causal_fir_and_state_dependence.png", bbox_inches="tight")
    plt.close(fig)


def print_v2_tables(em: dict, div: dict, decomp: dict) -> None:
    print("=== V2 E0-E4 EXACT VALUES ===")
    for a in ["E0", "E1", "E2", "E3", "E4"]:
        d = em["arms"][a]
        b = d["baseline"]
        ho = d["held_out_1p5x"]
        print(
            f"{a}: n={d['n_total']}, rate_err={b['mean_abs_log_rate_err']:.3f} | "
            f"base r_ab={b['neuronal_sl_mean']['r_ab']:+.3f}±{b['neuronal_sl_sd']['r_ab']:.3f}, "
            f"r_gm40={b['neuronal_sl_mean']['r_gm_40_100']:+.3f}±{b['neuronal_sl_sd']['r_gm_40_100']:.3f}, "
            f"r_gm50={b['neuronal_sl_mean']['r_gm_50_150']:+.3f}±{b['neuronal_sl_sd']['r_gm_50_150']:.3f} | "
            f"ho1.5x r_ab={ho['neuronal_sl_mean']['r_ab']:+.3f}±{ho['neuronal_sl_sd']['r_ab']:.3f}, "
            f"r_gm40={ho['neuronal_sl_mean']['r_gm_40_100']:+.3f}±{ho['neuronal_sl_sd']['r_gm_40_100']:.3f} | "
            f"RWS={b['synaptic_proxy_rws_mean']['r_ab']:+.3f}, "
            f"LFP(uni/gt200/pia0)=({b['physical_lfp_mean']['unipolar_inf']['r_ab']:+.3f},"
            f"{b['physical_lfp_mean']['ref_guide_tube_200um']['r_ab']:+.3f},{b['physical_lfp_mean']['ref_pia_0um']['r_ab']:+.3f})"
        )
        for pk in ["l4_kinetic_swap", "vip_silence", "pv_silence", "sst_silence"]:
            if pk in d["perturbations"]:
                pm = d["perturbations"][pk]["neuronal_sl_mean"]
                ps = d["perturbations"][pk]["neuronal_sl_sd"]
                print(f"   {pk}: r_ab={pm['r_ab']:+.3f}±{ps['r_ab']:.3f}, r_gm40={pm['r_gm_40_100']:+.3f}±{ps['r_gm_40_100']:.3f}")
        if "l4_isolate" in d["perturbations"]:
            lm = d["perturbations"]["l4_isolate"]["l4_absolute_spectra_mean"]
            ls = d["perturbations"]["l4_isolate"]["l4_absolute_spectra_sd"]
            print(f"   l4_isolate abs: peak_db_40_100={lm['l4_peak_db_over_1overf_40_100']:.2f}±{ls['l4_peak_db_over_1overf_40_100']:.2f}")


def main() -> int:
    em = json.loads(EM_V2_JSON.read_text(encoding="utf-8"))
    div = json.loads(DIV_V2_JSON.read_text(encoding="utf-8"))
    decomp = json.loads(DECOMP_JSON.read_text(encoding="utf-8"))
    make_fig3_emergence(em)
    make_fig5_divergence(div, decomp)
    make_figS28_emergence(em)
    make_figS29_raglio(div)
    print_v2_tables(em, div, decomp)
    print("GENERATED_LANSA_V2_9_FIGURES_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
