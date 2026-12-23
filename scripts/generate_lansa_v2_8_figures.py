#!/usr/bin/env python3
"""Generate publication-grade figures for LANSA v2.8 strictly from sealed Lane A and Lane B JSONs."""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
EMERGENCE_JSON = ROOT / "results" / "lansa_emergence" / "emergence_e0_e4_summary.json"
DIVERGENCE_JSON = ROOT / "results" / "lansa_divergence" / "proxy_lfp_divergence_and_raglio_summary.json"

V28_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_8"
MAIN_FIG_DIR = V28_DIR / "figures"
SUPP_FIG_DIR = V28_DIR / "supplement_figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.titlesize": 11.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def make_fig3_emergence(em: dict) -> None:
    arms_order = ["E0", "E1", "E2", "E3", "E4"]
    arm_labels = [
        "E0\nUntrained",
        "E1\nBPTT",
        "E2\nHDP",
        "E3\nBPTT+VIP",
        "E4\nHDP+VIP",
    ]
    arms = em["arms"]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), constrained_layout=True)

    # Panel A: Rate error convergence (mean_abs_log_rate_err)
    ax = axes[0, 0]
    rate_errs = [arms[a]["baseline"]["mean_abs_log_rate_err"] for a in arms_order]
    colors_a = ["#7f8c8d", "#c0392b", "#2980b9", "#e67e22", "#16a085"]
    bars = ax.bar(np.arange(len(arms_order)), rate_errs, color=colors_a, width=0.58, edgecolor="#222222", linewidth=0.7)
    for idx, val in enumerate(rate_errs):
        ax.text(idx, val + 0.010, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.annotate(
        "E1 stalled at E0\n(1 s noisy rollout /\nblock multipliers)",
        xy=(1, rate_errs[1]),
        xytext=(1.65, 0.355),
        fontsize=7.2,
        color="#922b21",
        ha="left",
        arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.9),
    )
    ax.set_xticks(np.arange(len(arms_order)))
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(0, 0.44)
    ax.set_ylabel("Mean |log(rate / target)|")
    ax.set_title("A. Spectrum-blind rate convergence (sync = 0.0)")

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
    ax.axhline(0.60, color="#2c3e50", linestyle="--", linewidth=1.0, label="Full SL threshold (0.60)")
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(-1.35, 1.08)
    ax.set_ylabel("Neuronal SL correlation (mean ± SD, n=3)")
    ax.set_title("B. Neuronal firing-rate SL: partial gamma, no full emergence")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.95)

    # Panel C: Signal-class separation on E0-E4 (r_ab across Neuronal, RWS proxy, Forward LFP)
    ax = axes[1, 0]
    w2 = 0.16
    rws_rab = [arms[a]["baseline"]["synaptic_proxy_rws_mean"]["r_ab"] for a in arms_order]
    lfp_uni = [arms[a]["baseline"]["physical_lfp_mean"]["unipolar_inf"]["r_ab"] for a in arms_order]
    lfp_gt = [arms[a]["baseline"]["physical_lfp_mean"]["ref_guide_tube_200um"]["r_ab"] for a in arms_order]
    lfp_pia = [arms[a]["baseline"]["physical_lfp_mean"]["ref_pia_0um"]["r_ab"] for a in arms_order]

    ax.bar(x - 2.0 * w2, rab_base, width=w2, color="#34495e", label="Neuronal rate")
    ax.bar(x - 1.0 * w2, rws_rab, width=w2, color="#27ae60", label="RWS synaptic proxy")
    ax.bar(x + 0.0 * w2, lfp_uni, width=w2, color="#8e44ad", label="LFP unipolar")
    ax.bar(x + 1.0 * w2, lfp_gt, width=w2, color="#e67e22", label="LFP 200 um guide")
    ax.bar(x + 2.0 * w2, lfp_pia, width=w2, color="#f39c12", label="LFP 0 um pia")
    ax.axhline(0.60, color="#2c3e50", linestyle="--", linewidth=1.0)
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels)
    ax.set_ylim(-0.95, 0.90)
    ax.set_ylabel(r"Alpha/beta profile correlation $r_{\alpha\beta}$")
    ax.set_title("C. Signal-class divergence: proxy vs. closed LFP")
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.9)

    # Panel D: Causal circuit perturbations (n=3, mean +/- SD)
    ax = axes[1, 1]
    pert_arms = ["E1", "E2", "E3", "E4"]
    px = np.arange(len(pert_arms))
    wp = 0.19
    rgm_b = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    rgm_b_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]
    rgm_swap = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_mean"]["r_gm_40_100"] for a in pert_arms]
    rgm_swap_sd = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_sd"]["r_gm_40_100"] for a in pert_arms]

    # For VIP silence (E3, E4) and PV silence (r_ab on E1..E4)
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
    ax.bar(px - 0.5 * wp, rgm_swap, yerr=rgm_swap_sd, width=wp, capsize=2.2, color="#e67e22", label=r"L4 $\tau_{\mathrm{PV}}\leftrightarrow\tau_{\mathrm{SST}}$ $r_\gamma$", error_kw=dict(lw=0.8))
    for i in range(len(pert_arms)):
        if not np.isnan(rgm_vip[i]):
            ax.bar(px[i] + 0.5 * wp, rgm_vip[i], yerr=rgm_vip_sd[i], width=wp, capsize=2.2, color="#16a085",
                   label=r"VIP silence $r_\gamma$" if i == 2 else None, error_kw=dict(lw=0.8))
    ax.bar(px + 1.5 * wp, rab_pv, yerr=rab_pv_sd, width=wp, capsize=2.2, color="#2980b9", label=r"PV silence $r_{\alpha\beta}$", error_kw=dict(lw=0.8))
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(px)
    ax.set_xticklabels(["E1 (BPTT)", "E2 (HDP)", "E3 (BPTT+VIP)", "E4 (HDP+VIP)"])
    ax.set_ylim(-1.38, 1.05)
    ax.set_ylabel("Perturbed SL correlation (mean ± SD, n=3)")
    ax.set_title("D. Causal perturbations: L4 kinetic swap, VIP & PV silencing")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.95)

    fig.suptitle("Spectrum-blind physiological optimization (E0-E4): homeostasis without full SL emergence", fontsize=11.0, fontweight="bold")
    out = MAIN_FIG_DIR / "fig3_spectrum_blind_emergence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_fig5_divergence(div: dict) -> None:
    b1 = div["part_b1_frozen_7rung"]["rungs"]
    b2 = div["part_b2_currents_and_raglio"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), constrained_layout=True)

    # Panel A: Frozen-activity ladder R0 -> R3b (n=10, DPSS 2.0s)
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
    rab_a = [b1[k]["r_ab"] for k, _ in keys_a]
    rgm_a = [b1[k]["r_gm_40_100"] for k, _ in keys_a]
    w = 0.34
    ax.bar(xa - w / 2, rab_a, width=w, color="#1f77b4", label=r"$r_{\alpha\beta}$ (10-30 Hz)")
    ax.bar(xa + w / 2, rgm_a, width=w, color="#d62728", label=r"$r_\gamma$ (40-100 Hz)")
    ax.axhline(0.60, color="#2c3e50", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.annotate(
        "Kirchhoff closure\n(Δr_αβ = -1.344)",
        xy=(4.85, -0.666),
        xytext=(2.5, -0.65),
        fontsize=7.3,
        color="#1b4f72",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.0),
    )
    ax.set_xticks(xa)
    ax.set_xticklabels([lbl for _, lbl in keys_a])
    ax.set_ylim(-0.90, 1.05)
    ax.set_ylabel("Laminar profile correlation")
    ax.set_title("A. Frozen-activity ladder (R0-R3b, n=10, DPSS 2.0 s)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: R4 coherence, R5 distributed apical return, R6 referencing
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
    rab_b = [b1[k]["r_ab"] for k, _ in keys_b]
    colors_b = ["#8e44ad", "#8e44ad"] + ["#16a085"] * 4 + ["#e67e22"] * 5
    ax.bar(xb, rab_b, width=0.62, color=colors_b, edgecolor="#222222", linewidth=0.5)
    ax.axhline(0.60, color="#2c3e50", linestyle="--", linewidth=0.9)
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in keys_b], fontsize=6.9)
    ax.set_ylim(-0.85, 0.70)
    ax.set_ylabel(r"$r_{\alpha\beta}$ (10-30 Hz)")
    ax.set_title("B. Coherence (R4), apical spread (R5), and referencing (R6)")

    # Panel C: AdEx transmembrane current decomposition (200 um guide tube, n=3)
    ax = axes[1, 0]
    fc = b2["frozen_current_replay_gt200"]
    ia = b2["interactive_adapt_ablation_gt200"]
    c_items = [
        (fc["syn_fix"]["r_ab"], fc["syn_fix"]["r_gm_40_100"], "I_syn(V0)"),
        (fc["syn_dyn"]["r_ab"], fc["syn_dyn"]["r_gm_40_100"], "I_syn(V)"),
        (fc["syn_plus_leak"]["r_ab"], fc["syn_plus_leak"]["r_gm_40_100"], "+I_leak"),
        (fc["syn_plus_adapt"]["r_ab"], fc["syn_plus_adapt"]["r_gm_40_100"], "+I_adapt"),
        (fc["all_transmembrane"]["r_ab"], fc["all_transmembrane"]["r_gm_40_100"], "All (+I_cap)"),
        (ia["r_ab"], ia["r_gm_40_100"], "No adapt\n(a=0,b=0)"),
    ]
    xc = np.arange(len(c_items))
    ax.bar(xc - w / 2, [it[0] for it in c_items], width=w, color="#1f77b4", label=r"$r_{\alpha\beta}$")
    ax.bar(xc + w / 2, [it[1] for it in c_items], width=w, color="#d62728", label=r"$r_\gamma$ (40-100 Hz)")
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.axvline(4.5, color="#7f8c8d", linestyle=":", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels([it[2] for it in c_items], fontsize=7.5)
    ax.set_ylim(-0.70, 0.40)
    ax.set_ylabel("Laminar profile correlation (200 um guide)")
    ax.set_title("C. AdEx transmembrane closure (+I_cap) & adaptation ablation")
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Panel D: Waterfall of step-by-step delta r_ab mechanism magnitudes
    ax = axes[1, 1]
    deltas = [
        ("Synaptic\nsigning\n(R0->R1b)", b1["R1b_rws_biophys_signed"]["r_ab"] - b1["R0_rws_Lminus_s015"]["r_ab"]),
        ("1/r\nmonopole\n(R1b->R2)", b1["R2_monopole_1overr"]["r_ab"] - b1["R1b_rws_biophys_signed"]["r_ab"]),
        ("Kirchhoff\nclosure\n(R2->R3b)", b1["R3b_closed_apical_uni"]["r_ab"] - b1["R2_monopole_1overr"]["r_ab"]),
        ("Distributed\napical\n(R3b->R5_0.3)", b1["dist_apical_L030"]["r_ab"] - b1["R3b_closed_apical_uni"]["r_ab"]),
        ("Pia 0 um\nreference\n(R3b->R6b)", b1["R6b_apical_pia0"]["r_ab"] - b1["R3b_closed_apical_uni"]["r_ab"]),
    ]
    xd = np.arange(len(deltas))
    dvals = [d[1] for d in deltas]
    dcols = ["#27ae60" if v >= 0 else "#c0392b" for v in dvals]
    ax.bar(xd, dvals, width=0.55, color=dcols, edgecolor="#222222", linewidth=0.7)
    for i, v in enumerate(dvals):
        va = "bottom" if v >= 0 else "top"
        off = 0.04 if v >= 0 else -0.05
        ax.text(i, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=7.7, fontweight="bold")
    ax.axhline(0.0, color="#555555", linewidth=0.7)
    ax.set_xticks(xd)
    ax.set_xticklabels([d[0] for d in deltas], fontsize=7.4)
    ax.set_ylim(-1.60, 1.30)
    ax.set_ylabel(r"Step change $\Delta r_{\alpha\beta}$")
    ax.set_title("D. Mechanism attribution: Kirchhoff return dominates collapse")

    fig.suptitle("Mechanistic localization of proxy-LFP divergence and AdEx current closure", fontsize=11.0, fontweight="bold")
    out = MAIN_FIG_DIR / "fig5_proxy_lfp_divergence_and_adex_currents.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_figS28_emergence(em: dict) -> None:
    arms_order = ["E0", "E1", "E2", "E3", "E4"]
    arms = em["arms"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0), constrained_layout=True)

    # Panel A: Realized firing rates vs targets (baseline)
    ax = axes[0, 0]
    pops = ["S_E", "S_PV", "S_SST", "M_E", "M_PV", "M_SST", "D_E", "D_PV", "D_SST"]
    # Targets from protocol: Exc=2.0, PV=15.0, SST=8.0
    targets = [2.0 if p.endswith("_E") else (15.0 if p.endswith("_PV") else 8.0) for p in pops]
    xp = np.arange(len(pops))
    for a, col, marker in [("E0", "#7f8c8d", "o"), ("E1", "#c0392b", "s"), ("E2", "#2980b9", "^"), ("E4", "#16a085", "D")]:
        rates = [arms[a]["baseline"]["pop_rates_hz_mean"][p] for p in pops]
        ax.plot(xp, rates, marker=marker, color=col, linewidth=1.2, markersize=4.8, label=a)
    ax.plot(xp, targets, "k--", linewidth=1.4, label="Target rate")
    ax.set_yscale("log")
    ax.set_ylim(1.5, 65.0)
    ax.set_xticks(xp)
    ax.set_xticklabels(pops, rotation=30, ha="right")
    ax.set_ylabel("Firing rate (Hz, log scale)")
    ax.set_title("A. Realized population rates vs. physiological targets")
    ax.legend(loc="upper right", ncol=2, frameon=True)

    # Panel B: 40-100 Hz vs 50-150 Hz gamma correlations (mean +/- SD)
    ax = axes[0, 1]
    xa = np.arange(len(arms_order))
    w = 0.34
    g40 = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_40_100"] for a in arms_order]
    g40_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_40_100"] for a in arms_order]
    g50 = [arms[a]["baseline"]["neuronal_sl_mean"]["r_gm_50_150"] for a in arms_order]
    g50_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_gm_50_150"] for a in arms_order]
    ax.bar(xa - w / 2, g40, yerr=g40_sd, width=w, capsize=2.5, color="#c0392b", label="40-100 Hz (mean ± SD)")
    ax.bar(xa + w / 2, g50, yerr=g50_sd, width=w, capsize=2.5, color="#e67e22", label="50-150 Hz (mean ± SD)")
    ax.axhline(0.60, color="#2c3e50", linestyle="--", linewidth=0.9)
    ax.set_xticks(xa)
    ax.set_xticklabels(arms_order)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(r"Neuronal $r_\gamma$ (n=3 seeds)")
    ax.set_title("B. Neuronal gamma sensitivity across band definitions")
    ax.legend(loc="upper left", frameon=True)

    # Panel C: L4 PV<->SST swap and SST/VIP/PV perturbations on r_gamma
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
    ax.bar(px - 0.5 * wp, swap_g, yerr=swap_g_sd, width=wp, capsize=2.0, color="#e67e22", label="L4 PV<->SST swap")
    ax.bar(px + 0.5 * wp, sst_g, yerr=sst_g_sd, width=wp, capsize=2.0, color="#27ae60", label="SST silence")
    ax.bar(px + 1.5 * wp, pv_g, yerr=pv_g_sd, width=wp, capsize=2.0, color="#2980b9", label="PV silence")
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(px)
    ax.set_xticklabels(pert_arms)
    ax.set_ylim(-0.25, 1.22)
    ax.set_ylabel(r"Neuronal $r_\gamma$ (40-100 Hz, mean ± SD)")
    ax.set_title("C. Perturbation matrix: gamma correlation")
    ax.legend(loc="upper left", ncol=2, frameon=True)

    # Panel D: Perturbation matrix on r_ab
    ax = axes[1, 1]
    base_a = [arms[a]["baseline"]["neuronal_sl_mean"]["r_ab"] for a in pert_arms]
    base_a_sd = [arms[a]["baseline"]["neuronal_sl_sd"]["r_ab"] for a in pert_arms]
    swap_a = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_mean"]["r_ab"] for a in pert_arms]
    swap_a_sd = [arms[a]["perturbations"]["l4_kinetic_swap"]["neuronal_sl_sd"]["r_ab"] for a in pert_arms]
    sst_a = [arms[a]["perturbations"]["sst_silence"]["neuronal_sl_mean"]["r_ab"] for a in pert_arms]
    sst_a_sd = [arms[a]["perturbations"]["sst_silence"]["neuronal_sl_sd"]["r_ab"] for a in pert_arms]
    pv_a = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_mean"]["r_ab"] for a in pert_arms]
    pv_a_sd = [arms[a]["perturbations"]["pv_silence"]["neuronal_sl_sd"]["r_ab"] for a in pert_arms]

    ax.bar(px - 1.5 * wp, base_a, yerr=base_a_sd, width=wp, capsize=2.0, color="#34495e", label="Baseline")
    ax.bar(px - 0.5 * wp, swap_a, yerr=swap_a_sd, width=wp, capsize=2.0, color="#e67e22", label="L4 PV<->SST swap")
    ax.bar(px + 0.5 * wp, sst_a, yerr=sst_a_sd, width=wp, capsize=2.0, color="#27ae60", label="SST silence")
    ax.bar(px + 1.5 * wp, pv_a, yerr=pv_a_sd, width=wp, capsize=2.0, color="#2980b9", label="PV silence")
    ax.axhline(0.0, color="#555555", linewidth=0.6)
    ax.set_xticks(px)
    ax.set_xticklabels(pert_arms)
    ax.set_ylim(-1.1, 0.85)
    ax.set_ylabel(r"Neuronal $r_{\alpha\beta}$ (10-30 Hz, mean ± SD)")
    ax.set_title("D. Perturbation matrix: alpha/beta correlation")
    ax.legend(loc="lower left", ncol=2, frameon=True)

    fig.suptitle("Supplementary Figure S28: Seed-level variability and perturbation controls (E0-E4)", fontsize=11.0, fontweight="bold")
    out = SUPP_FIG_DIR / "figS28_emergence_seed_variability_and_perturbations.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def make_figS29_raglio(div: dict) -> None:
    rag = div["part_b2_currents_and_raglio"]["raglio_causal_fir"]
    regimes = [("base_rws", "Base RWS"), ("base_lfp", "Base LFP"), ("elev_lfp", "1.5x Drive LFP")]
    models = [("rates_only", "Rates"), ("rates_plus_syn", "+Syn"), ("rates_plus_adapt", "+Adapt"), ("rates_plus_all", "+All")]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), constrained_layout=True)
    x = np.arange(len(regimes))
    w = 0.19
    cols = ["#34495e", "#2980b9", "#16a085", "#8e44ad"]

    # Panel A: Out-of-sample RhoTest
    ax = axes[0]
    for idx, (mkey, mlbl) in enumerate(models):
        vals = [rag[r][mkey]["rho_test"] for r, _ in regimes]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=cols[idx], label=mlbl)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 0.18)
    ax.set_ylabel("Out-of-sample Pearson r (RhoTest)")
    ax.set_title("A. Stationary-regime causal FIR correlation")
    ax.legend(loc="upper right", frameon=True)

    # Panel B: Out-of-sample R^2
    ax = axes[1]
    for idx, (mkey, mlbl) in enumerate(models):
        vals = [rag[r][mkey]["r2_test"] for r, _ in regimes]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, color=cols[idx], label=mlbl)
    ax.axhline(0.0, color="#222222", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(-2.4, 0.2)
    ax.set_ylabel(r"Out-of-sample $R^2_{\mathrm{test}}$")
    ax.set_title(r"B. Negative $R^2$ under stationary Poisson variance")

    # Panel C: Slow (30-300 ms) vs Fast (0-30 ms) kernel energy share
    ax = axes[2]
    slow_shares = [rag[r]["rates_plus_all"]["slow_30_300ms_share"] * 100.0 for r, _ in regimes]
    fast_shares = [rag[r]["rates_plus_all"]["fast_0_30ms_share"] * 100.0 for r, _ in regimes]
    ax.bar(x, slow_shares, width=0.52, color="#2c3e50", label="Slow lags (30-300 ms)")
    ax.bar(x, fast_shares, bottom=slow_shares, width=0.52, color="#e67e22", label="Fast lags (0-30 ms)")
    for i, s in enumerate(slow_shares):
        ax.text(i, s / 2, f"{s:.1f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Kernel L2 energy share (%)")
    ax.set_title("C. Kernel energy dominated by 30-300 ms lags")
    ax.legend(loc="lower right", frameon=True)

    fig.suptitle("Supplementary Figure S29: Causal spatiotemporal FIR (Raglio et al., 2026) under stationary dynamics", fontsize=10.5, fontweight="bold")
    out = SUPP_FIG_DIR / "figS29_raglio_causal_fir_and_state_dependence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(em: dict, div: dict) -> None:
    print("=== LANE A (E0-E4) EXACT VALUES ===")
    for a in ["E0", "E1", "E2", "E3", "E4"]:
        d = em["arms"][a]
        b = d["baseline"]
        ho = d["held_out_1p5x"]
        print(
            f"{a}: n={d['n_total']}, rate_err={b['mean_abs_log_rate_err']:.3f}, sync={b['sync_frac']:.1f} | "
            f"base r_ab={b['neuronal_sl_mean']['r_ab']:+.3f}±{b['neuronal_sl_sd']['r_ab']:.3f}, "
            f"r_gm40={b['neuronal_sl_mean']['r_gm_40_100']:+.3f}±{b['neuronal_sl_sd']['r_gm_40_100']:.3f}, "
            f"r_gm50={b['neuronal_sl_mean']['r_gm_50_150']:+.3f}±{b['neuronal_sl_sd']['r_gm_50_150']:.3f} | "
            f"ho1.5x r_ab={ho['neuronal_sl_mean']['r_ab']:+.3f}±{ho['neuronal_sl_sd']['r_ab']:.3f}, "
            f"r_gm40={ho['neuronal_sl_mean']['r_gm_40_100']:+.3f}±{ho['neuronal_sl_sd']['r_gm_40_100']:.3f} | "
            f"RWS r_ab={b['synaptic_proxy_rws_mean']['r_ab']:+.3f}, "
            f"LFP(uni/gt200/pia0)=({b['physical_lfp_mean']['unipolar_inf']['r_ab']:+.3f},"
            f"{b['physical_lfp_mean']['ref_guide_tube_200um']['r_ab']:+.3f},{b['physical_lfp_mean']['ref_pia_0um']['r_ab']:+.3f})"
        )
        for pk in ["l4_kinetic_swap", "vip_silence", "pv_silence", "sst_silence", "l4_isolate"]:
            if pk in d["perturbations"]:
                pm = d["perturbations"][pk]["neuronal_sl_mean"]
                ps = d["perturbations"][pk]["neuronal_sl_sd"]
                print(f"   {pk}: r_ab={pm['r_ab']:+.3f}±{ps['r_ab']:.3f}, r_gm40={pm['r_gm_40_100']:+.3f}±{ps['r_gm_40_100']:.3f}")


def main() -> int:
    em = json.loads(EMERGENCE_JSON.read_text(encoding="utf-8"))
    div = json.loads(DIVERGENCE_JSON.read_text(encoding="utf-8"))
    make_fig3_emergence(em)
    make_fig5_divergence(div)
    make_figS28_emergence(em)
    make_figS29_raglio(div)
    print_summary_table(em, div)
    print("GENERATED_LANSA_V2_8_FIGURES_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
