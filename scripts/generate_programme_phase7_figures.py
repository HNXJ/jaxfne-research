#!/usr/bin/env python3
"""Generate all 12 publication-grade Phase 7 figures (6 LANSA + 6 Fixation-GLO).

All figures omit in-image super-titles (captions live in LaTeX), include per-seed dots
or exact SEM/CI error bars where multi-seed data exist, and contain zero internal codenames.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_LANSA = ROOT / "results" / "lansa_divergence"
RES_FIX = ROOT / "results" / "fixation_boat"

LANSA_PAPER_FIG = ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera" / "figures"
LANSA_DOCS_FIG = ROOT / "docs" / "laminar_motif" / "figures"
FIX_PAPER_FIG = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "figures"
FIX_DOCS_FIG = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 220,
    "savefig.dpi": 220,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_GRAY = "#6C757D"
C_DARK = "#1F2937"


def _save_both(fig: plt.Figure, fname: str, d1: Path, d2: Path) -> None:
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)
    fig.savefig(d1 / fname, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(d2 / fname, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def build_lansa_figures(
    p2: dict[str, Any], p3: dict[str, Any], p4: dict[str, Any],
    p6: dict[str, Any], p7: dict[str, Any],
) -> None:
    # --- Figure 1: Architecture, exact pop_slices composition & grating vs spontaneous rates ---
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))

    # Panel A: Clean column schematic
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    layers_box = [
        (1.0, 6.7, 4.6, 2.3, "#E6F2FA", C_BLUE, "Superficial (L2/3)\n406 E, 17 PV, 29 SST, 14 VIP"),
        (1.0, 3.8, 4.6, 2.3, "#E8F6EE", C_GREEN, "Middle (L4)\n489 E, 31 PV, 17 SST, 8 VIP"),
        (1.0, 0.9, 4.6, 2.3, "#FDF0E6", C_ORANGE, "Deep (L5/6)\n315 E, 8 PV, 12 SST, 4 VIP"),
    ]
    for x, y, w, h, fc, ec, txt in layers_box:
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14", fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, color=C_DARK)

    # Interlaminar arrows
    ax.annotate("", xy=(3.0, 6.6), xytext=(3.0, 6.2), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4))
    ax.annotate("", xy=(4.0, 3.3), xytext=(4.0, 6.6), arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.3))
    ax.text(0.4, 4.95, "LGN DoG\nDrive", ha="center", va="center", fontsize=7.6, fontweight="bold")
    ax.annotate("", xy=(0.95, 4.95), xytext=(0.45, 4.95), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.5))

    # Operators on right
    ax.add_patch(mpatches.FancyBboxPatch((6.3, 5.6), 3.4, 2.4, boxstyle="round,pad=0.14", fc="#F5F7FA", ec=C_BLUE, lw=1.3))
    ax.text(8.0, 6.8, "Extracellular LFP\nV(ω) = K(ω) I(ω)\nKirchhoff ΣI = 0", ha="center", va="center", fontsize=7.6, color=C_DARK)
    ax.add_patch(mpatches.FancyBboxPatch((6.3, 1.5), 3.4, 2.4, boxstyle="round,pad=0.14", fc="#FFF8EB", ec=C_GOLD, lw=1.3))
    ax.text(8.0, 2.7, "Ephaptic Loop\nI_eph = α C_eph q\n0.009–0.061 mV/mm", ha="center", va="center", fontsize=7.6, color=C_DARK)
    ax.annotate("", xy=(6.25, 6.8), xytext=(5.7, 6.8), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4))
    ax.annotate("", xy=(6.25, 2.7), xytext=(5.7, 2.1), arrowprops=dict(arrowstyle="<->", color=C_GOLD, lw=1.4))
    ax.set_title("A. Macaque-Oriented Column & Field Operators")

    # Panel B: Exact pop_slices composition (1210 E / 56 PV / 58 SST / 26 VIP)
    ax = axes[1]
    layers = ["L2/3 (S)\n(466)", "L4 (M)\n(545)", "L5/6 (D)\n(339)"]
    e_cnt = np.array([406, 489, 315])
    pv_cnt = np.array([17, 31, 8])
    sst_cnt = np.array([29, 17, 12])
    vip_cnt = np.array([14, 8, 4])
    x = np.arange(3)
    ax.bar(x, e_cnt, color=C_BLUE, label="Exc (E)")
    ax.bar(x, pv_cnt, bottom=e_cnt, color=C_ORANGE, label="PV")
    ax.bar(x, sst_cnt, bottom=e_cnt + pv_cnt, color=C_GREEN, label="SST")
    ax.bar(x, vip_cnt, bottom=e_cnt + pv_cnt + sst_cnt, color=C_PURPLE, label="VIP")
    ax.set_xticks(x)
    ax.set_xticklabels(layers)
    ax.set_ylabel("Neuron count (N = 1,350)")
    ax.set_ylim(0, 610)
    ax.set_title("B. Macaque V1 Composition (Chen 2023)")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Physiological firing rates in Hz vs Herrera reference bands (no mixed normalization)
    ax = axes[2]
    pr_g = p2["moduleA_hypotheses"]["H3_canonical_macaque_ephaptic"]["summary"]["pop_rates_mean_hz"]
    sp_seeds = p2["moduleB_spont_gratings_natural"]["spontaneous"]["per_seed"]
    pr_s = {pk: float(np.mean([s["pop_rates_hz"][pk] for s in sp_seeds])) for pk in ("S_E", "M_E", "D_E", "M_PV")}
    pops = [("L2/3 E", "S_E", (1.5, 4.0)), ("L4 E", "M_E", (3.0, 6.0)), ("L5/6 E", "D_E", (4.0, 8.0)), ("L4 PV", "M_PV", (12.0, 25.0))]
    xp = np.arange(len(pops))
    for xi, (_, pk, (lo, hi)) in enumerate(pops):
        ax.fill_between([xi - 0.38, xi + 0.38], lo, hi, color="#E5E7EB", alpha=0.8, zorder=1)
    ax.bar(xp - 0.17, [pr_s[p[1]] for p in pops], 0.32, color=C_SKY, label="Spontaneous", zorder=3)
    ax.bar(xp + 0.17, [pr_g[p[1]] for p in pops], 0.32, color=C_BLUE, label="Grating (0.8)", zorder=3)
    for xi, (_, pk, _) in enumerate(pops):
        ax.text(xi - 0.17, pr_s[pk] + 0.4, f"{pr_s[pk]:.1f}", ha="center", fontsize=7.0)
        ax.text(xi + 0.17, pr_g[pk] + 0.4, f"{pr_g[pk]:.1f}", ha="center", fontsize=7.0)
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pops])
    ax.set_ylim(0, 27.5)
    ax.set_ylabel("Mean firing rate (Hz)")
    ax.set_title("C. Firing Rates vs. Herrera Reference Bands")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save_both(fig, "fig1_architecture_and_provenance.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 2: Raw vs Poisson-normalized spiking ratios (n=8) + fixed-in-degree scaling ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    p1_arms = p7["part1_surrogates_8seed"]["arms"]
    arm_keys = [
        ("Untrained\n(grating)", "H0_Untrained_Grating"),
        ("Cal. rates\nonly", "H0_CalibratedRatesOnly_Grating"),
        ("Balanced\n(spont.)", "H3_Spontaneous_C0"),
        ("Balanced\n(grating)", "H3_Grating_C0p8"),
    ]

    # Panel A: Raw vs Rate-Normalized D/S_ab with per-seed dots
    ax = axes[0]
    x = np.arange(len(arm_keys))
    raw_m = [p1_arms[k]["summary"]["raw_D_over_S_ab"]["mean"] for _, k in arm_keys]
    raw_s = [p1_arms[k]["summary"]["raw_D_over_S_ab"]["sem"] for _, k in arm_keys]
    rn_m = [p1_arms[k]["summary"]["rate_norm_D_over_S_ab"]["mean"] for _, k in arm_keys]
    rn_s = [p1_arms[k]["summary"]["rate_norm_D_over_S_ab"]["sem"] for _, k in arm_keys]
    ax.bar(x - 0.18, raw_m, 0.34, yerr=raw_s, capsize=2, color=C_BLUE, alpha=0.88, label="Raw D/S (α/β)")
    ax.bar(x + 0.18, rn_m, 0.34, yerr=rn_s, capsize=2, color=C_SKY, alpha=0.88, label="Poisson-norm. D/S")
    for xi, (_, k) in enumerate(arm_keys):
        ys1 = [r["raw_D_over_S_ab"] for r in p1_arms[k]["per_seed"]]
        ys2 = [r["rate_norm_D_over_S_ab"] for r in p1_arms[k]["per_seed"]]
        ax.scatter(np.full(len(ys1), xi - 0.18), ys1, color=C_DARK, s=10, zorder=5, alpha=0.65)
        ax.scatter(np.full(len(ys2), xi + 0.18), ys2, color=C_DARK, s=10, zorder=5, alpha=0.65)
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in arm_keys])
    ax.set_ylabel("Deep / Superficial α/β ratio")
    ax.set_ylim(0, 1.85)
    ax.set_title("A. Raw vs. Rate-Normalized α/β (n = 8)")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Gamma excess over Poisson floor & M/D vs S/D
    ax = axes[1]
    ex_m = [p1_arms[k]["summary"]["excess_gm_vs_poisson_M"]["mean"] for _, k in arm_keys]
    ex_s = [p1_arms[k]["summary"]["excess_gm_vs_poisson_M"]["sem"] for _, k in arm_keys]
    rn_md = [p1_arms[k]["summary"]["rate_norm_M_over_D_gm"]["mean"] for _, k in arm_keys]
    rn_mds = [p1_arms[k]["summary"]["rate_norm_M_over_D_gm"]["sem"] for _, k in arm_keys]
    ax.bar(x - 0.18, ex_m, 0.34, yerr=ex_s, capsize=2, color=C_ORANGE, alpha=0.88, label="L4 γ / Poisson floor")
    ax.bar(x + 0.18, rn_md, 0.34, yerr=rn_mds, capsize=2, color=C_GREEN, alpha=0.88, label="Rate-norm. M/D (γ)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in arm_keys])
    ax.set_ylabel("Normalized γ ratio / excess")
    ax.set_ylim(0, 1.85)
    ax.set_title("B. L4 Intrinsic γ Excess Above Poisson (n = 8)")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Fixed-in-degree / thinned N=1350 vs 2700 (n=5)
    ax = axes[2]
    sc = p7["part3_scaling_and_unified_vr"]["fixed_in_degree_scaling_5seed"]
    ns = [1350, 2700]
    m_md = [sc[f"N_{n}"]["raw_M_over_D_gm"]["mean"] for n in ns]
    s_md = [sc[f"N_{n}"]["raw_M_over_D_gm"]["sem"] for n in ns]
    m_ex = [sc[f"N_{n}"]["excess_gm_M"]["mean"] for n in ns]
    s_ex = [sc[f"N_{n}"]["excess_gm_M"]["sem"] for n in ns]
    xn = np.arange(2)
    ax.bar(xn - 0.17, m_md, 0.32, yerr=s_md, capsize=3, color=C_ORANGE, label="Raw M/D (γ)")
    ax.bar(xn + 0.17, m_ex, 0.32, yerr=s_ex, capsize=3, color=C_GREEN, label="L4 γ / Poisson")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(xn)
    ax.set_xticklabels([f"N=1,350\n(k={sc['N_1350']['mean_in_degree']:.1f})", f"N=2,700\n(k={sc['N_2700']['mean_in_degree']:.1f})"])
    ax.set_ylabel("Gamma ratio / excess")
    ax.set_ylim(0, 2.75)
    ax.set_title("C. Thinned In-Degree Scaling (n = 5)")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    _save_both(fig, "fig2_population_motif_emergence.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 3: Contrast, silencing (n=1) & L4 clamped-layer isolation (n=3) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    ax = axes[0]
    cs = p2["moduleC_contrast_and_tf"]["contrast_sweep"]
    c_vals = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    ax.plot(c_vals, [float(cs[f"c_{c}"]["D_over_S_ab_herrera"]) for c in c_vals], "o-", color=C_BLUE, lw=2, label="D/S (α/β)")
    ax.plot(c_vals, [float(cs[f"c_{c}"]["M_over_D_gm50_80_herrera"]) for c in c_vals], "s-", color=C_ORANGE, lw=2, label="M/D (γ)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xlabel("Grating contrast")
    ax.set_ylabel("Spiking spectral ratio")
    ax.set_ylim(0.7, 2.8)
    ax.set_title("A. Contrast Sweep (n = 1 Pilot)")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1]
    wc = p2["moduleD_silencing"]["whole_column"]
    h3_sm = p2["moduleA_hypotheses"]["H3_canonical_macaque_ephaptic"]["summary"]
    sil_items = [
        ("Intact (n=3)", h3_sm["D_over_S_ab_herrera"]["mean"], h3_sm["M_over_D_gm50_80_herrera"]["mean"]),
        ("PV sil (n=1)", wc["silence_PV"]["D_over_S_ab_herrera"], wc["silence_PV"]["M_over_D_gm50_80_herrera"]),
        ("SST sil (n=1)", wc["silence_SST"]["D_over_S_ab_herrera"], wc["silence_SST"]["M_over_D_gm50_80_herrera"]),
        ("VIP sil (n=1)", wc["silence_VIP"]["D_over_S_ab_herrera"], wc["silence_VIP"]["M_over_D_gm50_80_herrera"]),
        ("L4 sil (n=3)", p2["moduleE_l4_and_swaps"]["l4_silenced_M"]["summary"]["D_over_S_ab_herrera"]["mean"],
         p2["moduleE_l4_and_swaps"]["l4_silenced_M"]["summary"]["M_over_D_gm50_80_herrera"]["mean"]),
        ("L4 τ swap (n=3)", p2["moduleE_l4_and_swaps"]["l4_pv_sst_tau_swap"]["summary"]["D_over_S_ab_herrera"]["mean"],
         p2["moduleE_l4_and_swaps"]["l4_pv_sst_tau_swap"]["summary"]["M_over_D_gm50_80_herrera"]["mean"]),
    ]
    xs = np.arange(len(sil_items))
    ax.bar(xs - 0.18, [r[1] for r in sil_items], 0.34, color=C_BLUE, label="D/S (α/β)")
    ax.bar(xs + 0.18, [r[2] for r in sil_items], 0.34, color=C_ORANGE, label="M/D (γ)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in sil_items], rotation=22, ha="right", fontsize=7.5)
    ax.set_ylabel("Spiking spectral ratio")
    ax.set_title("B. Interneuron & L4 Perturbations")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[2]
    l4_abs = p6["l4_isolation_absolute_band_powers_phase2"]
    intact_gm = [l4_abs["H3_intact_gm50_80_power_S_M_D"][k]["mean"] / 1000.0 for k in ("S", "M", "D")]
    l4iso_gm = [l4_abs["l4_isolated_gm50_80_power_S_M_D"][k]["mean"] / 1000.0 for k in ("S", "M", "D")]
    xc = np.arange(3)
    ax.bar(xc - 0.18, intact_gm, 0.34, color=C_GREEN, label="Intact column (n=3)")
    ax.bar(xc + 0.18, l4iso_gm, 0.34, color=C_PURPLE, label="L4 active, S/D clamped")
    for xi, (v1, v2) in enumerate(zip(intact_gm, l4iso_gm)):
        ax.text(xi - 0.18, v1 + 0.3, f"{v1:.1f}k", ha="center", fontsize=7.3)
        ax.text(xi + 0.18, v2 + 0.3, f"{v2:.1f}k" if v2 > 0 else "0 (clamped)", ha="center", fontsize=6.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(["L2/3 (S)", "L4 (M)", "L5/6 (D)"])
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("Absolute γ power [×10³ (spikes/s)²]")
    ax.set_title("C. L4 Intrinsic γ (S/D Clamped at −2 nA)")
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    _save_both(fig, "fig3_circuit_perturbations_herrera.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 4: Population-to-field divergence (SEMs, clean split kappa_D) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    ax = axes[0]
    p3_f = p3["part1_frozen_decomposition"]
    cf_labels = ["Diagonal\npower", "Zero-phase\ncovariance", "Gaussian\nproxy", "Sink-only\nmonopole", "Balanced\ndipole", "Distal tuft\ntargeting"]
    cf_gm = [
        p3_f["D0_diag_V1_r_gm40"]["mean"],
        p3_f["D1_mag0_V1_r_gm40"]["mean"],
        p3_f["morphology_swaps"]["K_synaptic_depth_proxy"]["V1_r_gm40"]["mean"],
        p3_f["morphology_swaps"]["K_sink_only_monopole"]["V1_r_gm40"]["mean"],
        p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P0_baseline_K_V1_macaque"]["V1_r_gm40"]["mean"],
        p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P2_distal_apical_tuft_targeting_D"]["V1_r_gm40"]["mean"],
    ]
    cf_sems = [
        p3_f["D0_diag_V1_r_gm40"]["sem"],
        p3_f["D1_mag0_V1_r_gm40"]["sem"],
        p3_f["morphology_swaps"]["K_synaptic_depth_proxy"]["V1_r_gm40"]["sem"],
        p3_f["morphology_swaps"]["K_sink_only_monopole"]["V1_r_gm40"]["sem"],
        p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P0_baseline_K_V1_macaque"]["V1_r_gm40"]["sem"],
        p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P2_distal_apical_tuft_targeting_D"]["V1_r_gm40"]["sem"],
    ]
    yp = np.arange(len(cf_labels))
    ax.barh(yp, cf_gm, xerr=cf_sems, capsize=2, color=[C_SKY, C_GRAY, C_GOLD, C_GOLD, C_ORANGE, C_GREEN], alpha=0.9)
    ax.axvline(0.0, color=C_DARK, lw=0.9)
    ax.set_yticks(yp)
    ax.set_yticklabels(cf_labels, fontsize=7.8)
    ax.set_xlim(-0.3, 1.0)
    ax.set_xlabel("Extracellular γ template correlation (r_γ)")
    ax.set_title("A. Frozen-Current Operator Counterfactuals (n = 3)")

    ax = axes[1]
    cc = p3_f["current_components"]
    comp_items = [
        ("AMPA ext", cc["AMPA_ext"]["V1_r_ab"]["mean"], cc["AMPA_ext"]["V1_r_ab"]["sem"]),
        ("AMPA rec", cc["AMPA_rec"]["V1_r_ab"]["mean"], cc["AMPA_rec"]["V1_r_ab"]["sem"]),
        ("GABA PV", cc["GABA_PV"]["V1_r_ab"]["mean"], cc["GABA_PV"]["V1_r_ab"]["sem"]),
        ("GABA SST", cc["GABA_SST"]["V1_r_ab"]["mean"], cc["GABA_SST"]["V1_r_ab"]["sem"]),
        ("Full sum", p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P0_baseline_K_V1_macaque"]["V1_r_ab"]["mean"],
         p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P0_baseline_K_V1_macaque"]["V1_r_ab"]["sem"]),
    ]
    xb = np.arange(len(comp_items))
    ax.bar(xb, [r[1] for r in comp_items], yerr=[r[2] for r in comp_items], capsize=3, color=[C_BLUE, C_BLUE, C_GREEN, C_GREEN, C_ORANGE])
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in comp_items], rotation=20, ha="right")
    ax.set_ylim(-0.25, 0.50)
    ax.set_ylabel("LFP α/β profile correlation (r_αβ)")
    ax.set_title("B. Depth-Profile Cancellation in Summed LFP (n = 3)")

    ax = axes[2]
    kc = p4["part2_quadratic_kappa_D_derivation"]["kappa_curves"]
    ks = sorted([float(k.replace("kappa_", "")) for k in kc])
    r_ab_k = [kc[f"kappa_{k}"]["full_r_ab"]["mean"] for k in ks]
    r_ab_s = [kc[f"kappa_{k}"]["full_r_ab"]["sem"] for k in ks]
    ax.errorbar(ks, r_ab_k, yerr=r_ab_s, fmt="o-", color=C_BLUE, lw=2, capsize=3, label="LFP r_αβ (±SEM)")
    ax.axvline(1.0, color=C_GRAY, ls=":", lw=1.0, label="Baseline κ_D = 1")
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
    ax.set_xlabel("Deep current scaling κ_D")
    ax.set_ylabel("LFP α/β correlation (r_αβ)")
    ax.set_title("C. Deep-Gain Readout Sensitivity (n = 3)")
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    _save_both(fig, "fig4_field_divergence_and_quadratic.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 5: 2x2 AMPA factorial (spiking D/S + LFP r_ab) & simultaneous plane ---
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.4))
    ax = axes[0]
    f_arms = [
        ("Base\n(2ms, 1×)", "A00_Baseline_tau2_w1"),
        ("Kin. only\n(6ms, 0.34×)", "A01_KineticsOnly_tau6_w0p3445"),
        ("Cond. only\n(2ms, 2.90×)", "A10_ConductanceOnly_tau2_w2p903"),
        ("Compound\n(6ms rec, 1×)", "A11_Compound_tau6_w1"),
    ]
    x = np.arange(4)
    rab_m = [p6["arms"][k]["metrics"]["P0_r_ab"]["mean"] for _, k in f_arms]
    rab_s = [p6["arms"][k]["metrics"]["P0_r_ab"]["sem"] for _, k in f_arms]
    ds_m = [p6["arms"][k]["metrics"]["D_over_S_ab_herrera"]["mean"] for _, k in f_arms]
    ds_s = [p6["arms"][k]["metrics"]["D_over_S_ab_herrera"]["sem"] for _, k in f_arms]
    ax.bar(x - 0.18, rab_m, 0.34, yerr=rab_s, capsize=2, color=C_BLUE, alpha=0.88, label="Balanced LFP r_αβ")
    ax.bar(x + 0.18, ds_m, 0.34, yerr=ds_s, capsize=2, color=C_ORANGE, alpha=0.88, label="Spiking D/S (α/β)")
    for xi, (_, k) in enumerate(f_arms):
        ax.scatter(np.full(8, xi - 0.18), p6["arms"][k]["metrics"]["P0_r_ab"]["values"], color=C_DARK, s=9, zorder=5, alpha=0.6)
        ax.scatter(np.full(8, xi + 0.18), p6["arms"][k]["metrics"]["D_over_S_ab_herrera"]["values"], color=C_DARK, s=9, zorder=5, alpha=0.6)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in f_arms], fontsize=7.5)
    ax.set_ylabel("LFP r_αβ / Spiking D/S (n = 8)")
    ax.set_title("A. 2×2 AMPA Factorial: LFP vs. Spiking D/S")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    pts = [
        ("Base (W_DD=1) + bal.", "Ref_H3_Baseline_WDD1", "P0", C_GRAY, "o"),
        ("Base (W_DD=1) + tuft", "Ref_H3_Baseline_WDD1", "P2", C_SKY, "s"),
        ("Cond-only + tuft", "A10_ConductanceOnly_tau2_w2p903", "P2", C_GREEN, "^"),
        ("Col-wide + bal.", "Ref_P5_ColWide_Exact", "P0", C_ORANGE, "D"),
        ("Col-wide + tuft", "Ref_P5_ColWide_Exact", "P2", C_BLUE, "*"),
        ("Base + 1 mm apical", "Ref_H3_Baseline_WDD1", "P4", C_PURPLE, "v"),
    ]
    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvline(0.0, color=C_GRAY, ls=":", lw=0.8)
    for lbl, ak, op, col, mk in pts:
        mx = p6["arms"][ak]["metrics"][f"{op}_r_ab"]["mean"]
        sx = p6["arms"][ak]["metrics"][f"{op}_r_ab"]["sem"]
        my = p6["arms"][ak]["metrics"][f"{op}_r_gm40"]["mean"]
        sy = p6["arms"][ak]["metrics"][f"{op}_r_gm40"]["sem"]
        ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt=mk, color=col, ms=8 if mk == "*" else 6, capsize=2, label=lbl, zorder=4)
    ax.set_xlim(-0.98, 0.42)
    ax.set_ylim(-0.15, 0.95)
    ax.set_xlabel("Extracellular LFP r_αβ")
    ax.set_ylabel("Extracellular LFP r_γ")
    ax.set_title("B. Simultaneous Recovery Plane (n = 8, ±SEM)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.1)

    ax = axes[2]
    d_h3 = p6["arms"]["Ref_H3_Baseline_WDD1"]["P4_polarity_vs_gradient_diag"]
    d_p5 = p6["arms"]["Ref_P5_ColWide_Exact"]["P4_polarity_vs_gradient_diag"]
    m_vals = [
        d_h3["deep_over_superficial_ab_power"]["mean"],
        d_p5["deep_over_superficial_ab_power"]["mean"],
        d_h3["middle_over_deep_ab_power"]["mean"],
        d_p5["middle_over_deep_ab_power"]["mean"],
    ]
    m_sems = [
        d_h3["deep_over_superficial_ab_power"]["sem"],
        d_p5["deep_over_superficial_ab_power"]["sem"],
        d_h3["middle_over_deep_ab_power"]["sem"],
        d_p5["middle_over_deep_ab_power"]["sem"],
    ]
    xc = np.arange(4)
    ax.bar(xc, m_vals, yerr=m_sems, capsize=3, color=[C_PURPLE, C_BLUE, C_ORANGE, C_GOLD])
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(["D/S\n(Base+1mm)", "D/S\n(ColW+1mm)", "M/D\n(Base+1mm)", "M/D\n(ColW+1mm)"], fontsize=7.5)
    ax.set_ylabel("Extracellular α/β power ratio")
    ax.set_title("C. Realistic 1 mm Apical Inverts D/S (r = −0.85)")

    fig.tight_layout()
    _save_both(fig, "fig5_ampa_kinetics_vs_conductance_and_joint_lfp.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 6: Log-log ephaptic scaling, unified VR + graded early divergence, and n=30 held-out utility ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    ax = axes[0]
    als_pos = [0.25, 0.5, 0.75, 1.0, 10.0, 50.0]
    ec_d = p6["ephaptic_physical_calibration_3seed"]
    p4_e = p4["part1_ephaptic_positive_control_audit"]["eph1_ladder_zero_kick"]
    dvs = [
        ec_d["alpha_0.25"]["dV_eph_rms_D_mV"]["mean"],
        ec_d["alpha_0.5"]["dV_eph_rms_D_mV"]["mean"],
        ec_d["alpha_0.75"]["dV_eph_rms_D_mV"]["mean"],
        ec_d["alpha_1.0"]["dV_eph_rms_D_mV"]["mean"],
        p4_e["alpha_10.0"]["dV_eph_rms_D_mV"]["mean"],
        p4_e["alpha_50.0"]["dV_eph_rms_D_mV"]["mean"],
    ]
    ax.loglog(als_pos, dvs, "o-", color=C_BLUE, lw=2, label="Deep ΔV_rms (mV)")
    ax.set_xlabel("Ephaptic coupling α_eph (log)")
    ax.set_ylabel("Somatic polarization ΔV_rms (mV, log)")
    ax.set_title("A. Linear Physical Field Scaling (n = 3)")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    vr = p7["part3_scaling_and_unified_vr"]["unified_van_rossum_3seed"]
    eg = p7["part3_scaling_and_unified_vr"]["early_0_500ms_graded_divergence_3seed"]
    vr_lbls = ["10 nA\nkick", "Endog.\n(α=1.0)", "Active\nsurr. (α=1)"]
    vr_m = [vr[k]["vr_unified"]["mean"] for k in ("kick_1e4pA", "endogenous_alpha1", "active_surrogate_alpha1")]
    vr_s = [vr[k]["vr_unified"]["sem"] for k in ("kick_1e4pA", "endogenous_alpha1", "active_surrogate_alpha1")]
    ax.bar(np.arange(3), vr_m, yerr=vr_s, capsize=3, color=[C_GOLD, C_ORANGE, C_SKY])
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(vr_lbls)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Unified Van Rossum distance (τ = 20 ms)")
    ax.set_title("B. Unified Divergence & Early 0–500 ms Inset")
    ax_in = ax.inset_axes([0.52, 0.14, 0.44, 0.42])
    als_g = [0.01, 0.1, 1.0, 10.0, 50.0]
    ax_in.semilogx(als_g, [eg[f"alpha_{a}"]["mean"] / 1000.0 for a in als_g], "o-", color=C_DARK, ms=3.5, lw=1.3)
    ax_in.set_xlabel("α_eph", fontsize=6.5)
    ax_in.set_ylabel("0–0.5s diffs (k)", fontsize=6.5)
    ax_in.tick_params(labelsize=6.0)

    ax = axes[2]
    p2u = p7["part2_ephaptic_utility_n50"]
    arms_u = [
        ("Acute α=0", p2u["acute_alpha_0.0"], C_GRAY),
        ("Acute α=1", p2u["acute_alpha_1.0"], C_BLUE),
        ("Act. Surr α=1", p2u["active_surrogate_alpha_1.0"], C_SKY),
        ("Acute 0.5mV/mm", p2u["acute_alpha_phys"], C_ORANGE),
        ("Act. Surr phys", p2u["active_surrogate_alpha_phys"], C_GOLD),
        ("Weak syn (α=0)", p2u["weak_synaptic_alt_alpha_0.0"], C_GREEN),
    ]
    xu = np.arange(len(arms_u))
    dp_m = [abs(a[1]["d_prime"]) for a in arms_u]
    dp_se = [a[1]["se_d_prime"] for a in arms_u]
    ax.bar(xu, dp_m, yerr=dp_se, capsize=3, color=[a[2] for a in arms_u])
    ax.set_xticks(xu)
    ax.set_xticklabels([a[0] for a in arms_u], rotation=22, ha="right", fontsize=7.2)
    ax.set_ylabel("Held-out |d'| (±SE, n = 30/class)")
    ax.set_ylim(0, 1.85)
    ax.set_title("C. Held-Out Utility: Null Within ±1.5 SE")

    fig.tight_layout()
    _save_both(fig, "fig6_ephaptic_calibration_and_utility.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)


def build_fixation_figures(
    fp3: dict[str, Any], fp4: dict[str, Any], fp5: dict[str, Any], fp7: dict[str, Any],
) -> None:
    # --- Figure 1: Unclipped paradigm, 4-pool/12D motor schematic + context->motor path ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.4))
    ax = axes[0]
    ax.set_xlim(-0.2, 9.6)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    slots = [("fx\n(500)", 0.0, False), ("P1\n(531)", 1.0, True), ("D1\n(500)", 2.0, False),
             ("P2\n(531)", 3.0, True), ("D2\n(500)", 4.0, False), ("P3\n(531)", 5.0, True),
             ("D3\n(500)", 6.0, False), ("P4\n(531)", 7.0, True), ("D4\n(500)", 8.0, False)]
    for lbl, x0, is_p in slots:
        fc = "#E6F2FA" if is_p else "#F3F4F6"
        ec = C_BLUE if is_p else C_GRAY
        ax.add_patch(mpatches.FancyBboxPatch((x0 + 0.08, 3.6), 0.84, 1.45, boxstyle="round,pad=0.05", fc=fc, ec=ec, lw=1.2))
        ax.text(x0 + 0.5, 4.32, lbl, ha="center", va="center", fontsize=7.4, fontweight="bold" if is_p else "normal")
    ax.add_patch(mpatches.FancyBboxPatch((0.2, 2.05), 8.6, 0.95, boxstyle="round,pad=0.08", fc="#FFF8EB", ec=C_GOLD, lw=1.2))
    ax.text(4.5, 2.52, "Block A (80% AAAB / 20% AAAA) ↔ Block B (80% AAAA / 20% AAAB) + Random RRRR (Zero Omissions)",
            ha="center", va="center", fontsize=7.6)
    ax.add_patch(mpatches.FancyBboxPatch((0.6, 0.45), 7.8, 1.05, boxstyle="round,pad=0.08", fc="#E8F6EE", ec=C_GREEN, lw=1.2))
    ax.text(4.5, 0.97, "2D Fixation Plant: m v' = u(t) + d(t) − β v  |  k_v = 0.0 (non-oracle)\nPulse-4 disturbance d(t) = ±p4 during P4 onset",
            ha="center", va="center", fontsize=7.6)
    ax.set_title("A. Omission-Free GLO Grammar & 2D Fixation Plant")

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch((0.3, 3.6), 2.7, 1.8, boxstyle="round,pad=0.1", fc="#E6F2FA", ec=C_BLUE, lw=1.3))
    ax.text(1.65, 4.5, "LGN Quadrature\nDoG Filters\n(45° A vs 135° B)", ha="center", va="center", fontsize=7.8)
    ax.add_patch(mpatches.FancyBboxPatch((3.6, 3.6), 2.8, 1.8, boxstyle="round,pad=0.1", fc="#E8F6EE", ec=C_GREEN, lw=1.3))
    ax.text(5.0, 4.5, "V1 LIF (160 cells)\n100 E, 30 PV, 30 SST\n650 ms STD", ha="center", va="center", fontsize=7.8)
    ax.add_patch(mpatches.FancyBboxPatch((7.0, 3.6), 2.7, 1.8, boxstyle="round,pad=0.1", fc="#FDF0E6", ec=C_ORANGE, lw=1.3))
    ax.text(8.35, 4.5, "Higher-Order RNN\n(80 E / 20 I)\nI→E rate homeostasis", ha="center", va="center", fontsize=7.8)
    ax.add_patch(mpatches.FancyBboxPatch((2.6, 0.45), 4.8, 1.65, boxstyle="round,pad=0.1", fc="#FFF8EB", ec=C_GOLD, lw=1.3))
    ax.text(5.0, 1.27, "4 Opponent ON/OFF Motor Pools\n(12-D filtered features, 3-factor node pert.)\nPost-decoder vs. spiking-pool context", ha="center", va="center", fontsize=7.6)
    ax.annotate("", xy=(3.55, 4.5), xytext=(3.05, 4.5), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.4))
    ax.annotate("", xy=(6.95, 4.5), xytext=(6.45, 4.5), arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.4))
    ax.annotate("", xy=(6.6, 2.2), xytext=(8.1, 3.55), arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.5))
    ax.text(8.15, 2.75, "Predictive\nContext", ha="center", va="center", fontsize=7.2, color=C_ORANGE, fontweight="bold")
    ax.annotate("", xy=(5.0, 2.2), xytext=(5.0, 3.55), arrowprops=dict(arrowstyle="<->", color=C_GREEN, lw=1.4))
    ax.text(4.15, 2.85, "Gaze / Fixation", ha="center", va="center", fontsize=7.1, color=C_GREEN)
    ax.set_title("B. Visual Hierarchy, Motor Pools & Context→Motor Path")

    fig.tight_layout()
    _save_both(fig, "fig1_paradigm_and_coupled_architecture.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 2: 8x200 Six-controller ladder (with error bars, oracle C1 effort) ---
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.4))
    lad = fp7["part3_ladder_and_consolidation_8x200"]["ladder_8x200"]
    regs = [
        ("Nominal\n(β=0.50, m=1)", "beta0.50_m1.0_d0ms"),
        ("Low damp.\n(β=0.05, m=1)", "beta0.05_m1.0_d0ms"),
        ("Zero damp.\n(β=0.00, m=1)", "beta0.00_m1.0_d0ms"),
        ("High inertia\n(β=0.10, m=2)", "beta0.10_m2.0_d0ms"),
        ("Delayed 40ms\n(β=0.15, m=1)", "beta0.15_m1.0_d40ms"),
    ]
    ctrls = [
        ("Pos-only P (spk)", "C0_Position_only_P", C_GRAY),
        ("Exact-vel PD (oracle)", "C1_Exact_Velocity_PD_Oracle", C_DARK),
        ("Causal filt. PD", "C2_Causal_Filtered_PD", C_SKY),
        ("Rate ON/OFF", "C3_Rate_Based_Opponent_ON_OFF", C_GOLD),
        ("Frozen spk ON/OFF", "C4_Frozen_Spiking_ON_OFF", C_BLUE),
        ("Plastic spk (gated)", "C5_Plastic_Spiking_ON_OFF_A4", C_GREEN),
    ]
    ax = axes[0]
    xr = np.arange(len(regs))
    bw = 0.13
    for ci, (clbl, ck, col) in enumerate(ctrls):
        vals = [lad[rk]["controllers"][ck]["valid_rate"]["mean"] * 100.0 for _, rk in regs]
        sems = [lad[rk]["controllers"][ck]["valid_rate"]["sem"] * 100.0 for _, rk in regs]
        ax.bar(xr + (ci - 2.5) * bw, vals, bw, yerr=sems, capsize=1.5, color=col, label=clbl)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[0] for r in regs], fontsize=7.5)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Valid fixation rate (%, n = 8 × 200)")
    ax.set_title("A. Six-Controller Ladder Across 5 Regimes (k_v = 0)")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.0)

    ax = axes[1]
    b0c = lad["beta0.00_m1.0_d0ms"]["controllers"]
    c_short = ["Pos-only\nP (spk)", "Oracle\nPD", "Causal\nPD", "Rate\nON/OFF", "Frozen\nON/OFF", "Plastic\nON/OFF"]
    eff_m = [b0c[ck]["effort_u2"]["mean"] for _, ck, _ in ctrls]
    eff_s = [b0c[ck]["effort_u2"]["sem"] for _, ck, _ in ctrls]
    spk_m = [b0c[ck]["spikes_per_trial"]["mean"] / 1000.0 for _, ck, _ in ctrls]
    xc = np.arange(6)
    ax.bar(xc - 0.17, eff_m, 0.34, yerr=eff_s, capsize=2, color=C_PURPLE, label="Effort <u²>")
    ax.set_ylabel("Mean control effort <u²>", color=C_PURPLE)
    ax.set_ylim(0, 11.2)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xc + 0.17, spk_m, 0.34, color=C_SKY, label="Spikes/trial (×10³)")
    for xi, (ck, sv) in enumerate(zip([c[1] for c in ctrls], spk_m)):
        if sv == 0.0:
            ax2.text(xi + 0.17, 0.4, "n/a", ha="center", fontsize=6.8, color=C_GRAY)
    ax2.set_ylabel("Spikes per trial (×10³)", color=C_BLUE)
    ax2.set_ylim(0, 25.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_short, fontsize=7.4)
    ax.set_title("B. Control Effort (Including Oracle) & Spike Cost (β=0)")

    fig.tight_layout()
    _save_both(fig, "fig2_six_controller_ladder_and_resources.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 3: Real Open-Loop Measured Describing Function + 8x200 5-Arm Consolidation ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    df = fp7["part2_measured_describing_function"]
    amps = [0.25, 0.50, 1.00, 1.50]
    df_arms = [
        ("Causal PD", "C2_Causal_Filtered_PD", C_SKY, "s-"),
        ("Rate ON/OFF", "C3_Rate_Based_Opponent_ON_OFF", C_GOLD, "^-"),
        ("Spiking ON/OFF (W_t2)", "C4_Frozen_Spiking_ON_OFF", C_BLUE, "o-"),
        ("Spiking Symmetrized", "C4_Symmetrized_Spiking_ON_OFF", C_GREEN, "D-"),
    ]
    ax = axes[0]
    for lbl, ck, col, fmt in df_arms:
        ax.plot(amps, [df[ck]["f_2.0Hz"][f"A_{a}"]["gain_mag"] for a in amps], fmt, color=col, lw=1.8, label=lbl)
    ax.set_xlabel("Sinusoidal input amplitude A (2.0 Hz)")
    ax.set_ylabel("Measured gain |G(A, 2 Hz)|")
    ax.set_title("A. Real Open-Loop Describing Function Gain")
    ax.legend(frameon=False, loc="upper right", fontsize=7.1)

    ax = axes[1]
    for lbl, ck, col, fmt in df_arms:
        ax.plot(amps, [df[ck]["f_2.0Hz"][f"A_{a}"]["dc_bias"] for a in amps], fmt, color=col, lw=1.8, label=lbl)
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
    ax.set_xlabel("Sinusoidal input amplitude A (2.0 Hz)")
    ax.set_ylabel("Measured DC motor bias")
    ax.set_title("B. Asymmetric Weight Bias Eliminated by Symmetrization")
    ax.legend(frameon=False, loc="lower left", fontsize=7.1)

    ax = axes[2]
    cons = fp7["part3_ladder_and_consolidation_8x200"]["consolidation_8x200"]
    c_regs = [("β=0.50", "beta0.50_m1.0_d0ms"), ("β=0.00", "beta0.00_m1.0_d0ms"), ("β=0.10, m=2", "beta0.10_m2.0_d0ms"), ("β=0.15, 40ms", "beta0.15_m1.0_d40ms")]
    c_arms = [
        ("Frozen", "A0_Frozen_ZeroShot", C_GRAY),
        ("Unconstrained", "A1_Unconstrained_Online", C_ORANGE),
        ("Low-noise", "A2_LowNoise_ExplorationGated", C_SKY),
        ("Ratio-pres.", "A3_DampingRatio_Preserving_Online", C_PURPLE),
        ("Perf-gated", "A4_PerformanceGated_Consolidation", C_GREEN),
    ]
    xc = np.arange(len(c_regs))
    bw = 0.15
    for ai, (albl, ak, col) in enumerate(c_arms):
        vm = [cons[rk][ak]["valid_rate"]["mean"] * 100.0 for _, rk in c_regs]
        vs = [cons[rk][ak]["valid_rate"]["sem"] * 100.0 for _, rk in c_regs]
        ax.bar(xc + (ai - 2.0) * bw, vm, bw, yerr=vs, capsize=1.5, color=col, label=albl)
    ax.set_xticks(xc)
    ax.set_xticklabels([r[0] for r in c_regs], fontsize=7.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Valid fixation (%, n = 8 × 200)")
    ax.set_title("C. Online Consolidation vs. Drift (5 Arms)")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=6.8)

    fig.tight_layout()
    _save_both(fig, "fig3_stability_transfer_and_consolidation.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 4: Assigned hierarchy with inset for intact ~1 Hz vs 15 Hz ablation ---
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3))
    pb3 = fp3["partB_8seed_spiking_hierarchy"]
    ax = axes[0]
    prots = [
        ("Main GLO", pb3["P1_Main_GLO"]["contrasts"]),
        ("Ctx frozen", pb3["P2_Adaptation_Control_ContextFrozen"]["contrasts"]),
        ("Ablate H inh.", pb3["P4_ablate_H_context_inh"]["contrasts"]),
        ("Ablate TD fb", pb3["P4_ablate_topdown_H_to_V1"]["contrasts"]),
    ]
    xp = np.arange(4)
    w = 0.25
    for idx, (pool, col) in enumerate((("V1_E", C_SKY), ("H_seq", C_BLUE), ("H_err", C_ORANGE))):
        means = [pr[1][pool]["global_oddball_pooled"]["mean_delta_hz"] for pr in prots]
        sems = [pr[1][pool]["global_oddball_pooled"]["sem_delta_hz"] for pr in prots]
        ax.bar(xp + (idx - 1) * w, means, w, yerr=sems, capsize=2, color=col, label=pool)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in prots], rotation=18, ha="right", fontsize=7.5)
    ax.set_ylabel("Matched global oddball Δ rate (Hz)")
    ax.set_title("A. Assigned Hierarchy & Ablations (n = 8)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)
    ax_in = ax.inset_axes([0.14, 0.45, 0.46, 0.36])
    for idx, (pool, col) in enumerate((("V1_E", C_SKY), ("H_seq", C_BLUE), ("H_err", C_ORANGE))):
        ax_in.bar(idx, prots[0][1][pool]["global_oddball_pooled"]["mean_delta_hz"],
                  yerr=prots[0][1][pool]["global_oddball_pooled"]["sem_delta_hz"], capsize=2, color=col)
    ax_in.axhline(0.0, color=C_DARK, lw=0.7)
    ax_in.set_xticks([0, 1, 2])
    ax_in.set_xticklabels(["V1", "H_seq", "H_err"], fontsize=6.5)
    ax_in.set_title("Main GLO zoom", fontsize=6.8)
    ax_in.tick_params(labelsize=6.5)

    ax = axes[1]
    pb4 = fp4["partB_continuous_unsignaled_reversal"]
    r_arms = [
        ("Intact", pb4["Intact_Continuous_Stream"]["matched_history_control"]),
        ("Ctx removed", pb4["Context_Input_Removed"]["matched_history_control"]),
        ("Top-down abl.", pb4["TopDown_Ablated"]["matched_history_control"]),
    ]
    xr = np.arange(3)
    for idx, (pool, col) in enumerate((("V1_E", C_SKY), ("H_seq", C_BLUE), ("H_err", C_ORANGE))):
        means = [ar[1][pool]["pooled_matched_history"]["mean_delta_hz"] for ar in r_arms]
        sems = [ar[1][pool]["pooled_matched_history"]["sem_delta_hz"] for ar in r_arms]
        ax.bar(xr + (idx - 1) * w, means, w, yerr=sems, capsize=2, color=col, label=pool)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[0] for r in r_arms])
    ax.set_ylabel("Matched-history Δ rate (Hz)")
    ax.set_title("B. Unsignaled 240-Trial Reversal (n = 8)")

    ax = axes[2]
    ols = pb4["Intact_Continuous_Stream"]["functional_identity_matrix"]
    pools_o = [("V1 E", "V1_E"), ("H_alt", "H_alt"), ("H_rep", "H_rep"), ("H_seq", "H_seq"), ("H_err", "H_err")]
    xo = np.arange(len(pools_o))
    ax.bar(xo - 0.17, [ols[p[1]]["partial_R2"]["local_alt"] for p in pools_o], 0.34, color=C_GREEN, label="Local alt. R²")
    ax.bar(xo + 0.17, [ols[p[1]]["partial_R2"]["global_oddball"] for p in pools_o], 0.34, color=C_ORANGE, label="Global oddball R²")
    ax.set_xticks(xo)
    ax.set_xticklabels([p[0] for p in pools_o])
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Pooled single-trial OLS partial R²")
    ax.set_title("C. Assigned Pool Selectivity (H_alt/H_rep)")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save_both(fig, "fig4_hierarchical_context_and_ablations.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 5: De-confounded 8x8 plastic RNN vs static controls ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    r8 = fp7["part4_deconfounded_rnn_8x8"]
    arms_r = [("Plastic RNN", "M2", C_BLUE), ("Init. Static", "M3", C_GRAY), ("Scalar Static", "M3c", C_ORANGE)]
    ax = axes[0]
    xr = np.arange(3)
    ax.bar(xr - 0.17, [r8[k]["per_neuron_rate_sd_hz"]["mean"] for _, k, _ in arms_r], 0.34,
           yerr=[r8[k]["per_neuron_rate_sd_hz"]["sem"] for _, k, _ in arms_r], capsize=2, color=C_SKY, label="Per-neuron rate SD (Hz)")
    ax.bar(xr + 0.17, [math.sqrt(r8[k]["trial_to_trial_var_hz2"]["mean"]) for _, k, _ in arms_r], 0.34,
           color=C_ORANGE, label="Trial-to-trial SD (Hz)")
    ax.set_xticks(xr)
    ax.set_xticklabels([l for l, _, _ in arms_r])
    ax.set_ylabel("Firing-rate SD (Hz, n = 8 × 8)")
    ax.set_title("A. Operating-Point Variance Structure")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    mh_hz = [r8[k]["matched_history_hz"]["mean"] for _, k, _ in arms_r]
    mh_se = [r8[k]["matched_history_hz"]["sem"] for _, k, _ in arms_r]
    ax.bar(xr, mh_hz, yerr=mh_se, capsize=3, color=[c for _, _, c in arms_r], alpha=0.85)
    for xi, (_, k, _) in enumerate(arms_r):
        ax.scatter(np.full(8, xi), r8[k]["matched_history_hz"]["per_seed_deltas"], color=C_DARK, s=14, zorder=5)
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for l, _, _ in arms_r])
    ax.set_ylabel("Matched-history Δ rate (Hz)")
    ax.set_title("B. Counterbalanced Contrast (p_sf = 0.73 vs Static)")

    ax = axes[2]
    ev_m = [r8[k]["strict_even_pop_sign_cv"]["mean"] for _, k, _ in arms_r]
    ev_s = [r8[k]["strict_even_pop_sign_cv"]["sem"] for _, k, _ in arms_r]
    cr_m = [r8[k]["cross_epoch_pop_sign_cv"]["mean"] for _, k, _ in arms_r]
    cr_s = [r8[k]["cross_epoch_pop_sign_cv"]["sem"] for _, k, _ in arms_r]
    ax.bar(xr - 0.17, ev_m, 0.34, yerr=ev_s, capsize=2, color=C_SKY, label="Odd→Even CV")
    ax.bar(xr + 0.17, cr_m, 0.34, yerr=cr_s, capsize=2, color=C_GREEN, label="Cross-Epoch CV")
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for l, _, _ in arms_r])
    ax.set_ylabel("Sign-aligned Δ rate (Hz)")
    ax.set_title("C. Generalization: Static > Plastic (p = 0.36)")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save_both(fig, "fig5_assigned_vs_learned_context_controls.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 6: 7-arm pulse-4 dose-response & same-session unified plastic 960r ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3))
    dr = fp7["part1_causal_pulse4_dose_response"]["dose_response"]
    amps_p = [14, 18, 20, 22, 25, 30]
    ax = axes[0]
    u_lines = [
        ("Reactive (U0)", "U0_Reactive_Only", C_GRAY, "o--"),
        ("Ideal-obs. (U1)", "U1_IdealObserver_Bound", C_GREEN, "s-"),
        ("Plastic post-dec (U2)", "U2_Plastic_RNN_PostDecoder", C_BLUE, "^-"),
        ("Plastic spk-pool (U2s)", "U2s_Plastic_RNN_SpikingPool", C_PURPLE, "v-"),
        ("Static scalar (U3b)", "U3b_Static_RNN_M3c_SameReadout", C_ORANGE, "d:"),
        ("Const. carrier (U3c)", "U3c_Constant_Carrier_SameReadout", C_GOLD, "*-"),
    ]
    for lbl, uk, col, fmt in u_lines:
        ym = [dr[f"p4_{a}"]["arms"][uk]["valid_rate"]["mean"] * 100.0 for a in amps_p]
        ax.plot(amps_p, ym, fmt, color=col, lw=1.6, ms=5, label=lbl)
    ax.set_xlabel("Pulse-4 disturbance amplitude")
    ax.set_ylabel("Valid fixation rate (%, n = 8)")
    ax.set_ylim(-5, 108)
    ax.set_title("A. 7-Arm Pulse-4 Dose–Response (Constant = 73%)")
    ax.legend(frameon=False, loc="lower left", fontsize=6.6)

    ax = axes[1]
    u960 = fp7["part4_unified_plastic_960r_session"]
    ra = np.array(u960["Block_A"]["rolling_50_accuracy"]) * 100.0
    rb = np.array(u960["Block_B"]["rolling_50_accuracy"]) * 100.0
    ax.plot(np.arange(len(ra)) * 10 + 25, ra, "o-", ms=2.5, color=C_BLUE, lw=1.4, label=f"Block A ({u960['Block_A']['attempted_rate']*100:.1f}%)")
    ax.plot(np.arange(len(rb)) * 10 + 25, rb, "s-", ms=2.5, color=C_ORANGE, lw=1.4, label=f"Block B ({u960['Block_B']['attempted_rate']*100:.1f}%)")
    ax.set_xlabel("Attempted trial index (same unified session)")
    ax.set_ylabel("Rolling 50-trial accuracy (%)")
    ax.set_ylim(55, 100)
    ax.set_title("B. Unified Plastic 960-Reward Trajectories")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[2]
    ci_items = [
        ("Block A\nMVUE", u960["Block_A"]["p_mvue"] * 100, u960["Block_A"]["exact_ci95"][0] * 100, u960["Block_A"]["exact_ci95"][1] * 100, C_BLUE),
        ("Block A\nBlk-20 Boot", u960["Block_A"]["attempted_rate"] * 100, u960["Block_A"]["moving_block_bootstrap_95ci"]["block_20"][0] * 100, u960["Block_A"]["moving_block_bootstrap_95ci"]["block_20"][1] * 100, C_SKY),
        ("Block B\nMVUE", u960["Block_B"]["p_mvue"] * 100, u960["Block_B"]["exact_ci95"][0] * 100, u960["Block_B"]["exact_ci95"][1] * 100, C_ORANGE),
        ("Block B\nBlk-20 Boot", u960["Block_B"]["attempted_rate"] * 100, u960["Block_B"]["moving_block_bootstrap_95ci"]["block_20"][0] * 100, u960["Block_B"]["moving_block_bootstrap_95ci"]["block_20"][1] * 100, C_GOLD),
    ]
    for xi, (_, mu, lo, hi, col) in enumerate(ci_items):
        ax.errorbar(xi, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ms=7, capsize=5, lw=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([c[0] for c in ci_items], fontsize=7.6)
    ax.set_ylim(72, 86)
    ax.set_ylabel("Success rate & 95% CI (%)")
    ax.set_title("C. Same-Session MVUE vs. Block-Bootstrap CIs")

    fig.tight_layout()
    _save_both(fig, "fig6_causal_utilization_and_960r_session.png", FIX_PAPER_FIG, FIX_DOCS_FIG)


def main() -> None:
    p2 = json.loads((RES_LANSA / "lansa_herrera_phase2_v1.json").read_text(encoding="utf-8"))
    p3 = json.loads((RES_LANSA / "lansa_herrera_phase3_v1.json").read_text(encoding="utf-8"))
    p4 = json.loads((RES_LANSA / "lansa_herrera_phase4_v1.json").read_text(encoding="utf-8"))
    p6 = json.loads((RES_LANSA / "lansa_herrera_phase6_kinetics_and_joint_v1.json").read_text(encoding="utf-8"))
    p7 = json.loads((RES_LANSA / "lansa_herrera_phase7_fable_p0_v1.json").read_text(encoding="utf-8"))
    build_lansa_figures(p2, p3, p4, p6, p7)

    fp3 = json.loads((RES_FIX / "fixation_glo_phase3_2025_v1.json").read_text(encoding="utf-8"))
    fp4 = json.loads((RES_FIX / "fixation_glo_phase4_2025_v1.json").read_text(encoding="utf-8"))
    fp5 = json.loads((RES_FIX / "fixation_glo_phase5_2025_v1.json").read_text(encoding="utf-8"))
    fp7 = json.loads((RES_FIX / "fixation_glo_phase7_fable_p0_v1.json").read_text(encoding="utf-8"))
    build_fixation_figures(fp3, fp4, fp5, fp7)
    print("GENERATED ALL 12 PHASE 7 FIGURES CLEANLY")


if __name__ == "__main__":
    main()
