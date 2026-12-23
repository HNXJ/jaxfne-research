#!/usr/bin/env python3
"""Generate 12 publication-grade narrative figures (6 LANSA + 6 Fixation-GLO) from sealed Phase 2-6 JSONs.

Uses /home/hamm/.venvs/jomission058/bin/python (CPU only, zero GPU needed).
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES_LANSA = ROOT / "results" / "lansa_divergence"
RES_FIX = ROOT / "results" / "fixation_boat"

LANSA_PAPER_FIG = ROOT / "paper" / "_archive" / "jomission_lansa_v3_herrera" / "figures"
LANSA_DOCS_FIG = ROOT / "docs" / "laminar_motif" / "figures"
FIX_PAPER_FIG = ROOT / "paper" / "_archive" / "jomission_fixation_glo_v1" / "figures"
FIX_DOCS_FIG = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures"

for d in (LANSA_PAPER_FIG, LANSA_DOCS_FIG, FIX_PAPER_FIG, FIX_DOCS_FIG):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GOLD = "#E69F00"
C_GRAY = "#6C757D"
C_DARK = "#212529"


def _save_both(fig: plt.Figure, fname: str, paper_dir: Path, docs_dir: Path) -> None:
    p1 = paper_dir / fname
    p2 = docs_dir / fname
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    shutil.copy2(p1, p2)
    plt.close(fig)


def build_lansa_figures(
    p2: dict[str, Any],
    p3: dict[str, Any],
    p4: dict[str, Any],
    p6: dict[str, Any],
    eph: dict[str, Any],
) -> None:
    # --- Figure 1: Macaque-oriented cortical architecture & biological provenance ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # Panel A: Clean 3-layer circuit & field schematic
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A. Macaque-Oriented Cortical Column & Field Operator")
    layer_specs = [
        ("Superficial (L2/3)", 6.8, "#DCEEF8", "E, PV, SST, VIP"),
        ("Middle (L4)", 3.8, "#E2F4EA", "E, PV, SST, VIP"),
        ("Deep (L5/6)", 0.8, "#FCE8DC", "E, PV, SST, VIP"),
    ]
    for lname, y0, col, pops in layer_specs:
        rect = patches.FancyBboxPatch((0.6, y0), 6.2, 2.3, boxstyle="round,pad=0.15", facecolor=col, edgecolor=C_DARK, lw=1.0)
        ax.add_patch(rect)
        ax.text(1.0, y0 + 1.55, lname, fontweight="bold", fontsize=9.5, color=C_DARK)
        ax.text(1.0, y0 + 0.65, pops, fontsize=8.3, color="#333333")

    # Arrows: LGN -> L4, L4 -> L2/3, L2/3 <-> L5/6, Kirchhoff K(w) -> LFP, Ephaptic loop
    ax.annotate("LGN DoG\nDrive", xy=(0.6, 5.0), xytext=(-0.3, 5.0),
                arrowprops=dict(arrowstyle="->", lw=1.5, color=C_GREEN), fontsize=8.2, va="center", ha="center", fontweight="bold")
    ax.annotate("", xy=(3.6, 6.75), xytext=(3.6, 6.15), arrowprops=dict(arrowstyle="->", lw=1.6, color=C_BLUE))
    ax.annotate("", xy=(3.0, 3.15), xytext=(3.0, 6.75), arrowprops=dict(arrowstyle="<->", lw=1.4, color=C_ORANGE))
    ax.annotate("", xy=(4.4, 3.15), xytext=(4.4, 3.75), arrowprops=dict(arrowstyle="<->", lw=1.4, color=C_PURPLE))

    # Forward LFP & Ephaptic boxes on right
    lfp_box = patches.FancyBboxPatch((7.5, 5.6), 2.3, 2.7, boxstyle="round,pad=0.15", facecolor="#F4F4F6", edgecolor=C_BLUE, lw=1.2)
    ax.add_patch(lfp_box)
    ax.text(8.65, 7.6, "Extracellular\nLFP Operator", ha="center", va="center", fontweight="bold", fontsize=8.8, color=C_BLUE)
    ax.text(8.65, 6.3, "V(ω) = K(ω) I(ω)\nKirchhoff ΣI = 0", ha="center", va="center", fontsize=8.0)

    eph_box = patches.FancyBboxPatch((7.5, 1.5), 2.3, 2.7, boxstyle="round,pad=0.15", facecolor="#FFF6E5", edgecolor=C_GOLD, lw=1.2)
    ax.add_patch(eph_box)
    ax.text(8.65, 3.5, "Endogenous\nEphaptic Loop", ha="center", va="center", fontweight="bold", fontsize=8.8, color=C_ORANGE)
    ax.text(8.65, 2.2, "I_eph = α C_eph q\n0.009–0.061 mV/mm", ha="center", va="center", fontsize=7.8)

    ax.annotate("", xy=(7.45, 7.0), xytext=(6.85, 7.0), arrowprops=dict(arrowstyle="->", lw=1.5, color=C_BLUE))
    ax.annotate("", xy=(6.85, 2.8), xytext=(7.45, 2.8), arrowprops=dict(arrowstyle="<->", lw=1.5, color=C_ORANGE))

    # Panel B: Chen 2023 macaque laminar cell-type composition (N=1350)
    ax = axes[1]
    layers = ["L2/3 (S)", "L4 (M)", "L5/6 (D)"]
    # Exact pop_slices counts from build_independent_column_spec(include_vip=True, n_total=1350, seed=0)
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
    ax.set_title("B. Macaque V1 Composition (Chen 2023)")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Quantitative Herrera reference match (full column vs target bands)
    ax = axes[2]
    h3_sm = p2["moduleA_hypotheses"]["H3_canonical_macaque_ephaptic"]["summary"]
    obs_names = ["L2/3 E\n(Hz)", "L4 E\n(Hz)", "L5/6 E\n(Hz)", "L4 PV\n(Hz)", "D/S\n(α/β)", "M/D\n(γ)"]
    obs_vals = [
        h3_sm["pop_rates_mean_hz"]["S_E"],
        h3_sm["pop_rates_mean_hz"]["M_E"],
        h3_sm["pop_rates_mean_hz"]["D_E"],
        h3_sm["pop_rates_mean_hz"]["M_PV"],
        h3_sm["D_over_S_ab_herrera"]["mean"],
        h3_sm["M_over_D_gm50_80_herrera"]["mean"],
    ]
    # Normalize by target midpoint for clean multi-unit display with annotated values
    tgt_mid = [2.75, 4.5, 6.0, 18.5, 1.0, 1.0]
    norm_v = [v / m for v, m in zip(obs_vals, tgt_mid)]
    bars = ax.bar(np.arange(6), norm_v, color=[C_BLUE, C_BLUE, C_BLUE, C_ORANGE, C_GREEN, C_GREEN], alpha=0.88)
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0, label="Reference midpoint / threshold")
    for b, val in zip(bars, obs_vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(obs_names, fontsize=7.8)
    ax.set_ylim(0, 2.05)
    ax.set_ylabel("Normalized to reference")
    ax.set_title("C. Spectrum-Blind Physiological Match")
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Macaque-Oriented Cortical Column Architecture & Physiological Benchmarks")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig1_architecture_and_provenance.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 2: Emergence & preservation of population spectral motifs ---
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    ax = axes[0]
    hyps = [
        ("Untrained", "H0_untrained_async"),
        ("Like-to-like", "H1_like_to_like_tuned"),
        ("Rec. balance", "H2_physiologic_rec_balance"),
        ("Full + ephaptic", "H3_canonical_macaque_ephaptic"),
    ]
    ds_m = [p2["moduleA_hypotheses"][k]["summary"]["D_over_S_ab_herrera"]["mean"] for _, k in hyps]
    ds_s = [p2["moduleA_hypotheses"][k]["summary"]["D_over_S_ab_herrera"]["sem"] for _, k in hyps]
    md_m = [p2["moduleA_hypotheses"][k]["summary"]["M_over_D_gm50_80_herrera"]["mean"] for _, k in hyps]
    md_s = [p2["moduleA_hypotheses"][k]["summary"]["M_over_D_gm50_80_herrera"]["sem"] for _, k in hyps]
    x = np.arange(4)
    w = 0.36
    ax.bar(x - w / 2, ds_m, w, yerr=ds_s, capsize=3, color=C_BLUE, label="D/S (10–30 Hz)")
    ax.bar(x + w / 2, md_m, w, yerr=md_s, capsize=3, color=C_ORANGE, label="M/D (50–80 Hz)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in hyps], rotation=15, ha="right")
    ax.set_ylabel("Spiking spectral ratio")
    ax.set_title("A. Emergence Across Circuit Mechanisms (n = 3)")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Stimulus preservation (Spont vs Grating vs Natural-scene)
    ax = axes[1]
    mod_b = p2["moduleB_spont_gratings_natural"]
    r_sg = mod_b["sl_similarity_spont_vs_gratings"]["pearson_r"]
    ssim_sg = mod_b["sl_similarity_spont_vs_gratings"]["ssim"]
    r_sn = mod_b["sl_similarity_spont_vs_natural"]["pearson_r"]
    ssim_sn = mod_b["sl_similarity_spont_vs_natural"]["ssim"]
    xb = np.arange(2)
    ax.bar(xb - 0.18, [r_sg, r_sn], 0.34, color=C_GREEN, label="Pearson r")
    ax.bar(xb + 0.18, [ssim_sg, ssim_sn], 0.34, color=C_SKY, label="SSIM")
    for xi, (rv, sv) in enumerate(((r_sg, ssim_sg), (r_sn, ssim_sn))):
        ax.text(xi - 0.18, rv + 0.02, f"{rv:.2f}", ha="center", fontsize=8.2)
        ax.text(xi + 0.18, sv + 0.02, f"{sv:.2f}", ha="center", fontsize=8.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(["Spont vs. Grating", "Spont vs. 1/f² Natural"])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Spectrolaminar map similarity")
    ax.set_title("B. Stimulus-Invariant Motif Preservation")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Finite-size scaling (N=1350 -> 2700 -> 4050)
    ax = axes[2]
    ns = [1350, 2700, 4050]
    mod_g = p2["moduleG_finite_size_scaling"]
    ds_g = [mod_g[f"N_{n}"]["D_over_S_ab_herrera"] for n in ns]
    md_g = [mod_g[f"N_{n}"]["M_over_D_gm50_80_herrera"] for n in ns]
    lfp_gm = [mod_g[f"N_{n}"]["V1_r_gm40"] for n in ns]
    ax.plot(ns, ds_g, "o-", color=C_BLUE, lw=2, label="Spike D/S (α/β)")
    ax.plot(ns, md_g, "s-", color=C_ORANGE, lw=2, label="Spike M/D (γ)")
    ax.plot(ns, lfp_gm, "^--", color=C_GREEN, lw=2, label="Physical LFP r_γ")
    ax.axhline(1.0, color=C_DARK, ls=":", lw=0.9)
    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.set_xticks(ns)
    ax.set_xlabel("Column size N (neurons)")
    ax.set_ylabel("Ratio / LFP correlation")
    ax.set_title("C. Finite-Size Scaling (Preserved & Elevated)")
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Spectrum-Blind Emergence, Stimulus Preservation, and Finite-Size Scaling")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig2_population_motif_emergence.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 3: Circuit mechanisms, perturbations & L4 absolute powers ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Contrast & TF modulation on D/S_ab and M/D_gm
    ax = axes[0]
    cs = p2["moduleC_contrast_and_tf"]["contrast_sweep"]
    c_vals = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8]
    c_ds = [float(cs[f"c_{c}"]["D_over_S_ab_herrera"]) for c in c_vals]
    c_md = [float(cs[f"c_{c}"]["M_over_D_gm50_80_herrera"]) for c in c_vals]
    ax.plot(c_vals, c_ds, "o-", color=C_BLUE, lw=2, label="D/S (α/β)")
    ax.plot(c_vals, c_md, "s-", color=C_ORANGE, lw=2, label="M/D (γ)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xlabel("Grating contrast")
    ax.set_ylabel("Spiking spectral ratio")
    ax.set_title("A. Contrast Modulation")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Whole-column & layer-specific inhibitory silencing
    ax = axes[1]
    wc = p2["moduleD_silencing"]["whole_column"]
    lsil = p2["moduleD_silencing"]["layer_specific"]
    sil_items = [
        ("Intact", h3_sm["D_over_S_ab_herrera"]["mean"], h3_sm["M_over_D_gm50_80_herrera"]["mean"]),
        ("PV sil (all)", wc["silence_PV"]["D_over_S_ab_herrera"], wc["silence_PV"]["M_over_D_gm50_80_herrera"]),
        ("SST sil (all)", wc["silence_SST"]["D_over_S_ab_herrera"], wc["silence_SST"]["M_over_D_gm50_80_herrera"]),
        ("VIP sil (all)", wc["silence_VIP"]["D_over_S_ab_herrera"], wc["silence_VIP"]["M_over_D_gm50_80_herrera"]),
        ("L4 sil", p2["moduleE_l4_and_swaps"]["l4_silenced_M"]["summary"]["D_over_S_ab_herrera"]["mean"],
         p2["moduleE_l4_and_swaps"]["l4_silenced_M"]["summary"]["M_over_D_gm50_80_herrera"]["mean"]),
        ("L4 PV↔SST τ", p2["moduleE_l4_and_swaps"]["l4_pv_sst_tau_swap"]["summary"]["D_over_S_ab_herrera"]["mean"],
         p2["moduleE_l4_and_swaps"]["l4_pv_sst_tau_swap"]["summary"]["M_over_D_gm50_80_herrera"]["mean"]),
    ]
    xs = np.arange(len(sil_items))
    ax.bar(xs - 0.18, [r[1] for r in sil_items], 0.34, color=C_BLUE, label="D/S (α/β)")
    ax.bar(xs + 0.18, [r[2] for r in sil_items], 0.34, color=C_ORANGE, label="M/D (γ)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in sil_items], rotation=22, ha="right", fontsize=8.0)
    ax.set_ylabel("Spiking spectral ratio")
    ax.set_title("B. Inhibitory & L4 Perturbations")
    ax.legend(frameon=False, loc="upper right")

    # Panel C: Absolute layer band power in Intact vs L4-isolated (resolving ratio ill-conditioning)
    ax = axes[2]
    l4_abs = p6["l4_isolation_absolute_band_powers_phase2"]
    lay_lbl = ["L2/3 (S)", "L4 (M)", "L5/6 (D)"]
    intact_gm = [l4_abs["H3_intact_gm50_80_power_S_M_D"][k]["mean"] / 1000.0 for k in ("S", "M", "D")]
    l4iso_gm = [l4_abs["l4_isolated_gm50_80_power_S_M_D"][k]["mean"] / 1000.0 for k in ("S", "M", "D")]
    xc = np.arange(3)
    ax.bar(xc - 0.18, intact_gm, 0.34, color=C_GREEN, label="Intact column (γ)")
    ax.bar(xc + 0.18, l4iso_gm, 0.34, color=C_PURPLE, label="L4 isolated (γ)")
    for xi, (v1, v2) in enumerate(zip(intact_gm, l4iso_gm)):
        ax.text(xi - 0.18, v1 + 0.3, f"{v1:.1f}k", ha="center", fontsize=7.5)
        ax.text(xi + 0.18, v2 + 0.3, f"{v2:.1f}k" if v2 > 0 else "0", ha="center", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(lay_lbl)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("Absolute γ power [×10³ (spikes/s)²]")
    ax.set_title("C. L4 Isolation: Absolute Power (P_D → 0)")
    ax.legend(frameon=False, loc="upper right")

    fig.suptitle("Experimental Perturbations, Interneuron Silencing, and L4 Intrinsic Gamma")
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])
    _save_both(fig, "fig3_circuit_perturbations_herrera.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 4: Population-to-field divergence & exact quadratic kappa_D ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Frozen-trajectory spectral & operator counterfactuals (r_gamma)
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
    cf_cols = [C_SKY, C_GRAY, C_GOLD, C_GOLD, C_ORANGE, C_GREEN]
    y_pos = np.arange(len(cf_labels))
    ax.barh(y_pos, cf_gm, color=cf_cols, alpha=0.9)
    ax.axvline(0.0, color=C_DARK, lw=0.9)
    for yi, v in enumerate(cf_gm):
        ax.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cf_labels, fontsize=8.0)
    ax.set_xlim(-0.35, 1.05)
    ax.set_xlabel("Extracellular γ template correlation (r_γ)")
    ax.set_title("A. Frozen Counterfactuals (Not Sequential)")

    # Panel B: Current-component cancellation (alpha/beta)
    ax = axes[1]
    cc = p3_f["current_components"]
    comp_items = [
        ("AMPA ext", cc["AMPA_ext"]["V1_r_ab"]["mean"]),
        ("AMPA rec", cc["AMPA_rec"]["V1_r_ab"]["mean"]),
        ("GABA PV", cc["GABA_PV"]["V1_r_ab"]["mean"]),
        ("GABA SST", cc["GABA_SST"]["V1_r_ab"]["mean"]),
        ("Full sum", p4["part3_physiological_realizations"]["frozen_H3_realizations"]["P0_baseline_K_V1_macaque"]["V1_r_ab"]["mean"]),
    ]
    xb = np.arange(len(comp_items))
    vals_b = [r[1] for r in comp_items]
    ax.bar(xb, vals_b, color=[C_BLUE, C_BLUE, C_GREEN, C_GREEN, C_ORANGE])
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    for xi, v in enumerate(vals_b):
        ax.text(xi, v + (0.02 if v >= 0 else -0.045), f"{v:+.2f}", ha="center", fontsize=8.0)
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in comp_items], rotation=20, ha="right")
    ax.set_ylim(-0.25, 0.50)
    ax.set_ylabel("LFP α/β correlation (r_αβ)")
    ax.set_title("B. Component Cancellation in Total LFP")

    # Panel C: Exact quadratic kappa_D closure
    ax = axes[2]
    kc = p4["part2_quadratic_kappa_D_derivation"]["kappa_curves"]
    ks = sorted([float(k.replace("kappa_", "")) for k in kc])
    r_ab_k = [kc[f"kappa_{k}"]["full_r_ab"]["mean"] for k in ks]
    r_ab_s = [kc[f"kappa_{k}"]["full_r_ab"]["sem"] for k in ks]
    frac_d = [kc[f"kappa_{k}"]["frac_k2_D_ab"]["mean"] * 100.0 for k in ks]
    ax.errorbar(ks, r_ab_k, yerr=r_ab_s, fmt="o-", color=C_BLUE, lw=2, capsize=3, label="LFP r_αβ (mean ± SEM)")
    ax.axhline(0.0, color=C_GRAY, ls="--", lw=0.8)
    ax.set_xlabel("Deep current scaling κ_D")
    ax.set_ylabel("LFP r_αβ", color=C_BLUE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(ks, frac_d, "s--", color=C_ORANGE, lw=1.8, label="κ_D² P_D share (%)")
    ax2.set_ylabel("Deep quadratic power share (%)", color=C_ORANGE)
    ax.set_title(f"C. Quadratic Closure (err {p4['part2_quadratic_kappa_D_derivation']['max_quad_closure_rel_err']:.1e})")

    fig.suptitle("Population-to-Field Divergence: Coherence, Dipole Cancellation, and Quadratic Scaling")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig4_field_divergence_and_quadratic.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 5: 2x2 AMPA kinetics vs conductance & P2-on-P5 joint LFP ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: 2x2 AMPA factorial (P0 r_ab + D/S_ab)
    ax = axes[0]
    f_arms = [
        ("Base\n(2ms, 1×)", "A00_Baseline_tau2_w1"),
        ("Kinetics only\n(6ms, 0.34×)", "A01_KineticsOnly_tau6_w0p3445"),
        ("Cond. only\n(2ms, 2.90×)", "A10_ConductanceOnly_tau2_w2p903"),
        ("Compound\n(6ms, 1×)", "A11_Compound_tau6_w1"),
    ]
    rab_m = [p6["arms"][k]["metrics"]["P0_r_ab"]["mean"] for _, k in f_arms]
    rab_s = [p6["arms"][k]["metrics"]["P0_r_ab"]["sem"] for _, k in f_arms]
    g_m = [p6["arms"][k]["metrics"]["mean_g_ampa_rec_nS_all"]["mean"] for _, k in f_arms]
    x = np.arange(4)
    bars = ax.bar(x, rab_m, yerr=rab_s, capsize=3, color=[C_GRAY, C_SKY, C_GREEN, C_BLUE])
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    for b, gv, rv in zip(bars, g_m, rab_m):
        ax.text(b.get_x() + b.get_width() / 2, rv + (0.06 if rv >= 0 else -0.09), f"<g>={gv:.2f}nS", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _ in f_arms], fontsize=8.0)
    ax.set_ylim(-0.22, 0.42)
    ax.set_ylabel("Baseline V1 LFP r_αβ (n = 8)")
    ax.set_title("A. Conductance vs. Kinetics Separation")

    # Panel B: Simultaneous (r_ab, r_gamma) plane across operators on live columns
    ax = axes[1]
    pts = [
        ("Baseline + balanced", p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P0_r_ab"]["mean"], p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P0_r_gm40"]["mean"], C_GRAY, "o"),
        ("Baseline + tuft", p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P2_r_ab"]["mean"], p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P2_r_gm40"]["mean"], C_SKY, "s"),
        ("Cond-only + tuft", p6["arms"]["A10_ConductanceOnly_tau2_w2p903"]["metrics"]["P2_r_ab"]["mean"], p6["arms"]["A10_ConductanceOnly_tau2_w2p903"]["metrics"]["P2_r_gm40"]["mean"], C_GREEN, "^"),
        ("Col-wide + balanced", p6["arms"]["Ref_P5_ColWide_Exact"]["metrics"]["P0_r_ab"]["mean"], p6["arms"]["Ref_P5_ColWide_Exact"]["metrics"]["P0_r_gm40"]["mean"], C_ORANGE, "D"),
        ("Col-wide + tuft", p6["arms"]["Ref_P5_ColWide_Exact"]["metrics"]["P2_r_ab"]["mean"], p6["arms"]["Ref_P5_ColWide_Exact"]["metrics"]["P2_r_gm40"]["mean"], C_BLUE, "*"),
        ("Baseline + comb. return", p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P4_r_ab"]["mean"], p6["arms"]["Ref_H3_Baseline_WDD1"]["metrics"]["P4_r_gm40"]["mean"], C_PURPLE, "v"),
    ]
    ax.axhline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvline(0.0, color=C_GRAY, ls=":", lw=0.8)
    ax.axvspan(0, 0.5, ymin=0.5, ymax=1.0, color="#E8F6EE", alpha=0.5)
    for lbl, xv, yv, col, mk in pts:
        ax.scatter(xv, yv, color=col, marker=mk, s=90 if mk == "*" else 60, zorder=4, label=lbl)
    ax.set_xlim(-0.95, 0.45)
    ax.set_ylim(-0.15, 0.95)
    ax.set_xlabel("Extracellular LFP r_αβ")
    ax.set_ylabel("Extracellular LFP r_γ")
    ax.set_title("B. Simultaneous Recovery Plane (n = 8)")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    # Panel C: Spatial power-gradient reversal under combined P4 vs |-V|^2 = |V|^2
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
    ax.set_xticklabels(["D/S (Base+comb)", "D/S (ColW+comb)", "M/D (Base+comb)", "M/D (ColW+comb)"], rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel("Extracellular α/β power ratio")
    ax.set_title("C. Spatial Power-Gradient Reversal (|-V|² = |V|²)")

    fig.suptitle("AMPA Conductance vs. Kinetics, Simultaneous Motif Recovery, and Spatial Power Gradients")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig5_ampa_kinetics_vs_conductance_and_joint_lfp.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)

    # --- Figure 6: Ephaptic calibration, matched surrogate & functional utility J*(alpha, B) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Physical field calibration (E_rms mV/mm & dV_rms mV)
    ax = axes[0]
    ec_d = p6["ephaptic_physical_calibration_3seed"]
    als_p = [0.0, 0.25, 0.5, 0.75, 1.0, 10.0, 50.0]
    dv_d = [ec_d[f"alpha_{a}"]["dV_eph_rms_D_mV"]["mean"] for a in als_p]
    e_d = [ec_d[f"alpha_{a}"]["E_rms_D_mV_per_mm"]["mean"] for a in als_p]
    ax.plot(range(len(als_p)), dv_d, "o-", color=C_BLUE, lw=2, label="Deep ΔV_rms (mV)")
    ax.set_xticks(range(len(als_p)))
    ax.set_xticklabels([str(a) for a in als_p])
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Somatic polarization ΔV_rms (mV)")
    ax.set_title(f"A. Physical Field Calibration (α=1: {e_d[4]:.3f} mV/mm)")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Endogenous vs Phase-Randomized Surrogate vs 10,000 pA Kick
    ax = axes[1]
    surr = p6["matched_ephaptic_surrogate_3seed"]
    p4_k = p4["part1_ephaptic_positive_control_audit"]["kick_ladder_alpha0"]
    cmp_lbls = ["1e-4 pA\nkick", "10,000 pA\nkick", "Endogenous\n(α = 1.0)", "Matched\nsurrogate"]
    vr_vals = [
        p4_k["kick_0.0001pA"]["van_rossum_norm"]["mean"],
        p4_k["kick_10000.0pA"]["van_rossum_norm"]["mean"],
        surr["endogenous_alpha1_vs_alpha0"]["van_rossum_norm_vs_alpha0"]["mean"],
        surr["phase_randomized_surrogate_vs_alpha0"]["van_rossum_norm_vs_alpha0"]["mean"],
    ]
    ds_vals = [
        p4_k["kick_0.0001pA"]["D_over_S_ab_herrera"]["mean"],
        p4_k["kick_10000.0pA"]["D_over_S_ab_herrera"]["mean"],
        ec_d["alpha_1.0"]["D_over_S_ab_herrera"]["mean"],
        surr["phase_randomized_surrogate_vs_alpha0"]["D_over_S_ab_herrera"]["mean"],
    ]
    xb = np.arange(4)
    ax.bar(xb - 0.18, vr_vals, 0.34, color=C_ORANGE, label="Van Rossum dist.")
    ax.bar(xb + 0.18, ds_vals, 0.34, color=C_BLUE, label="Spike D/S (α/β)")
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(cmp_lbls, fontsize=8.0)
    ax.set_ylabel("Distance / Ratio")
    ax.set_title("B. Trajectory Sensitivity Not Uniquely Ephaptic")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Prospective functional utility frontier J*(alpha, B) vs controls
    ax = axes[2]
    opt_f = peph = eph["independent_opt_J_star_frontier"]
    als_u = [0.0, 0.25, 0.5, 0.75, 1.0]
    j_star = [opt_f[f"alpha_{a}"]["d_prime"] for a in als_u]
    eff_star = [opt_f[f"alpha_{a}"]["efficiency_dprime_per_1k_spikes"] for a in als_u]
    ax.plot(als_u, j_star, "o-", color=C_BLUE, lw=2, label="Opt. J*(α, B) [d']")
    ax.axhline(eph["acute_alpha_phys_0p5mVmm"]["d_prime"], color=C_ORANGE, ls="-.", lw=1.4, label="Acute 0.5 mV/mm (α=18.2)")
    ax.axhline(eph["matched_weak_synaptic_alternative"]["d_prime"], color=C_GREEN, ls="--", lw=1.4, label="Weak synaptic alt. (α=0)")
    ax.axhline(eph["matched_unstructured_surrogate_control"]["d_prime"], color=C_GRAY, ls=":", lw=1.4, label="Unstructured surr. (α=0)")
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Held-out discrimination d' (B ≤ 5.5 Hz)")
    ax.set_ylim(0.5, 2.95)
    ax.set_title("C. Budget-Constrained Functional Utility Frontier")
    ax.legend(frameon=False, loc="lower left", fontsize=7.3)

    fig.suptitle("Ephaptic Field Calibration, Matched Surrogate Control, and Functional Utility Frontier")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig6_ephaptic_calibration_and_utility.png", LANSA_PAPER_FIG, LANSA_DOCS_FIG)


def build_fixation_figures(
    fp3: dict[str, Any],
    fp4: dict[str, Any],
    fp5: dict[str, Any],
    fp6: dict[str, Any],
) -> None:
    # --- Figure 1: Westerberg-Xiong GLO paradigm & coupled visual-motor architecture ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A. Macaque GLO Paradigm & Simulated Trial Grammar (Zero Omissions)")
    slots = ["fx\n(500ms)", "P1\n(531)", "D1\n(500)", "P2\n(531)", "D2\n(500)", "P3\n(531)", "D3\n(500)", "P4\n(531)", "D4\n(500)"]
    xs = np.linspace(0.4, 9.0, 9)
    for xi, sl in zip(xs, slots):
        is_p = sl.startswith("P")
        col = "#DCEEF8" if is_p else "#F1F3F5"
        ec = C_BLUE if is_p else C_GRAY
        box = patches.FancyBboxPatch((xi - 0.42, 6.2), 0.84, 2.2, boxstyle="round,pad=0.08", facecolor=col, edgecolor=ec, lw=1.1)
        ax.add_patch(box)
        ax.text(xi, 7.3, sl, ha="center", va="center", fontsize=7.6, fontweight="bold" if is_p else "normal")
    ax.text(5.0, 4.9, "Block A (80% AAAB / 20% AAAA)  ↔  Unsignaled Reversal  ↔  Block B (80% AAAA / 20% AAAB)\n"
                      "+ Random RRRR (50/50) for Physically Matched History Contrasts (Zero Omissions)",
            ha="center", va="center", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor=C_GOLD))
    ax.text(5.0, 2.3, "Closed-Loop 2D Fixation Plant:  m v' = u(t) + d(t) - β v\n"
                      "3.0 s acquisition from r₀ = 2.5 → hold r ≤ 1.0 throughout fx + P1..D4 (k_v = 0.0)",
            ha="center", va="center", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F6EE", edgecolor=C_GREEN))

    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("B. Coupled Visual Hierarchy & Opponent ON/OFF Motor Controller")
    blocks = [
        (0.5, 6.6, 2.6, 2.2, "#DCEEF8", C_BLUE, "LGN Quadrature\nDoG Filters\n(45° A vs 135° B)"),
        (3.8, 6.6, 2.6, 2.2, "#E2F4EA", C_GREEN, "V1 Microcircuit\n(160 LIF: E_A/E_B,\nPV, SST; STD 650ms)"),
        (7.1, 6.6, 2.5, 2.2, "#FCE8DC", C_ORANGE, "Higher-Order\nH_seq (80), H_err (20)\nor Unassigned RNN"),
        (3.2, 1.4, 3.8, 2.4, "#FFF6E5", C_GOLD, "12D Opponent ON/OFF\nSpiking Motor Pools\n(3-factor eligibility, k_v=0)"),
    ]
    for x0, y0, w, h, fc, ec, txt in blocks:
        ax.add_patch(patches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, lw=1.2))
        ax.text(x0 + w / 2, y0 + h / 2, txt, ha="center", va="center", fontsize=8.0, fontweight="bold")
    ax.annotate("", xy=(3.75, 7.7), xytext=(3.15, 7.7), arrowprops=dict(arrowstyle="->", lw=1.5, color=C_DARK))
    ax.annotate("", xy=(7.05, 7.7), xytext=(6.45, 7.7), arrowprops=dict(arrowstyle="->", lw=1.5, color=C_DARK))
    ax.annotate("Top-down\n(80 ms)", xy=(6.45, 7.1), xytext=(7.05, 7.1), arrowprops=dict(arrowstyle="->", lw=1.2, color=C_ORANGE), fontsize=7.2, ha="center", va="top")
    ax.annotate("Fixation gating", xy=(5.1, 6.55), xytext=(5.1, 3.9), arrowprops=dict(arrowstyle="<->", lw=1.4, color=C_GREEN), fontsize=8.0, ha="center", va="center")

    fig.suptitle("Experimental Paradigm Alignment and Coupled Sensorimotor Architecture")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig1_paradigm_and_coupled_architecture.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 2: Six-controller discriminating ladder & resource accounting ---
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ladder = fp6["partA_controls_stability_and_trajectories"]["six_controller_ladder_5regimes"]
    reg_keys = ["beta0.50_m1.0_d0ms", "beta0.05_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"]
    reg_lbls = ["Nominal\n(β=0.50)", "Low damp.\n(β=0.05)", "Zero damp.\n(β=0.00)", "High inertia\n(m=2.0)", "Delayed\n(40 ms)"]
    ctrl_defs = [
        ("Position-only P", "C0_Position_only_P", C_GRAY),
        ("Exact-vel. PD (oracle)", "C1_Exact_Velocity_PD_Oracle", C_DARK),
        ("Causal filtered PD", "C2_Causal_Filtered_PD", C_SKY),
        ("Rate opponent ON/OFF", "C3_Rate_Based_Opponent_ON_OFF", C_GOLD),
        ("Frozen spiking ON/OFF", "C4_Frozen_Spiking_ON_OFF", C_BLUE),
        ("Plastic spiking (gated)", "C5_Plastic_Spiking_ON_OFF_A4", C_GREEN),
    ]
    ax = axes[0]
    x = np.arange(len(reg_keys))
    w = 0.13
    for i, (lbl, ckey, col) in enumerate(ctrl_defs):
        vals = [ladder[rk][ckey]["valid_reward_rate"] * 100.0 for rk in reg_keys]
        ax.bar(x + (i - 2.5) * w, vals, w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_lbls, fontsize=8.3)
    ax.set_ylabel("Valid fixation rate (%)")
    ax.set_ylim(0, 118)
    ax.set_title("A. Six-Controller Discriminating Ladder (Seed 2025, k_v = 0)")
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=7.6)

    ax = axes[1]
    eff_reg = "beta0.00_m1.0_d0ms"
    c_sub = [
        ("Pos-only P", "C0_Position_only_P", C_GRAY),
        ("Causal PD", "C2_Causal_Filtered_PD", C_SKY),
        ("Rate ON/OFF", "C3_Rate_Based_Opponent_ON_OFF", C_GOLD),
        ("Spiking ON/OFF", "C4_Frozen_Spiking_ON_OFF", C_BLUE),
        ("Spiking gated", "C5_Plastic_Spiking_ON_OFF_A4", C_GREEN),
    ]
    effs = [ladder[eff_reg][ck]["mean_effort_u2"] for _, ck, _ in c_sub]
    spks = [ladder[eff_reg][ck]["mean_spikes_per_trial"] / 1000.0 for _, ck, _ in c_sub]
    xs = np.arange(len(c_sub))
    ax.bar(xs - 0.18, effs, 0.34, color=C_ORANGE, label="Mean effort ∫u² dt")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for l, _, _ in c_sub], rotation=20, ha="right", fontsize=8.0)
    ax.set_ylabel("Mean control effort (u²)", color=C_ORANGE)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xs + 0.18, spks, 0.34, color=C_BLUE, alpha=0.7, label="Spikes / trial (×10³)")
    ax2.set_ylabel("Spikes per trial (×10³)", color=C_BLUE)
    ax.set_title("B. Resource Cost at Zero Damping (β = 0.00)")

    fig.suptitle("Isolating Temporal Representation, Opponent Architecture, Spiking Realization, and Plasticity")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig2_six_controller_ladder_and_resources.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 3: Stability boundaries, describing function & gated consolidation ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Empirical perturbation settling vs delay (beta=0.15)
    ax = axes[0]
    emp = fp6["partA_controls_stability_and_trajectories"]["empirical_stability_delay_sweep_beta0.15"]
    ds = [0, 40, 80, 120, 160, 200]
    for lbl, ck, col, mk in (
        ("Pos-only P", "C0_Position_only_P", C_GRAY, "o"),
        ("Causal filtered PD", "C2_Causal_Filtered_PD", C_SKY, "s"),
        ("Spiking ON/OFF", "C4_Frozen_Spiking_ON_OFF", C_BLUE, "^"),
    ):
        r_fin = [emp[f"d_{d}ms"][ck]["final_r"] for d in ds]
        ax.plot(ds, r_fin, marker=mk, color=col, lw=2, label=lbl)
    ax.axhline(0.35, color=C_DARK, ls="--", lw=0.9, label="Settling threshold")
    ax.set_xlabel("Sensory feedback delay τ_d (ms)")
    ax.set_ylabel("Final radius after kick (2.0 s)")
    ax.set_title("A. Empirical Perturbation Stability (β = 0.15)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel B: Describing-function T1/T2 gain ratio vs amplitude
    ax = axes[1]
    df_d = fp6["partA_controls_stability_and_trajectories"]["describing_function_T1_over_T2_by_amp"]
    amps = [0.25, 0.50, 1.00, 1.50]
    ratios = [df_d[f"amp_{a:.2f}"] for a in amps]
    ax.plot(amps, ratios, "o-", color=C_ORANGE, lw=2.2, label="Empirical describing fn.")
    ax.axhline(0.3125, color=C_DARK, ls="--", lw=1.0, label="Small-signal 0.3125 ref.")
    ax.set_xlabel("Sinusoidal input amplitude (2 Hz)")
    ax.set_ylabel("Effective gain ratio (half-wave / full-wave)")
    ax.set_ylim(0.25, 0.55)
    ax.set_title("B. Amplitude-Dependent Half-Wave Gain")
    ax.legend(frameon=False, loc="lower right")

    # Panel C: Online adaptation repair (A0..A4 across 4 regimes)
    ax = axes[2]
    oa = fp5["partA_adaptation_diagnosis_and_stopping_rule"]["regimes"]
    r_keys = ["beta0.50_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"]
    r_lbls = ["β=0.50", "β=0.00", "m=2.0", "40 ms"]
    x = np.arange(4)
    w = 0.24
    for i, (lbl, ak, col) in enumerate((
        ("Frozen zero-shot", "A0_Frozen_ZeroShot", C_GRAY),
        ("Unconstrained online", "A1_Phase4_Unconstrained_Online", C_ORANGE),
        ("Perf.-gated online", "A4_PerformanceGated_Consolidation", C_GREEN),
    )):
        vals = [oa[rk][ak]["valid_reward_rate"] * 100.0 for rk in r_keys]
        ax.bar(x + (i - 1) * w, vals, w, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(r_lbls)
    ax.set_ylabel("Valid fixation rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("C. Online Consolidation Prevents Drift")
    ax.legend(frameon=False, loc="upper right", fontsize=7.6)

    fig.suptitle("Stability Boundaries, Describing-Function Qualification, and Performance-Gated Consolidation")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig3_stability_transfer_and_consolidation.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 4: Hierarchical local-global responses, reversal & ablations (n=8) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    pb3 = fp3["partB_8seed_spiking_hierarchy"]

    # Panel A: Pooled matched global oddball contrasts across P1, P2, P4a, P4b
    ax = axes[0]
    prots = [
        ("Main GLO", pb3["P1_Main_GLO"]["contrasts"]),
        ("Context frozen", pb3["P2_Adaptation_Control_ContextFrozen"]["contrasts"]),
        ("Ablate H inh.", pb3["P4_ablate_H_context_inh"]["contrasts"]),
        ("Ablate TD fb", pb3["P4_ablate_topdown_H_to_V1"]["contrasts"]),
    ]
    xp = np.arange(4)
    w = 0.25
    for idx, (pool, col) in enumerate((("V1_E", C_SKY), ("H_seq", C_BLUE), ("H_err", C_ORANGE))):
        means = [pr[1][pool]["global_oddball_pooled"]["mean_delta_hz"] for pr in prots]
        sems = [pr[1][pool]["global_oddball_pooled"]["sem_delta_hz"] for pr in prots]
        ax.bar(xp + (idx - 1) * w, means, w, yerr=sems, capsize=2, color=col, label=pool)
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in prots], rotation=18, ha="right", fontsize=8.0)
    ax.set_ylabel("Matched global oddball Δ rate (Hz)")
    ax.set_title("A. Hierarchical Controls & Ablations (n = 8)")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Continuous unsignaled reversal matched-history (Phase 4)
    ax = axes[1]
    pb4 = fp4["partB_continuous_unsignaled_reversal"]
    st_items = [
        ("Intact", pb4["Intact_Continuous_Stream"]["matched_history_control"]),
        ("Ctx removed", pb4["Context_Input_Removed"]["matched_history_control"]),
        ("Top-down abl.", pb4["TopDown_Ablated"]["matched_history_control"]),
    ]
    xs = np.arange(3)
    for idx, (pool, col) in enumerate((("V1_E", C_SKY), ("H_seq", C_BLUE), ("H_err", C_ORANGE))):
        means = [st[1][pool]["pooled_matched_history"]["mean_delta_hz"] for st in st_items]
        sems = [st[1][pool]["pooled_matched_history"]["sem_delta_hz"] for st in st_items]
        ax.bar(xs + (idx - 1) * w, means, w, yerr=sems, capsize=2, color=col, label=pool)
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels([s[0] for s in st_items])
    ax.set_ylabel("Matched-history Δ rate (Hz)")
    ax.set_title("B. Unsignaled 240-Trial Reversal (n = 8)")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Single-trial OLS partial R^2 in assigned hierarchy
    ax = axes[2]
    fi = pb4["Intact_Continuous_Stream"]["functional_identity_matrix"]
    pools_fi = ["V1_E", "H_alt", "H_rep", "H_seq", "H_err"]
    r2_loc = [fi[p]["partial_R2"]["local_alt"] for p in pools_fi]
    r2_glo = [fi[p]["partial_R2"]["global_oddball"] for p in pools_fi]
    xf = np.arange(5)
    ax.bar(xf - 0.18, r2_loc, 0.34, color=C_GREEN, label="Local alternation R²")
    ax.bar(xf + 0.18, r2_glo, 0.34, color=C_ORANGE, label="Global oddball R²")
    ax.set_xticks(xf)
    ax.set_xticklabels(["V1 E", "H_alt", "H_rep", "H_seq", "H_err"], fontsize=8.2)
    ax.set_ylim(0, 0.80)
    ax.set_ylabel("Single-trial OLS partial R²")
    ax.set_title("C. Assigned Modular Selectivity")
    ax.legend(frameon=False, loc="upper left")

    fig.suptitle("Hierarchical Sequence-Context Coding, Controls, and Unsignaled Reversal (n = 8 Seeds)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig4_hierarchical_context_and_ablations.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 5: Assigned vs learned distributed context with operating-point controls ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    b1 = fp6["partB_operating_point_and_causal_context"]["partB1_operating_point_matched_controls"]
    rnn_defs = [
        ("Plastic RNN", "M2_Unassigned_Plastic_RNN", C_BLUE),
        ("Init. Static", "M3_Initial_Static_RNN", C_GRAY),
        ("Pattern Static\n(rate-matched)", "M3b_MeanWeight_Matched_Static_RNN", C_GOLD),
        ("Scalar Static\n(rate-matched)", "M3c_RateMatched_Scalar_Static_RNN", C_ORANGE),
    ]

    # Panel A: Operating-point firing rate matching
    ax = axes[0]
    rates = [b1[k]["operating_point"]["mean_hrec_hz"]["mean"] for _, k, _ in rnn_defs]
    r_sem = [b1[k]["operating_point"]["mean_hrec_hz"]["sem"] for _, k, _ in rnn_defs]
    ax.bar(np.arange(4), rates, yerr=r_sem, capsize=3, color=[c for _, _, c in rnn_defs])
    for xi, rv in enumerate(rates):
        ax.text(xi, rv + 0.25, f"{rv:.2f} Hz", ha="center", fontsize=8.0)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([l for l, _, _ in rnn_defs], fontsize=7.8)
    ax.set_ylim(0, 12.5)
    ax.set_ylabel("Mean excitatory firing rate (Hz)")
    ax.set_title("A. Operating-Point Rate Matching")

    # Panel B: Matched-history population enhancement (p_sf vs M3c = 0.0234)
    ax = axes[1]
    mh_m = [b1[k]["matched_history_pop_mean"]["mean"] for _, k, _ in rnn_defs]
    mh_s = [b1[k]["matched_history_pop_mean"]["sem"] for _, k, _ in rnn_defs]
    ax.bar(np.arange(4), mh_m, yerr=mh_s, capsize=3, color=[c for _, _, c in rnn_defs])
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([l for l, _, _ in rnn_defs], fontsize=7.8)
    ax.set_ylabel("Matched-history Δ rate (Hz)")
    ax.set_title("B. Plasticity Gain Above Rate-Matched Static")

    # Panel C: Strict odd->even & Cross-epoch reversal CV
    ax = axes[2]
    ev_m = [b1[k]["strict_even_pop_sign_cv"]["mean"] for _, k, _ in rnn_defs]
    ev_s = [b1[k]["strict_even_pop_sign_cv"]["sem"] for _, k, _ in rnn_defs]
    ce_m = [b1[k]["cross_epoch_pop_sign_cv"]["mean"] for _, k, _ in rnn_defs]
    ce_s = [b1[k]["cross_epoch_pop_sign_cv"]["sem"] for _, k, _ in rnn_defs]
    x = np.arange(4)
    ax.bar(x - 0.18, ev_m, 0.34, yerr=ev_s, capsize=2, color=C_SKY, label="Odd→Even CV")
    ax.bar(x + 0.18, ce_m, 0.34, yerr=ce_s, capsize=2, color=C_GREEN, label="Cross-Epoch CV")
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for l, _, _ in rnn_defs], fontsize=7.8)
    ax.set_ylabel("Cross-validated readout Δ (Hz)")
    ax.set_title("C. Strict & Cross-Epoch Reversal Generalization")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    fig.suptitle("Emergent Context Representation vs. Operating-Point-Matched Static Controls (n = 8 Seeds)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig5_assigned_vs_learned_context_controls.png", FIX_PAPER_FIG, FIX_DOCS_FIG)

    # --- Figure 6: Causal behavioral utilization & 960-reward session trajectories ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Causal utilization in predictive P4 disturbance compensation (n=8)
    ax = axes[0]
    b2 = fp6["partB_operating_point_and_causal_context"]["partB2_causal_context_utilization"]["arms"]
    u_defs = [
        ("Reactive\nonly", "U0_Reactive_Only", C_GRAY),
        ("Assigned\ncontext", "U1_Assigned_Context_Causal", C_GREEN),
        ("Learned RNN\ncontext", "U2_Learned_Plastic_M2_Causal", C_BLUE),
        ("Shuffled\ncontrol", "U3_Shuffled_Context_Control", C_ORANGE),
    ]
    u_val = [b2[k]["valid_rate"]["mean"] * 100.0 for _, k, _ in u_defs]
    u_sem = [b2[k]["valid_rate"]["sem"] * 100.0 for _, k, _ in u_defs]
    bars = ax.bar(np.arange(4), u_val, yerr=u_sem, capsize=3, color=[c for _, _, c in u_defs])
    for b, v in zip(bars, u_val):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}%", ha="center", fontsize=8.0)
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([l for l, _, _ in u_defs], fontsize=8.0)
    ax.set_ylim(0, 95)
    ax.set_ylabel("Valid fixation under P4 pulse (%)")
    ax.set_title("A. Causal Predictive Context Utilization (n = 8)")

    # Panel B: 960-reward session rolling 50-trial accuracy trajectories
    ax = axes[1]
    trj = fp6["partA_controls_stability_and_trajectories"]["unified_960r_trajectories_and_block_bootstrap"]
    ra = np.array(trj["Block_A"]["rolling_50_accuracy"]) * 100.0
    rb = np.array(trj["Block_B"]["rolling_50_accuracy"]) * 100.0
    ax.plot(np.arange(len(ra)) * 10 + 25, ra, "o-", ms=3, color=C_BLUE, lw=1.6, label=f"Block A ({trj['Block_A']['attempted_rate']*100:.1f}%)")
    ax.plot(np.arange(len(rb)) * 10 + 25, rb, "s-", ms=3, color=C_ORANGE, lw=1.6, label=f"Block B ({trj['Block_B']['attempted_rate']*100:.1f}%)")
    ax.set_xlabel("Attempted trial index")
    ax.set_ylabel("Rolling 50-trial accuracy (%)")
    ax.set_ylim(65, 102)
    ax.set_title("B. 960-Reward Attempted-Trial Trajectories")
    ax.legend(frameon=False, loc="lower right")

    # Panel C: Stopping-rule MVUE vs Moving-Block Bootstrap 95% CIs
    ax = axes[2]
    sr = fp5["partA_adaptation_diagnosis_and_stopping_rule"]["stopping_rule_qualification_phase4_960r"]
    ci_items = [
        ("Block A\nNB i.i.d.", sr["Block_A_480r"]["p_mvue"] * 100, sr["Block_A_480r"]["ci95_exact"][0] * 100, sr["Block_A_480r"]["ci95_exact"][1] * 100, C_BLUE),
        ("Block A\nBlk-20 Boot", trj["Block_A"]["attempted_rate"] * 100, trj["Block_A"]["moving_block_bootstrap_95ci"]["block_20"][0] * 100, trj["Block_A"]["moving_block_bootstrap_95ci"]["block_20"][1] * 100, C_SKY),
        ("Block B\nNB i.i.d.", sr["Block_B_480r"]["p_mvue"] * 100, sr["Block_B_480r"]["ci95_exact"][0] * 100, sr["Block_B_480r"]["ci95_exact"][1] * 100, C_ORANGE),
        ("Block B\nBlk-20 Boot", trj["Block_B"]["attempted_rate"] * 100, trj["Block_B"]["moving_block_bootstrap_95ci"]["block_20"][0] * 100, trj["Block_B"]["moving_block_bootstrap_95ci"]["block_20"][1] * 100, C_GOLD),
    ]
    for xi, (lbl, mu, lo, hi, col) in enumerate(ci_items):
        ax.errorbar(xi, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", color=col, ms=7, capsize=5, lw=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([c[0] for c in ci_items], fontsize=7.8)
    ax.set_ylim(75, 92)
    ax.set_ylabel("Success rate & 95% CI (%)")
    ax.set_title("C. Inverse-Binomial vs. Block-Bootstrap CIs")

    fig.suptitle("Causal Behavioral Utilization and Dependence-Aware 960-Reward Qualification")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_both(fig, "fig6_causal_utilization_and_960r_session.png", FIX_PAPER_FIG, FIX_DOCS_FIG)


def main() -> None:
    p2 = json.loads((RES_LANSA / "lansa_herrera_phase2_v1.json").read_text(encoding="utf-8"))
    p3 = json.loads((RES_LANSA / "lansa_herrera_phase3_v1.json").read_text(encoding="utf-8"))
    p4 = json.loads((RES_LANSA / "lansa_herrera_phase4_v1.json").read_text(encoding="utf-8"))
    p6 = json.loads((RES_LANSA / "lansa_herrera_phase6_kinetics_and_joint_v1.json").read_text(encoding="utf-8"))
    eph = json.loads((RES_LANSA / "ephaptic_functional_utility_v1.json").read_text(encoding="utf-8"))

    fp3 = json.loads((RES_FIX / "fixation_glo_phase3_2025_v1.json").read_text(encoding="utf-8"))
    fp4 = json.loads((RES_FIX / "fixation_glo_phase4_2025_v1.json").read_text(encoding="utf-8"))
    fp5 = json.loads((RES_FIX / "fixation_glo_phase5_2025_v1.json").read_text(encoding="utf-8"))
    fp6 = json.loads((RES_FIX / "fixation_glo_phase6_2025_v1.json").read_text(encoding="utf-8"))

    build_lansa_figures(p2, p3, p4, p6, eph)
    build_fixation_figures(fp3, fp4, fp5, fp6)
    print("GENERATED ALL 12 PUBLICATION FIGURES CLEANLY", flush=True)


if __name__ == "__main__":
    main()
