#!/usr/bin/env python3
"""Generate the 3 original reference-style publication figures from P0/P1 sealed JSONs.

Outputs:
  1. docs/laminar_motif/figures/fig_p1_lansa_unified_spiking_lfp_and_emd.png
  2. docs/laminar_motif/figures/fig_p1_lansa_ephaptic_acute_vs_recal.png
  3. docs/subprojects/fixation-sailor/figures/fig_p1_glo_emergent_context_and_dual_protocol.png
"""
from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LANSA_P0 = ROOT / "results" / "lansa_divergence" / "lansa_p0_asset_recovery_and_emd_v1.json"
LANSA_P1 = ROOT / "results" / "lansa_divergence" / "lansa_p1_unified_circuit_and_ephaptic_v1.json"
GLO_P1 = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_emergent_context_v1.json"

OUT_LANSA_1 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p1_lansa_unified_spiking_lfp_and_emd.png"
OUT_LANSA_2 = ROOT / "docs" / "laminar_motif" / "figures" / "fig_p1_lansa_ephaptic_acute_vs_recal.png"
OUT_GLO_1 = ROOT / "docs" / "subprojects" / "fixation-sailor" / "figures" / "fig_p1_glo_emergent_context_and_dual_protocol.png"

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 220,
})


def _build_lansa_fig1() -> None:
    p0 = json.loads(LANSA_P0.read_text(encoding="utf-8"))
    p1 = json.loads(LANSA_P1.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

    # Panel A: Unified column spiking crossover & rate-norm D/S_ab (U0..U3)
    ax = axes[0, 0]
    vnames = list(p1["part_a_unified_variants"].keys())
    short = ["U0\nH3", "U1\nA10", "U2\nCamp", "U3\nSlowD"]
    x = np.arange(len(vnames))
    rn_ds = [p1["part_a_unified_variants"][v]["summary"]["rate_norm_D_over_S_ab"]["mean"] for v in vnames]
    rn_ds_se = [p1["part_a_unified_variants"][v]["summary"]["rate_norm_D_over_S_ab"]["sem"] for v in vnames]
    xover = [p1["part_a_unified_variants"][v]["summary"]["band_specificity_crossover_poisson"]["mean"] for v in vnames]
    xover_se = [p1["part_a_unified_variants"][v]["summary"]["band_specificity_crossover_poisson"]["sem"] for v in vnames]
    w = 0.35
    ax.bar(x - w / 2, rn_ds, width=w, yerr=rn_ds_se, capsize=3, color="#2b6cb0", label="Rate-norm D/S (α/β)")
    ax.bar(x + w / 2, xover, width=w, yerr=xover_se, capsize=3, color="#c53030", label="Band crossover")
    ax.axhline(1.0, color="k", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(short)
    ax.set_ylabel("Ratio vs. Poisson surrogate")
    ax.set_title("A. Supra-Poisson Spiking Crossover (n=8 seeds)")
    ax.legend(frameon=False)

    # Panel B: Physical LFP across historical (P0, P2, P4) vs realistic compartment-separated (P_comp_real_chen2023)
    ax = axes[0, 1]
    u2_lfp = p1["part_a_unified_variants"]["U2_LayerSpecific_Campagnola"]["summary"]["lfp_summary"]
    ops = ["P0", "P2", "P4", "P_comp_real_chen2023"]
    op_lbls = ["P0\nPrior", "P2\nTuft", "P4\nLumped", "P_comp\nChen23"]
    xo = np.arange(len(ops))
    r_ab = [u2_lfp[o]["r_ab"]["mean"] for o in ops]
    r_ab_se = [u2_lfp[o]["r_ab"]["sem"] for o in ops]
    r_gm = [u2_lfp[o]["r_gm40"]["mean"] for o in ops]
    r_gm_se = [u2_lfp[o]["r_gm40"]["sem"] for o in ops]
    ax.bar(xo - w / 2, r_ab, width=w, yerr=r_ab_se, capsize=3, color="#3182ce", label="LFP r(α/β)")
    ax.bar(xo + w / 2, r_gm, width=w, yerr=r_gm_se, capsize=3, color="#e53e3e", label="LFP r(γ 40-100)")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xo)
    ax.set_xticklabels(op_lbls)
    ax.set_ylabel("Pearson r vs. macaque PROTO")
    ax.set_title("B. Physical LFP Operator Comparison (U2, L_D=0.85 mm)")
    ax.legend(frameon=False)

    # Panel C: Zero-sim f_tuft_ext sweep on P_comp_real_chen2023 (U2)
    ax = axes[1, 0]
    f_vals = [0.0, 0.20, 0.50, 1.00]
    per_seed = p1["part_a_unified_variants"]["U2_LayerSpecific_Campagnola"]["per_seed"]
    fab = [np.mean([r["lfp"]["f_tuft_ext_sweep_chen2023"][f"f_{fv:.2f}"]["r_ab"] for r in per_seed]) for fv in f_vals]
    fgm = [np.mean([r["lfp"]["f_tuft_ext_sweep_chen2023"][f"f_{fv:.2f}"]["r_gm40"] for r in per_seed]) for fv in f_vals]
    ax.plot(f_vals, fab, "o-", color="#2b6cb0", lw=2.0, label="LFP r(α/β)")
    ax.plot(f_vals, fgm, "s-", color="#c53030", lw=2.0, label="LFP r(γ 40-100)")
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("External AMPA apical tuft fraction f_tuft_ext")
    ax.set_ylabel("Pearson r vs. macaque PROTO")
    ax.set_title("C. Basal vs. Apical-Tuft Partition (Zero-Sim Sweep)")
    ax.legend(frameon=False)

    # Panel D: P0 Offline EMD / Hilbert-Huang Instantaneous Frequencies (Herrera Suppl. Fig. 2)
    ax = axes[1, 1]
    imf_idx = np.arange(1, 6)
    freqs_3s = np.array([[imf["energy_weighted_freq_hz"] for imf in sr["imf_stats"]] for sr in p0["saved_l4_emd_results"]])
    mu_f = np.mean(freqs_3s, axis=0)
    se_f = np.std(freqs_3s, axis=0, ddof=1) / np.sqrt(3.0)
    efrac = np.mean([[imf["energy_fraction"] for imf in sr["imf_stats"]] for sr in p0["saved_l4_emd_results"]], axis=0)
    ax.bar(imf_idx, mu_f, yerr=se_f, capsize=3, color="#4a5568", alpha=0.85)
    for ii, (mf, ef) in enumerate(zip(mu_f, efrac), start=1):
        ax.text(ii, mf + se_f[ii - 1] + 4.0, f"{100*ef:.0f}% E", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(imf_idx)
    ax.set_xticklabels([f"IMF{i}" for i in imf_idx])
    ax.set_ylabel("Energy-weighted inst. freq (Hz)")
    ax.set_title("D. P0 L4 EMD Modes (γ IMF2 non-harmonic vs α/β)")
    ax.set_ylim(0, max(mu_f) * 1.22)

    fig.suptitle("LANSA P0/P1: Unified Macaque Column, Realistic Cable LFP & EMD Modes", fontsize=12, fontweight="bold")
    OUT_LANSA_1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_LANSA_1, bbox_inches="tight")
    plt.close(fig)


def _build_lansa_fig2() -> None:
    p1 = json.loads(LANSA_P1.read_text(encoding="utf-8"))
    acute = p1["part_b_ephaptic_acute_fixed_alpha0"]
    recal = p1["part_b_ephaptic_recalibrated_per_alpha"]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.00]
    akeys = [f"alpha_{a:.2f}" for a in alphas]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)

    # Panel A: Physical field & membrane polarization
    ax = axes[0, 0]
    erms_a = [acute[k]["summary"]["E_rms_D_mV_mm"]["mean"] for k in akeys]
    dv_a = [acute[k]["summary"]["dV_rms_D_mV"]["mean"] * 1e3 for k in akeys]  # uV
    ax.plot(alphas, erms_a, "o-", color="#2b6cb0", lw=2.0, label="E_rms D (mV/mm)")
    ax2 = ax.twinx()
    ax2.plot(alphas, dv_a, "s--", color="#c53030", lw=1.8, label="dV_rms D (µV)")
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("E_rms (mV/mm)", color="#2b6cb0")
    ax2.set_ylabel("dV_rms (µV)", color="#c53030")
    ax.set_title("A. Physical Deep Field & Polarization (n=5 seeds)")

    # Panel B: Van Rossum spike-train divergence vs phase-randomized surrogate
    ax = axes[0, 1]
    vr_a = [acute[k]["summary"]["vr_norm_vs_alpha0"]["mean"] for k in akeys]
    vr_a_se = [acute[k]["summary"]["vr_norm_vs_alpha0"]["sem"] for k in akeys]
    vr_r = [recal[k]["summary"]["vr_norm_vs_alpha0"]["mean"] for k in akeys]
    ax.errorbar(alphas, vr_a, yerr=vr_a_se, fmt="o-", color="#2b6cb0", lw=2.0, capsize=3, label="Acute (fixed α=0 ext)")
    ax.plot(alphas, vr_r, "s--", color="#2f855a", lw=1.8, label="Indep. calibrated per α")
    if "surrogate_alpha_1.00" in acute:
        surr_vr = acute["surrogate_alpha_1.00"]["summary"]["vr_norm_vs_alpha0"]["mean"]
        ax.scatter([1.0], [surr_vr], marker="D", s=65, color="#d69e2e", zorder=5, label="Phase-rand surrogate (α=1)")
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Normalized Van Rossum distance")
    ax.set_title("B. Microscopic Trajectory Divergence vs. Surrogate")
    ax.legend(frameon=False)

    # Panel C: Macroscopic spiking band crossover (acute vs independently calibrated)
    ax = axes[1, 0]
    xo_a = [acute[k]["summary"]["crossover_poisson"]["mean"] for k in akeys]
    xo_a_se = [acute[k]["summary"]["crossover_poisson"]["sem"] for k in akeys]
    xo_r = [recal[k]["summary"]["crossover_poisson"]["mean"] for k in akeys]
    xo_r_se = [recal[k]["summary"]["crossover_poisson"]["sem"] for k in akeys]
    ax.errorbar(alphas, xo_a, yerr=xo_a_se, fmt="o-", color="#2b6cb0", lw=2.0, capsize=3, label="Acute")
    ax.errorbar(alphas, xo_r, yerr=xo_r_se, fmt="s--", color="#2f855a", lw=1.8, capsize=3, label="Indep. calibrated")
    ax.axhline(1.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Spiking band crossover")
    ax.set_title("C. Macroscopic Spiking Crossover Stability")
    ax.legend(frameon=False)

    # Panel D: Physical LFP r_ab and r_gm40 across alpha_eph
    ax = axes[1, 1]
    ab_a = [acute[k]["summary"]["P_comp_real_r_ab"]["mean"] for k in akeys]
    gm_a = [acute[k]["summary"]["P_comp_real_r_gm40"]["mean"] for k in akeys]
    ab_r = [recal[k]["summary"]["P_comp_real_r_ab"]["mean"] for k in akeys]
    gm_r = [recal[k]["summary"]["P_comp_real_r_gm40"]["mean"] for k in akeys]
    ax.plot(alphas, ab_a, "o-", color="#2b6cb0", lw=2.0, label="Acute r(α/β)")
    ax.plot(alphas, gm_a, "^-", color="#c53030", lw=2.0, label="Acute r(γ)")
    ax.plot(alphas, ab_r, "o--", color="#63b3ed", lw=1.6, label="Recal r(α/β)")
    ax.plot(alphas, gm_r, "^--", color="#fc8181", lw=1.6, label="Recal r(γ)")
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("Ephaptic coupling α_eph")
    ax.set_ylabel("Pearson r vs. macaque PROTO")
    ax.set_title("D. Physical LFP (P_comp_real) Across α_eph")
    ax.legend(frameon=False, ncol=2, loc="lower right")

    fig.suptitle("LANSA P1: Acute vs. Independently Calibrated Graded Ephaptic Sweep", fontsize=12, fontweight="bold")
    fig.savefig(OUT_LANSA_2, bbox_inches="tight")
    plt.close(fig)


def _build_glo_fig() -> None:
    g = json.loads(GLO_P1.read_text(encoding="utf-8"))
    wx500 = g["dual_protocol_westerberg_xiong"]["westerberg_xiong_500ms"]
    wx531 = g["dual_protocol_westerberg_xiong"]["canonical_531ms"]
    rev = g["deconfounded_8x8_reversal_and_ablations"]
    ed7 = g["lo_deviance_probability_scaling"]
    t2 = g["active_fixation_t2_compatibility"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), constrained_layout=True)

    # Panel A: Dual-protocol V1 LO & H/V1 GO (timecourse + summary)
    ax = axes[0, 0]
    t500 = np.arange(len(wx500["timecourse_V1_LO_main_minus_ctrl_mean"])) * 10.0
    t531 = np.arange(len(wx531["timecourse_V1_LO_main_minus_ctrl_mean"])) * 10.0
    ax.plot(t500, wx500["timecourse_V1_LO_main_minus_ctrl_mean"], color="#2f855a", lw=2.0, label="V1 LO (500+500 ms)")
    ax.plot(t531, wx531["timecourse_V1_LO_main_minus_ctrl_mean"], "--", color="#68d391", lw=1.8, label="V1 LO (531+500 ms)")
    ax.plot(t500, wx500["timecourse_H_GO_main_minus_ctrl_mean"], color="#c53030", lw=1.8, label="H GO (P4-P3, 500 ms)")
    ax.axhline(0.0, color="k", ls=":", lw=0.9)
    ax.set_xlabel("Time from P4 onset (ms)")
    ax.set_ylabel("Δ(P4 − P3) Main − Ctrl (Hz)")
    ax.set_title("A. Dual-Protocol Oddball Timecourses (n=8 seeds)")
    ax.legend(frameon=False)

    # Panel B: De-confounded 8x8 counterbalanced reversal & causal top-down ablation
    ax = axes[0, 1]
    arms = [
        ("Emergent\nM2", rev["M2_emergent_plastic"]),
        ("Static\nM3c", rev["M3c_static_control"]),
        ("FB Ablated\n(H→V1=0)", rev["M2_topdown_fb_ablated"]),
    ]
    x = np.arange(len(arms))
    w = 0.27
    h_go = [a[1]["counterbalanced_go_minus_std_hz"]["mean"] for a in arms]
    h_go_se = [a[1]["counterbalanced_go_minus_std_hz"]["sem"] for a in arms]
    v1_go = [a[1]["v1_late_120_500ms_go_hz"]["mean"] for a in arms]
    v1_go_se = [a[1]["v1_late_120_500ms_go_hz"]["sem"] for a in arms]
    cv = [a[1]["cross_epoch_pop_sign_cv"]["mean"] for a in arms]
    cv_se = [a[1]["cross_epoch_pop_sign_cv"]["sem"] for a in arms]
    ax.bar(x - w, h_go, width=w, yerr=h_go_se, capsize=3, color="#c53030", label="H_E GO (Hz)")
    ax.bar(x, v1_go, width=w, yerr=v1_go_se, capsize=3, color="#2b6cb0", label="V1 late GO (Hz)")
    ax.bar(x + w, cv, width=w, yerr=cv_se, capsize=3, color="#2f855a", label="Cross-stim CV")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_ylabel("Response / CV (Hz)")
    ax.set_title("B. De-Confounded 8×8 Reversal & Top-Down Dissociation")
    ax.legend(frameon=False)

    # Panel C: ED Fig. 7 analog — LO deviance probability scaling (100%, 80%, 12.5%)
    ax = axes[1, 0]
    probs = ["1.000", "0.800", "0.125"]
    plbls = ["100% LO", "80% LO", "12.5% LO"]
    xp = np.arange(len(probs))
    v1_dev = [ed7[f"p_lo_{p}"]["V1_E_LO_hz"]["mean"] for p in probs]
    v1_dev_se = [ed7[f"p_lo_{p}"]["V1_E_LO_hz"]["sem"] for p in probs]
    h_dev = [ed7[f"p_lo_{p}"]["H_E_LO_hz"]["mean"] for p in probs]
    h_dev_se = [ed7[f"p_lo_{p}"]["H_E_LO_hz"]["sem"] for p in probs]
    w2 = 0.35
    ax.bar(xp - w2 / 2, v1_dev, width=w2, yerr=v1_dev_se, capsize=3, color="#2f855a", label="V1_E LO")
    ax.bar(xp + w2 / 2, h_dev, width=w2, yerr=h_dev_se, capsize=3, color="#805ad5", label="H_E LO")
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("LO Δ(P4 − P3) (Hz)")
    ax.set_title("C. LO Deviance-Probability Scaling (ED Fig. 7 Analog)")
    ax.legend(frameon=False)

    # Panel D: Inhibitory cell-type GO test (Fig. 4d analog) & Active Fixation check
    ax = axes[1, 1]
    cats = ["V1 PV", "V1 SST", "H PV", "H SST"]
    vals = [wx500["V1_PV_GO"]["mean"], wx500["V1_SST_GO"]["mean"], wx500["H_PV_GO"]["mean"], wx500["H_SST_GO"]["mean"]]
    errs = [wx500["V1_PV_GO"]["sem"], wx500["V1_SST_GO"]["sem"], wx500["H_PV_GO"]["sem"], wx500["H_SST_GO"]["sem"]]
    xc = np.arange(len(cats))
    ax.bar(xc, vals, yerr=errs, capsize=3, color="#718096")
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("GO Δ(P4 − P3) (Hz)")
    ax.set_title("D. Inhibitory Subtype GO Contrast & T2 Fixation")
    ax.text(
        0.48, 0.06,
        f"T2 Fixation (k_v=0, 531ms): {100*t2['valid_fixation_rate']:.0f}% valid\n"
        f"|r_A − r_B| = {t2['abs_p4_rad_A_vs_B_diff']:.4f} (zero leakage)",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#edf2f7", edgecolor="#cbd5e0"),
    )

    fig.suptitle("Fixation-GLO P1: Emergent Sequence-Context, Reversal & Causal Feedback", fontsize=12, fontweight="bold")
    OUT_GLO_1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GLO_1, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if LANSA_P0.exists() and LANSA_P1.exists():
        _build_lansa_fig1()
        _build_lansa_fig2()
        print(f"Generated {OUT_LANSA_1.relative_to(ROOT)} and {OUT_LANSA_2.relative_to(ROOT)}", flush=True)
    if GLO_P1.exists():
        _build_glo_fig()
        print(f"Generated {OUT_GLO_1.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
