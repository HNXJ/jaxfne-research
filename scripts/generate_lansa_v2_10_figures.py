#!/usr/bin/env python3
"""Generate LANSA v2.10 main Fig 10 and supplementary Fig S30 from sealed JSON receipts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REALIZ_JSON = ROOT / "results" / "lansa_divergence" / "realizability_audit_and_spiking_transfer_v1.json"
ADEX_JSON = ROOT / "results" / "lansa_divergence" / "adex_transfer_and_area_residuals_v1.json"
OUT_MAIN = ROOT / "paper" / "_archive" / "jomission_lansa_v2_10" / "figures" / "fig10_realizability_and_adex_transfer.png"
OUT_SUPP = ROOT / "paper" / "_archive" / "jomission_lansa_v2_10" / "supplement_figures" / "figS30_nonnormality_loao_and_adex_eigenmodes.png"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    realiz = json.loads(REALIZ_JSON.read_text(encoding="utf-8"))
    adex = json.loads(ADEX_JSON.read_text(encoding="utf-8"))

    # --- Main Figure 10 (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), dpi=220)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, left=0.07, right=0.97, top=0.93, bottom=0.08)

    # Panel A: Covariance equivalence class (hard-exclusion reopt) & top-K PSD
    ax = axes[0, 0]
    p1a = realiz["part1a_psd_and_hard_exclusion"]
    labels_a = ["Base\nRank-3", "Top-4\nPSD", "Rm\n(6,7)", "Excl\n(6,7)", "Excl\n(5,7)", "Excl\nBoth"]
    he = p1a["hard_exclusion_reoptimization"]
    r_ab_a = [
        p1a["baseline_rank3_v1"]["r_ab"],
        p1a["topk_sparsification_audit"]["top_4"]["r_ab_after_psd_proj"],
        p1a["pair_removal_audit"]["remove_D_AMPA__D_PV"]["r_ab_after_psd_proj"],
        he["hard_exclude_D_AMPA__D_PV"]["r_ab"],
        he["hard_exclude_M_SST__D_PV"]["r_ab"],
        he["hard_exclude_both_67_and_57"]["r_ab"],
    ]
    r_gm_a = [
        p1a["baseline_rank3_v1"]["r_gm40"],
        p1a["topk_sparsification_audit"]["top_4"]["r_gm40_after_psd_proj"],
        p1a["pair_removal_audit"]["remove_D_AMPA__D_PV"]["r_gm40_after_psd_proj"],
        he["hard_exclude_D_AMPA__D_PV"]["r_gm40"],
        he["hard_exclude_M_SST__D_PV"]["r_gm40"],
        he["hard_exclude_both_67_and_57"]["r_gm40"],
    ]
    x = np.arange(len(labels_a))
    w = 0.36
    ax.bar(x - w / 2, r_ab_a, w, color="#1f4e78", label=r"$\alpha/\beta$ ($10$--$30$ Hz)")
    ax.bar(x + w / 2, r_gm_a, w, color="#d95f02", label=r"$\gamma$ ($40$--$100$ Hz)")
    ax.axhline(0.60, color="#666666", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Laminar profile correlation ($r$)")
    ax.set_title("A. Feasible covariance equivalence class")
    ax.legend(frameon=False, loc="upper right", ncol=2)

    # Panel B: Gain-bounded linear realizability & actual transient amplification
    ax = axes[0, 1]
    g_vals = [0.5, 1.0, 2.0, 4.0]
    p1b_g = realiz["part1b_gain_bounded_linear_circuit_audits"]["gain_bound_sweep"]
    p1_tr = adex["part1_transient_amplification_and_resolvent"]
    rab_g = [p1b_g[f"G_max_{g}"]["area_scores"]["V1_macaque"]["r_ab"] for g in g_vals]
    rgm_g = [p1b_g[f"G_max_{g}"]["area_scores"]["V1_macaque"]["r_gm40"] for g in g_vals]
    mpeak = [p1_tr[f"G_max_{g}"]["M_peak_expm_2norm"] for g in g_vals]
    xg = np.arange(len(g_vals))
    ax.plot(xg, rab_g, "o-", color="#1f4e78", lw=1.8, label=r"$r_{\alpha\beta}$ (V1)")
    ax.plot(xg, rgm_g, "s-", color="#d95f02", lw=1.8, label=r"$r_{\gamma}$ (V1)")
    ax.set_xticks(xg)
    ax.set_xticklabels([f"{g}" for g in g_vals])
    ax.set_xlabel(r"Physiological gain bound $G_{\max} = \max \tau_i W_{ij}$")
    ax.set_ylabel("Profile correlation ($r$)")
    ax.set_ylim(0.0, 1.08)
    ax2 = ax.twinx()
    ax2.plot(xg, mpeak, "^--", color="#2ca02c", lw=1.6, label=r"$M_{\mathrm{peak}} = \max_t \|e^{At}\|_2$")
    ax2.set_ylabel(r"Transient peak $M_{\mathrm{peak}}$", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0.8, 5.8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc="center left")
    ax.set_title("B. Gain-bounded circuits & transient amplification")

    # Panel C: Acute vs. Reoptimized ablations & LOAO generalization
    ax = axes[1, 0]
    avr = realiz["part1b_gain_bounded_linear_circuit_audits"]["acute_vs_reoptimized_ablations_at_G2"]
    loao = realiz["part1b_gain_bounded_linear_circuit_audits"]["leave_one_area_out_holdout_at_G2"]
    cat_labels = ["Ref\nM0", "Acute\nNo-Int", "Reopt\nNo-Int", "Acute\nNo-SST", "Reopt\nNo-SST", "LOAO\nV1", "LOAO\nV4", "LOAO\ndlPFC"]
    cat_rab = [
        avr["M0_reference"]["area_scores"]["V1_macaque"]["r_ab"],
        avr["acute_fixed_parameter"]["acute_no_interlaminar"]["V1_macaque"]["r_ab"],
        avr["independently_reoptimized"]["reopt_M1_no_interlaminar"]["area_scores"]["V1_macaque"]["r_ab"],
        avr["acute_fixed_parameter"]["acute_no_SST"]["V1_macaque"]["r_ab"],
        avr["independently_reoptimized"]["reopt_M2_no_SST"]["area_scores"]["V1_macaque"]["r_ab"],
        loao["holdout_V1_macaque"]["held_out_eval"]["r_ab"],
        loao["holdout_V4_IT_macaque"]["held_out_eval"]["r_ab"],
        loao["holdout_dlPFC_macaque"]["held_out_eval"]["r_ab"],
    ]
    cat_rgm = [
        avr["M0_reference"]["area_scores"]["V1_macaque"]["r_gm40"],
        avr["acute_fixed_parameter"]["acute_no_interlaminar"]["V1_macaque"]["r_gm40"],
        avr["independently_reoptimized"]["reopt_M1_no_interlaminar"]["area_scores"]["V1_macaque"]["r_gm40"],
        avr["acute_fixed_parameter"]["acute_no_SST"]["V1_macaque"]["r_gm40"],
        avr["independently_reoptimized"]["reopt_M2_no_SST"]["area_scores"]["V1_macaque"]["r_gm40"],
        loao["holdout_V1_macaque"]["held_out_eval"]["r_gm40"],
        loao["holdout_V4_IT_macaque"]["held_out_eval"]["r_gm40"],
        loao["holdout_dlPFC_macaque"]["held_out_eval"]["r_gm40"],
    ]
    xc = np.arange(len(cat_labels))
    ax.bar(xc - w / 2, cat_rab, w, color="#1f4e78", label=r"$r_{\alpha\beta}$")
    ax.bar(xc + w / 2, cat_rgm, w, color="#d95f02", label=r"$r_{\gamma}$")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.axvline(4.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cat_labels, fontsize=7.0)
    ax.set_ylim(-0.30, 1.05)
    ax.set_ylabel("Laminar profile correlation ($r$)")
    ax.set_title(r"C. Acute vs. reoptimized ablations & LOAO ($G_{\max}=2.0$)")
    ax.legend(frameon=False, loc="lower left")

    # Panel D: AdEx susceptibilities & spectrum-blind spiking transfer
    ax = axes[1, 1]
    sp_arms = realiz["part2_spectrum_blind_spiking_transfer"]
    arm_keys = ["S0_baseline_L0", "S1_L5_global_R4", "S2_M0_pathway_transfer", "S3_M0_pathway_plus_M_local"]
    arm_lbls = ["Baseline", "Global\nRec.", "Pathway\nTransfer", "Pathway\n+ L4"]
    rab_s = [sp_arms[k]["V1_r_ab"]["mean"] for k in arm_keys]
    rab_sd = [sp_arms[k]["V1_r_ab"]["sd"] for k in arm_keys]
    rgm_s = [sp_arms[k]["V1_r_gm40"]["mean"] for k in arm_keys]
    rgm_sd = [sp_arms[k]["V1_r_gm40"]["sd"] for k in arm_keys]
    xs = np.arange(len(arm_keys))
    ax.bar(xs - w / 2, rab_s, w, yerr=rab_sd, capsize=3, color="#1f4e78", label=r"AdEx $r_{\alpha\beta}$")
    ax.bar(xs + w / 2, rgm_s, w, yerr=rgm_sd, capsize=3, color="#d95f02", label=r"AdEx $r_{\gamma}$")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(arm_lbls)
    ax.set_ylim(-0.65, 0.75)
    ax.set_ylabel("V1 LFP profile correlation ($n=3$ seeds)")
    ax.set_title("D. Spectrum-blind AdEx pathway transfer")
    chi = adex["part2_adex_mechanistic_transfer_gap"]["open_loop_susceptibilities"]
    ax.text(
        0.03, 0.95,
        f"Open-loop $\\chi_E$: {chi['E']['chi_mag_ab_hz_per_nA']:.0f} -> {chi['E']['chi_mag_gm40_hz_per_nA']:.0f} Hz/nA\n"
        f"Open-loop $\\chi_{{PV}}$: {chi['PV']['chi_mag_ab_hz_per_nA']:.0f} -> {chi['PV']['chi_mag_gm40_hz_per_nA']:.0f} Hz/nA",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f7f7f7", ec="#cccccc"),
    )
    ax.legend(frameon=False, loc="lower right")

    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MAIN, dpi=220)
    plt.close(fig)

    # --- Supplementary Figure S30 (2x2) ---
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), dpi=220)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, left=0.07, right=0.97, top=0.93, bottom=0.08)

    # S30 A: ||exp(At)||_2 transient trajectories
    ax = axes[0, 0]
    cols = ["#1f4e78", "#2b8cbe", "#d95f02", "#99000d"]
    for gm, col in zip(g_vals, cols):
        row = p1_tr[f"G_max_{gm}"]
        ax.plot(row["t_grid_ms_sample"], row["expm_2norm_sample"], color=col, lw=1.7, label=f"$G_{{\\max}}={gm}$ ($H_2={row['h2_amplification_ratio']:.2f}\\times$)")
    ax.axhline(1.0, color="#666666", ls="--", lw=0.8)
    ax.set_xlabel("Time $t$ (ms)")
    ax.set_ylabel(r"Propagator norm $\|e^{At}\|_2$")
    ax.set_title("A. Exact nonnormal transient trajectories")
    ax.legend(frameon=False, loc="upper right")

    # S30 B: Cross-area counterfactual attribution
    ax = axes[0, 1]
    cf = adex["part3_cross_area_loao_residuals"]["counterfactual_residual_matrix_G2"]
    areas = ["V1_macaque", "V4_IT_macaque", "dlPFC_macaque"]
    albls = ["V1", "V4/IT", "dlPFC"]
    v1_on_a = [cf[a]["V1_circuit_on_K_area"]["r_ab"] for a in areas]
    chen_a = [cf[a]["V1_circuit_plus_Chen2023_reweight"]["r_ab"] for a in areas]
    reopt_a = [cf[a]["area_reoptimized_M0"]["r_ab"] for a in areas]
    xa = np.arange(len(areas))
    wb = 0.25
    ax.bar(xa - wb, v1_on_a, wb, color="#756bb1", label=r"V1 circuit on $K_{\mathrm{area}}$")
    ax.bar(xa, chen_a, wb, color="#31a354", label="+ Chen2023 density")
    ax.bar(xa + wb, reopt_a, wb, color="#1f4e78", label=r"Area-reopt on $K_{\mathrm{area}}$")
    ax.set_xticks(xa)
    ax.set_xticklabels(albls)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel(r"$\alpha/\beta$ profile correlation ($r_{\alpha\beta}$)")
    ax.set_title("B. Cross-area residual attribution ($G_{\\max}=2.0$)")
    ax.legend(frameon=False, loc="upper left")

    # S30 C: Eigenmode variance spectrum (Linear vs AdEx)
    ax = axes[1, 0]
    s3_eig = adex["part2_adex_mechanistic_transfer_gap"]["closed_loop_adex_arms"]["S3_M0_pathway_plus_M_local"]["eigenmode_alignment_ab"]
    k_idx = np.arange(1, 4)
    ax.bar(k_idx - 0.18, s3_eig["top3_var_frac_lin"], 0.34, color="#1f4e78", label=r"Linear $\mathbf{S}_I^{\mathrm{lin}}$ ($G_{\max}=0.5$)")
    ax.bar(k_idx + 0.18, s3_eig["top3_var_frac_adex"], 0.34, color="#d95f02", label=r"AdEx $\mathbf{S}_I^{\mathrm{AdEx}}$ (Pathway+L4)")
    ax.set_xticks(k_idx)
    ax.set_xticklabels(["Mode 1", "Mode 2", "Mode 3"])
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel("Fractional variance")
    ax.set_title(r"C. $\alpha/\beta$ eigenmode spectrum (low-rank vs. diffuse)")
    ax.legend(frameon=False, loc="upper right")

    # S30 D: Effective loop gain spectral radius at 20 Hz and 60 Hz
    ax = axes[1, 1]
    lin_ref = adex["part2_adex_mechanistic_transfer_gap"]["linear_reference_gains"]
    cl_arms = adex["part2_adex_mechanistic_transfer_gap"]["closed_loop_adex_arms"]
    g_lbls = ["Lin\nG=0.5", "Lin\nG=2.0", "AdEx\nBase", "AdEx\nPath.", "AdEx\nPath.+L4"]
    rho_20 = [
        lin_ref["G_max_0.5"]["20Hz"]["spectral_radius"],
        lin_ref["G_max_2.0"]["20Hz"]["spectral_radius"],
        cl_arms["S0_baseline_L0"]["effective_loop_gain"]["20Hz"]["spectral_radius"],
        cl_arms["S2_M0_pathway_transfer"]["effective_loop_gain"]["20Hz"]["spectral_radius"],
        cl_arms["S3_M0_pathway_plus_M_local"]["effective_loop_gain"]["20Hz"]["spectral_radius"],
    ]
    rho_60 = [
        lin_ref["G_max_0.5"]["60Hz"]["spectral_radius"],
        lin_ref["G_max_2.0"]["60Hz"]["spectral_radius"],
        cl_arms["S0_baseline_L0"]["effective_loop_gain"]["60Hz"]["spectral_radius"],
        cl_arms["S2_M0_pathway_transfer"]["effective_loop_gain"]["60Hz"]["spectral_radius"],
        cl_arms["S3_M0_pathway_plus_M_local"]["effective_loop_gain"]["60Hz"]["spectral_radius"],
    ]
    xg2 = np.arange(len(g_lbls))
    ax.bar(xg2 - 0.18, rho_20, 0.34, color="#1f4e78", label="20 Hz")
    ax.bar(xg2 + 0.18, rho_60, 0.34, color="#d95f02", label="60 Hz")
    ax.set_xticks(xg2)
    ax.set_xticklabels(g_lbls)
    ax.set_ylabel(r"Effective loop-gain $\rho(G_{\mathrm{eff}}(f))$")
    ax.set_title("D. Frequency-dependent loop-gain spectral radius")
    ax.legend(frameon=False, loc="upper right")

    OUT_SUPP.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_SUPP, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_MAIN} and {OUT_SUPP}")


if __name__ == "__main__":
    main()
