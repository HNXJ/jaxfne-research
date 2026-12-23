#!/usr/bin/env python3
"""Generate Fixation v2 figures from sealed Stage 1 diagnostic & bio-plasticity JSONs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIO_JSON = ROOT / "results" / "fixation_boat" / "stage1_oracle_convergence_and_bio_plasticity_2025.json"
DIAG_JSON = ROOT / "results" / "fixation_boat" / "stage1_diagnostic_oracle_and_5factor_audit_2025.json"
OUT_FIG1 = ROOT / "paper" / "_archive" / "jomission_fixation_v2" / "figures" / "fig_fixation_v2_oracle_cost_landscape.png"
OUT_FIG2 = ROOT / "paper" / "_archive" / "jomission_fixation_v2" / "figures" / "fig_fixation_v2_five_factor_decomposition.png"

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
    bio = json.loads(BIO_JSON.read_text(encoding="utf-8"))
    diag = json.loads(DIAG_JSON.read_text(encoding="utf-8"))

    # --- Figure 1: Diagnostic Oracle SNR & Cost-vs-Fixation Landscape (1x3) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=220)
    fig.subplots_adjust(wspace=0.38, left=0.06, right=0.95, top=0.86, bottom=0.16)

    # Panel A: CRN-antithetic FD SNR across eps for W_ep15, W_ep100, W_stab
    ax = axes[0]
    crn = diag["part1_convergent_diagnostic_oracle"]["crn_antithetic_fd_convergence"]
    eps_vals = [r["eps"] for r in crn["W_ep15"]["eps_sweep"]]
    xe = np.arange(len(eps_vals))
    w = 0.24
    for idx, (wlbl, col, lbl) in enumerate((
        ("W_ep15", "#1f4e78", r"$W_{\mathrm{ep15}}$"),
        ("W_ep100", "#d95f02", r"$W_{\mathrm{ep100}}$"),
        ("W_stab", "#2ca02c", r"$W_{\mathrm{stab}}$"),
    )):
        snrs = [max(r["g_p_snr"], r["g_d_snr"]) for r in crn[wlbl]["eps_sweep"]]
        ax.bar(xe + (idx - 1) * w, snrs, w, color=col, label=lbl)
    ax.axhline(2.0, color="#666666", ls="--", lw=0.9, label="SNR = 2.0")
    ax.set_xticks(xe)
    ax.set_xticklabels([f"{e:.2f}" for e in eps_vals])
    ax.set_xlabel(r"Perturbation $\epsilon$")
    ax.set_ylabel(r"Max CRN-antithetic $|g|/\mathrm{SEM}$")
    ax.set_title("A. Smoothed diagnostic oracle SNR")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: 5x5 Normative J landscape (homogeneous)
    ax = axes[1]
    hom = diag["part2_cost_vs_fixation_landscape"]["homogeneous"]
    wp_g = hom["wp_grid"]
    wd_g = hom["wd_grid"]
    J_mat = np.zeros((len(wd_g), len(wp_g)))
    S_mat = np.zeros((len(wd_g), len(wp_g)))
    for c in hom["grid_cells"]:
        i = wd_g.index(c["w_d"])
        j = wp_g.index(c["w_p"])
        J_mat[i, j] = c["normative_J_mean"]
        S_mat[i, j] = c["sustained_fixation_rate"]
    im = ax.imshow(J_mat, origin="lower", aspect="auto", cmap="viridis_r")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"Normative cost $J$")
    ax.set_xticks(np.arange(len(wp_g)))
    ax.set_xticklabels([f"{v:.2f}" for v in wp_g])
    ax.set_yticks(np.arange(len(wd_g)))
    ax.set_yticklabels([f"{v:.2f}" for v in wd_g])
    ax.set_xlabel(r"Restoring weight $w_p$")
    ax.set_ylabel(r"Damping weight $w_d$")
    ax.set_title(rf"B. Cost valley vs. ridge ($\rho_s={hom['spearman_J_vs_sust']:.2f}$)")
    ax.text(0, 0, "Zero\n90.0", ha="center", va="center", color="white", fontsize=6.5, fontweight="bold")

    # Panel C: Sustained fixation rate on same 5x5 plane + bio arms R0..R5
    ax = axes[2]
    im2 = ax.imshow(S_mat, origin="lower", aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Sustained fixation rate")
    ax.set_xticks(np.arange(len(wp_g)))
    ax.set_xticklabels([f"{v:.2f}" for v in wp_g])
    ax.set_yticks(np.arange(len(wd_g)))
    ax.set_yticklabels([f"{v:.2f}" for v in wd_g])
    ax.set_xlabel(r"Restoring weight $w_p$")
    ax.set_ylabel(r"Damping weight $w_d$")
    ax.set_title(r"C. Sustained fixation basin ($k_v=0$)")
    for i in range(len(wd_g)):
        for j in range(len(wp_g)):
            if S_mat[i, j] > 0.0:
                ax.text(j, i, f"{S_mat[i, j]:.2f}", ha="center", va="center",
                        color=("white" if S_mat[i, j] > 0.55 else "black"), fontsize=6.5)

    OUT_FIG1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG1, dpi=220)
    plt.close(fig)

    # --- Figure 2: Five-Factor Decomposition & Biological Plasticity (1x3) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=220)
    fig.subplots_adjust(wspace=0.32, left=0.06, right=0.97, top=0.86, bottom=0.18)

    # Panel A: Velocity decoding R^2
    ax = axes[0]
    vd = diag["part3_five_factor_audit"]["factor1_observability"]["empirical_velocity_decoding_R2"]
    v_lbls = ["Instant\nLIF", "2-step\nLIF", "5-step\nLIF", "2-step\nPos (4ch)", "Explicit\n8-ch"]
    v_vals = [
        vd["R2_v_from_instant_100LIF"],
        vd["R2_v_from_2step_lag_100LIF"],
        vd["R2_v_from_5step_lag_100LIF"],
        vd["R2_v_from_2step_pos_4ch"],
        vd["R2_v_from_explicit_u8"],
    ]
    cols_v = ["#b2182b" if v < 0 else "#1f4e78" for v in v_vals]
    xv = np.arange(len(v_lbls))
    ax.bar(xv, v_vals, 0.55, color=cols_v)
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(xv)
    ax.set_xticklabels(v_lbls, fontsize=7.2)
    ax.set_ylim(-0.60, 1.05)
    ax.set_ylabel(r"Held-out velocity $R^2_v$")
    ax.set_title("A. Factor 1: Temporal velocity observability")

    # Panel B: Constructive controllability vs biological arms at k_v = 0
    ax = axes[1]
    p2_bio = bio["part2_biological_closed_loop_arms"]
    f3 = diag["part3_five_factor_audit"]["factor3_controllability_kv0"]
    c_lbls = ["R0\nBase", "R1\nFast", "R2\nSens", "R3\nInit", "R4\nStage", "R5\nEpis.", "TD\n2-step", "u8\nCtrl"]
    c_sust = [
        p2_bio["R0_baseline_homog"]["ep60_eval"]["sustained_fixation_rate"],
        p2_bio["R1_fast_elig_homog"]["ep60_eval"]["sustained_fixation_rate"],
        p2_bio["R2_recruit_sens_norm_eta"]["ep60_eval"]["sustained_fixation_rate"],
        p2_bio["R3_recruit_rate_init_and_sens_norm"]["ep60_eval"]["sustained_fixation_rate"],
        p2_bio["R4_staged_recruitment"]["ep60_eval"]["sustained_fixation_rate"],
        p2_bio["R5_timescale_separated_episodic"]["ep60_eval"]["sustained_fixation_rate"],
        f3["position_only_2step_td_spiking_controller"]["sustained_fixation_rate"],
        f3["explicit_u8_spiking_controller"]["sustained_fixation_rate"],
    ]
    c_acq = [
        p2_bio["R0_baseline_homog"]["ep60_eval"]["acquisition_rate"],
        p2_bio["R1_fast_elig_homog"]["ep60_eval"]["acquisition_rate"],
        p2_bio["R2_recruit_sens_norm_eta"]["ep60_eval"]["acquisition_rate"],
        p2_bio["R3_recruit_rate_init_and_sens_norm"]["ep60_eval"]["acquisition_rate"],
        p2_bio["R4_staged_recruitment"]["ep60_eval"]["acquisition_rate"],
        p2_bio["R5_timescale_separated_episodic"]["ep60_eval"]["acquisition_rate"],
        f3["position_only_2step_td_spiking_controller"]["acquisition_rate"],
        f3["explicit_u8_spiking_controller"]["acquisition_rate"],
    ]
    xc = np.arange(len(c_lbls))
    ax.bar(xc - 0.18, c_acq, 0.34, color="#6baed6", label="Acquisition")
    ax.bar(xc + 0.18, c_sust, 0.34, color="#1f4e78", label="Sustained")
    ax.axvline(5.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=6.8)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Fraction of starts ($n=20$)")
    ax.set_title(r"B. Bio learning ($R_0$--$R_5$) vs. constructive $k_v=0$")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Biological arms normative J drop without sustained fixation
    ax = axes[2]
    bio_keys = [
        "R0_baseline_homog",
        "R1_fast_elig_homog",
        "R2_recruit_sens_norm_eta",
        "R3_recruit_rate_init_and_sens_norm",
        "R4_staged_recruitment",
        "R5_timescale_separated_episodic",
    ]
    j_vals = [p2_bio[k]["ep60_eval"]["normative_J_mean"] for k in bio_keys]
    xb = np.arange(len(bio_keys))
    ax.bar(xb, j_vals, 0.55, color=["#756bb1", "#756bb1", "#31a354", "#31a354", "#d95f02", "#d95f02"])
    ax.axhline(90.0, color="#666666", ls="--", lw=0.9, label="Zero-gain valley (J=90)")
    ax.set_xticks(xb)
    ax.set_xticklabels([f"R{i}" for i in range(6)])
    ax.set_ylabel(r"Normative cost $J$ (ep 60)")
    ax.set_title("C. Cost reduction without sustained fixation")
    ax.legend(frameon=False, loc="upper left")

    OUT_FIG2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG2, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_FIG1} and {OUT_FIG2}")


if __name__ == "__main__":
    main()
