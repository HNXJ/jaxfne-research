#!/usr/bin/env python3
"""Build Figures 12 and 13 for SCI-PROPOFOL-MULTISCALE v4 (joint empirical qual)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "jomission_propofol_multiscale" / "figures"

plt.rcParams.update({
    "font.size": 8.6,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.6,
    "legend.fontsize": 6.9,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def build_fig12() -> None:
    v4 = json.loads((RES_DIR / "propofol_v4_joint_empirical_qual_v1.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(hspace=0.38, wspace=0.30, left=0.075, right=0.96, top=0.92, bottom=0.10)

    # Panel A: Area-order harmonization impact (Mary vs MrJones r_slow & r_alpha) with Fisher-z 95% CIs
    ax = axes[0, 0]
    raw_a = v4["block_a_empirical_correctness"]["transitive_area_audit_raw"]
    hrm_a = v4["block_a_empirical_correctness"]["transitive_area_audit_harmonized"]
    x = np.arange(2)
    w = 0.34
    rv_vals = [raw_a["r_mary_vs_mrjones_slow"], raw_a["r_mary_vs_mrjones_alpha"]]
    hv_vals = [hrm_a["r_mary_vs_mrjones_slow"], hrm_a["r_mary_vs_mrjones_alpha"]]
    r_ci = [raw_a["r_mary_vs_mrjones_slow_ci95"]["fisher_z_ci95"], raw_a["r_mary_vs_mrjones_alpha_ci95"]["fisher_z_ci95"]]
    h_ci = [hrm_a["r_mary_vs_mrjones_slow_ci95"]["fisher_z_ci95"], hrm_a["r_mary_vs_mrjones_alpha_ci95"]["fisher_z_ci95"]]
    r_err = np.array([[v - lo for v, (lo, hi) in zip(rv_vals, r_ci)], [hi - v for v, (lo, hi) in zip(rv_vals, r_ci)]])
    h_err = np.array([[v - lo for v, (lo, hi) in zip(hv_vals, h_ci)], [hi - v for v, (lo, hi) in zip(hv_vals, h_ci)]])
    ax.bar(x - w / 2, rv_vals, w, yerr=r_err, capsize=3, error_kw={"lw": 0.9, "ecolor": "#444444"}, color="#d95f02", label="Raw (10/21 swapped)")
    ax.bar(x + w / 2, hv_vals, w, yerr=h_err, capsize=3, error_kw={"lw": 0.9, "ecolor": "#444444"}, color="#1b9e77", label="Harmonized (area-matched)")
    ax.axhline(0.0, color="#444444", lw=0.8)
    for i, (rv, hv) in enumerate(zip(rv_vals, hv_vals)):
        ax.text(i - w / 2, r_ci[i][1] + 0.04, f"{rv:+.2f}", ha="center", va="bottom", fontsize=7.0)
        ax.text(i + w / 2, h_ci[i][1] + 0.04, f"{hv:+.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(("Slow-wave (0.5–4 Hz)", "Alpha (8–14 Hz)"))
    ax.set_ylabel("Mary vs MrJones 6-pair r (Fisher-z 95% CI)")
    ax.set_ylim(-0.95, 1.25)
    ax.set_title("A. Area-Order Harmonization (Descriptive, n=6 Pairs)")
    ax.legend(frameon=False, loc="lower left")

    # Panel B: Heterogeneous cortical suppression variants S0..S3 (held-out joint loss & R^2)
    ax = axes[0, 1]
    vars_b = v4["block_b_heterog_suppression_s0_s3"]["variants"]
    keys_b = ("S0_homog_tonic", "S1_heterog_tonic_only", "S2_heterog_phasic_only", "S3_heterog_tonic_plus_phasic")
    lbls_b = ("S0\nHomog\ntonic", "S1*\nHeterog\ntonic", "S2\nHeterog\nphasic", "S3\nHeterog\ntonic+ph.")
    xb = np.arange(4)
    losses = [vars_b[k]["heldout_metrics"]["joint_norm_loss"] for k in keys_b]
    r2s = [vars_b[k]["heldout_metrics"]["mean_r2"] for k in keys_b]
    wb = 0.34
    ax.bar(xb - wb / 2, losses, wb, color="#7570b3", label="Held-out joint loss")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xb + wb / 2, r2s, wb, color="#1b9e77", label="Held-out mean R²")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b)
    ax.set_ylabel("Joint loss (lower better)", color="#7570b3")
    ax2.set_ylabel("Mean rate R²", color="#1b9e77")
    ax.set_ylim(0, 15.8)
    ax2.set_ylim(0, 1.0)
    ax.set_title("B. Heterogeneous Cortical Suppression (S0–S3)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, loc="upper right", fontsize=6.9)

    # Panel C: Full 42-bin Δcoh(f) across M0..M5_mixed vs empirical harmonized held-out
    ax = axes[1, 0]
    bc = v4["block_c_6model_slowwave_ladder"]
    freqs = np.asarray(v4["block_a_empirical_correctness"]["transitive_area_audit_harmonized"]["mean_delta_coh_42bin"], dtype=np.float64)
    freq_x = np.geomspace(0.2, 199.6, len(freqs))
    ax.plot(freq_x, bc["emp_heldout_dspec42"], color="#202124", lw=2.2, label="Empirical (held-out, harm.)")
    for mid, lbl, col, ls in (
        ("M0_indep", "M0 indep.", "#7f7f7f", ":"),
        ("M1_shared_ou", "M1 shared OU (σ=0.80)", "#e6ab02", "--"),
        ("M2_recurrent_cort", "M2 cort. rec.", "#7570b3", "-."),
        ("M3_common_tc_gabab", "M3 open TC (GABA_B)", "#2b8cbe", "-"),
        ("M4_bidir_tc_gabab", "M4 closed TC (GABA_B)", "#d95f02", "--"),
    ):
        ax.plot(freq_x, bc["models"][mid]["pred_delta_coh_42bin"], color=col, lw=1.4, ls=ls, label=lbl)
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 200.0)
    ax.set_ylim(-0.08, 0.72)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Δ coherence (LOC − Awake)")
    ax.set_title("C. 42-Bin Δcoh(f) (L=33 Debiased Welch)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.6)

    # Panel D: Harmonized 6-pair slow-wave spatial correlation r_sw & alpha r_al
    ax = axes[1, 1]
    mids = ("M0_indep", "M1_shared_ou", "M2_recurrent_cort", "M3_common_tc_gabab", "M4_bidir_tc_gabab", "M5_mixed_two_gen")
    mlbls = ("M0\nindep", "M1\nOU", "M2\nrec", "M3\noTC", "M4\ncTC", "M5\nmix")
    xm = np.arange(len(mids))
    rsw = [bc["models"][m]["heldout_r_pair_slow_mean"] for m in mids]
    ral = [bc["models"][m]["heldout_r_pair_alpha_mean"] for m in mids]
    ax.bar(xm - 0.18, rsw, 0.34, color="#d95f02", label="r_pair slow (0.5–4 Hz)")
    ax.bar(xm + 0.18, ral, 0.34, color="#377eb8", label="r_pair alpha (8–14 Hz)")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls)
    ax.set_ylabel("6-pair correlation with held-out")
    ax.set_ylim(-0.30, 0.72)
    ax.set_title("D. 6-Pair Spatial Topography Match (6 Unseen Seeds)")
    ax.legend(frameon=False, loc="upper right")

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v4: Area Harmonization, Heterogeneous NMM & 6-Model Ladder", fontsize=10.8, fontweight="bold")
    out = RES_DIR / "fig12_v4_heterog_suppression_and_6model_ladder.png"
    fig.savefig(out)
    shutil.copy2(out, PAPER_FIG_DIR / out.name)
    plt.close(fig)
    print(f"WROTE {out}")


def build_fig13() -> None:
    v4 = json.loads((RES_DIR / "propofol_v4_joint_empirical_qual_v1.json").read_text())
    bd = v4["block_d_identifiability_and_4way_dosing"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(hspace=0.38, wspace=0.30, left=0.08, right=0.96, top=0.92, bottom=0.10)

    # Panel A: Session-level (n_eff=15) interpolated 1D profile likelihood
    ax = axes[0, 0]
    for k, lbl, col in (
        ("nmm_lambda_max_add", "λ_max^add (phasic GABA_A)", "#d95f02"),
        ("g_tonic_max", "g_tonic,max (tonic GABA_A)", "#1b9e77"),
    ):
        pl = bd["profile_likelihood_session_n15"][k]
        g = np.asarray(pl["grid"], dtype=np.float64)
        gn = (g - g.min()) / max(g.max() - g.min(), 1e-12)
        ax.plot(gn, pl["delta_nll_n15"], marker="o", lw=2.0, color=col, label=lbl)
    ax.axhline(1.9207, color="#202124", lw=1.1, ls="--", label="95% heuristic threshold (n=15)")
    ax.set_xlabel("Normalized parameter grid [0, 1]")
    ax.set_ylabel("Quasi ΔNLL (unclamped, n_eff=15)")
    ax.set_title("A. Quasi-Profile Likelihood (Heterog. S3 Stress Test)")
    ax.legend(frameon=False, loc="upper center")

    # Panel B: Parameter-subspace SVD variance explained
    ax = axes[0, 1]
    ev = np.asarray(bd["subspace_svd"]["explained_var_frac"], dtype=np.float64) * 100.0
    xs = np.arange(1, ev.size + 1)
    ax.bar(xs, ev, 0.58, color="#7570b3", label="Individual mode")
    ax.plot(xs, np.cumsum(ev), color="#1b9e77", marker="o", lw=1.8, label="Cumulative")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"v{i}" for i in xs])
    ax.set_ylabel("Variance explained (%)")
    ax.set_ylim(0, 112)
    ax.set_title("B. Bootstrap Parameter-Subspace SVD (B=40)")
    ax.legend(frameon=False, loc="center right")

    # Panel C: 4-way decomposed P1..P6 variance shares
    ax = axes[1, 0]
    dosing = bd["dosing_p1_p6_4way"]
    pkeys = list(dosing.keys())
    plbls = [
        f"{k.split('_')[0]}\n({'I/E' if dosing[k]['extrapolation_direction']=='RECOVERY_UNOBSERVED' else ('I' if dosing[k]['domain_tag']=='INTERPOLATION' else 'E')})"
        for k in pkeys
    ]
    s_pk = np.array([dosing[k]["variance_shares_4way"]["pk"] for k in pkeys]) * 100.0
    s_pd = np.array([dosing[k]["variance_shares_4way"]["pd"] for k in pkeys]) * 100.0
    s_nm = np.array([dosing[k]["variance_shares_4way"]["neural_model"] for k in pkeys]) * 100.0
    s_ob = np.array([dosing[k]["variance_shares_4way"]["observation_model"] for k in pkeys]) * 100.0
    xp = np.arange(len(pkeys))
    ax.bar(xp, s_pk, 0.60, color="#d95f02", label="PK (±25% W^0.75)")
    ax.bar(xp, s_pd, 0.60, bottom=s_pk, color="#1b9e77", label="PD (B=40 w/ h_b)")
    ax.bar(xp, s_nm, 0.60, bottom=s_pk + s_pd, color="#7570b3", label="Neural model (M0–M5)")
    ax.bar(xp, s_ob, 0.60, bottom=s_pk + s_pd + s_nm, color="#999999", label="Obs. (σ=0.85 dB assumed)")
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Illustrative share (%)")
    ax.set_ylim(0, 130)
    ax.set_title("C. Illustrative 4-Way Spreads (I=Interp., E=Extrap.)")
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.6)

    # Panel D: P1..P6 median suppression & LOC reach fraction (preserving failed P1!)
    ax = axes[1, 1]
    sups = [dosing[k]["med_suppression_dB"] for k in pkeys]
    locs = [dosing[k]["pd_loc_reach_frac"] for k in pkeys]
    cols = ["#d95f02" if dosing[k]["domain_tag"] == "EXTRAPOLATION" else "#1b9e77" for k in pkeys]
    ax.bar(xp, sups, 0.56, color=cols)
    for i, (sv, lv) in enumerate(zip(sups, locs)):
        ax.text(i, sv - 0.5, f"LOC\n{int(round(lv*40))}/40", ha="center", va="top", fontsize=6.8, color="#222222")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xp)
    ax.set_xticklabels([k.split("_")[0] for k in pkeys])
    ax.set_ylabel("Median peak suppression (dB)")
    ax.set_ylim(-20.5, 1.5)
    ax.set_title("D. P1–P6 Suppression (P1 Cond. on k_e0=0.05)")

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v4: Session Identifiability, 4-Way Dosing & Extrapolation Map", fontsize=10.8, fontweight="bold")
    out = RES_DIR / "fig13_v4_identifiability_4way_dosing_and_extrapolation.png"
    fig.savefig(out)
    shutil.copy2(out, PAPER_FIG_DIR / out.name)
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig12()
    build_fig13()
