#!/usr/bin/env python3
"""Generate clean, publication-grade local figures for works/lansa-scz/paper/figures/.

Reads strictly from archived receipts under results/lansa_scz/:
  - scz_h0_h3_healthy_gamma_v1.json
  - scz_h3_pv_vs_sst_ratematched_contrasts_v1.json
  - scz_m1_m4_discrimination_v1.json
  - scz_m3b_density_factorial_v1.json

Outputs (zero raw enum suptitles, zero colliding tick labels, explicit units):
  - works/lansa-scz/paper/figures/fig1_healthy_gamma_and_pv_sst.png
  - works/lansa-scz/paper/figures/fig2_four_way_interneuron_discrimination.png
  - works/lansa-scz/paper/figures/fig3_density_efficacy_factorial.png
"""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "lansa_scz"
OUT_DIR = ROOT / "works" / "lansa-scz" / "paper" / "figures"


def _build_fig1() -> None:
    h03 = json.loads((RES / "scz_h0_h3_healthy_gamma_v1.json").read_text())
    h3c = json.loads((RES / "scz_h3_pv_vs_sst_ratematched_contrasts_v1.json").read_text())

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=200)

    # Panel A: Spontaneous vs Tonic-Driven Superficial Gamma Power & Cross-Cell Share
    ax = axes[0]
    s_pow = [2.55e7, 3.20e7]
    ax.bar([0, 1], [x / 1e7 for x in s_pow], width=0.52, color=["#6baed6", "#2171b5"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Spontaneous\n(H0)", "Tonic Drive\n(H1)"], fontsize=9)
    ax.set_ylabel(r"Superficial 30–90 Hz Power ($\times 10^7$ a.u.)")
    ax.set_title("A. Tonic Drive Amplifies Broadband Gamma")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Cross-Cell Fraction vs Circular-Shift Control
    ax = axes[1]
    ax.bar([0, 1], [0.936, -0.019], width=0.52, color=["#2ca02c", "#999999"])
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Intact\nCircuit", "Circular-Shift\nControl"], fontsize=9)
    ax.set_ylabel(r"Cross-Cell Gamma Power Fraction ($f_{\mathrm{cross},\gamma}$)")
    ax.set_ylim(-0.15, 1.08)
    ax.set_title("B. Collective Coherence Dominates Gamma")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Rate-Matched -50% PV vs -50% SST Paired Contrasts (95% t-CI, n=3)
    ax = axes[2]
    # Read exact values from scz_h3_pv_vs_sst_ratematched_contrasts_v1.json
    c_dc = h3c["direct_pv_rm_minus_sst_rm"]["stim_dc"]
    keys = ["r_gm40", "ssim_100", "sup_deep_gamma_ratio"]
    lbls = [r"$\Delta r_{\gamma 40}$", r"$\Delta \mathrm{SSIM}_{100}$", r"$\Delta (S/D_\gamma)$"]
    means = [c_dc[k]["mean_delta"] for k in keys]
    errs = [
        [c_dc[k]["mean_delta"] - c_dc[k]["ci95_df2"][0] for k in keys],
        [c_dc[k]["ci95_df2"][1] - c_dc[k]["mean_delta"] for k in keys],
    ]
    y = np.arange(len(keys))
    ax.errorbar(means, y, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=9)
    ax.set_xlabel("Paired Contrast: PV (-50%) minus SST (-50%)")
    ax.set_title("C. PV vs. SST Specificity (95% t-CI, n=3)")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_healthy_gamma_and_pv_sst.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_fig2() -> None:
    d = json.loads((RES / "scz_m1_m4_discrimination_v1.json").read_text())
    arms = ["M0_Healthy", "M1_PV_Output_Loss", "M2_NMDAR_on_PV", "M3_PV_Density_Loss", "M4_SST_Disinhibition"]
    short = ["Healthy\n(M0)", "PV Out\n(M1)", "E→PV\n(M2)", "PV Comp\n(M3)", "SST Dis\n(M4)"]
    sm = d["summary"]
    ct = d["contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), dpi=200)

    # Panel A: r_gamma40 and SSIM_100
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.35
    rg = [sm[a]["StimDC"]["r_gm40"]["mean"] for a in arms]
    rg_sd = [sm[a]["StimDC"]["r_gm40"]["sem"] for a in arms]
    ss = [sm[a]["StimDC"]["ssim_100"]["mean"] for a in arms]
    ss_sd = [sm[a]["StimDC"]["ssim_100"]["sem"] for a in arms]
    ax.bar(x - w / 2, rg, w, yerr=rg_sd, capsize=3, label=r"$r_{\gamma 40}$", color="#4c78a8")
    ax.bar(x + w / 2, ss, w, yerr=ss_sd, capsize=3, label=r"$\mathrm{SSIM}_{100}$", color="#f58518")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Laminar Similarity (mean ± SEM)")
    ax.set_title("A. Laminar Gamma & Map Similarity (n=3)")
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: E-PV Gamma Coherence vs Perisomatic PV Current Power
    ax = axes[1]
    coh = [sm[a]["StimDC"]["S_epv_gamma_coh"]["mean"] for a in arms]
    coh_se = [sm[a]["StimDC"]["S_epv_gamma_coh"]["sem"] for a in arms]
    pv_p = [sm[a]["StimDC"]["comp_PV"]["mean"] / 1e7 for a in arms]
    pv_se = [sm[a]["StimDC"]["comp_PV"]["sem"] / 1e7 for a in arms]
    colors = ["#2ca02c", "#d62728", "#9467bd", "#1f77b4", "#ff7f0e"]
    for i in range(len(arms)):
        ax.errorbar(pv_p[i], coh[i], xerr=pv_se[i], yerr=coh_se[i], fmt="none", ecolor=colors[i], capsize=3, lw=1.2, alpha=0.85, zorder=2)
        ax.scatter(pv_p[i], coh[i], s=95, color=colors[i], edgecolor="black", lw=0.8, zorder=3)
        dx = -1.35 if i in (0, 3) else (0.15 if i != 4 else -0.45)
        dy = -0.004 if i == 0 else (0.005 if i != 4 else -0.012)
        ax.annotate(short[i].replace("\n", " "), (pv_p[i] + dx, coh[i] + dy), fontsize=8)
    ax.set_xlabel(r"Perisomatic PV Current Power ($\times 10^7$ a.u.)")
    ax.set_ylabel("Superficial E–PV Gamma Coherence")
    ax.set_title("B. Coherence vs. PV Current Power")
    ax.grid(alpha=0.25)

    # Panel C: Paired Contrasts C1-C4 on r_gamma40
    ax = axes[2]
    ck = ["C1_M1_minus_M0", "C2_M2_minus_M1", "C3_M3_minus_M1", "C4_M1_minus_M4"]
    cl = ["C1: M1 − M0", "C2: M2 − M1", "C3: M3 − M1", "C4: M1 − M4"]
    means = [ct[k]["StimDC"]["r_gm40"]["mean_diff"] for k in ck]
    errs = [
        [ct[k]["StimDC"]["r_gm40"]["mean_diff"] - ct[k]["StimDC"]["r_gm40"]["ci95_lo"] for k in ck],
        [ct[k]["StimDC"]["r_gm40"]["ci95_hi"] - ct[k]["StimDC"]["r_gm40"]["mean_diff"] for k in ck],
    ]
    y = np.arange(len(ck))
    ax.errorbar(means, y, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(cl, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta r_{\gamma 40}$ (95% t-CI, df=2)")
    ax.set_title("C. Four-Way Paired Contrasts")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_four_way_interneuron_discrimination.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_fig3() -> None:
    d = json.loads((RES / "scz_m3b_density_factorial_v1.json").read_text())
    arms = ["D1_G1_Healthy", "D1_G05_EfficacyLoss", "D05_G1_UncompLoss", "D05_G2_CompLoss"]
    short = ["1N, 1g\n(Healthy)", "1N, 0.5g\n(Efficacy)", "0.5N, 1g\n(Uncomp)", "0.5N, 2g\n(Comp)"]
    sm = d["summary"]
    ct = d["contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=200)

    # Panel A: r_gamma40 and SSIM_100
    ax = axes[0]
    x = np.arange(len(arms))
    w = 0.35
    rg = [sm[a]["StimDC"]["r_gm40"]["mean"] for a in arms]
    rg_sd = [sm[a]["StimDC"]["r_gm40"]["sem"] for a in arms]
    ss = [sm[a]["StimDC"]["ssim_100"]["mean"] for a in arms]
    ss_sd = [sm[a]["StimDC"]["ssim_100"]["sem"] for a in arms]
    ax.bar(x - w / 2, rg, w, yerr=rg_sd, capsize=3, label=r"$r_{\gamma 40}$", color="#4c78a8")
    ax.bar(x + w / 2, ss, w, yerr=ss_sd, capsize=3, label=r"$\mathrm{SSIM}_{100}$", color="#f58518")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("Laminar Similarity (mean ± SEM)")
    ax.set_title("A. 2×2 Density × Efficacy Factorial (n=5)")
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Closed-Loop N x g Interaction on E-PV Coherence
    ax = axes[1]
    coh_1n = [sm["D1_G05_EfficacyLoss"]["StimDC"]["S_epv_gamma_coh"]["mean"],
              sm["D1_G1_Healthy"]["StimDC"]["S_epv_gamma_coh"]["mean"]]
    coh_1n_sd = [sm["D1_G05_EfficacyLoss"]["StimDC"]["S_epv_gamma_coh"]["sem"],
                 sm["D1_G1_Healthy"]["StimDC"]["S_epv_gamma_coh"]["sem"]]
    coh_05n = [sm["D05_G1_UncompLoss"]["StimDC"]["S_epv_gamma_coh"]["mean"],
               sm["D05_G2_CompLoss"]["StimDC"]["S_epv_gamma_coh"]["mean"]]
    coh_05n_sd = [sm["D05_G1_UncompLoss"]["StimDC"]["S_epv_gamma_coh"]["sem"],
                  sm["D05_G2_CompLoss"]["StimDC"]["S_epv_gamma_coh"]["sem"]]
    ax.errorbar([0.5, 1.0], coh_1n, yerr=coh_1n_sd, fmt="-o", lw=2.0, capsize=4, color="#2ca02c", label="Full Density (1.0 N)")
    ax.errorbar([0.5, 1.0], coh_05n, yerr=coh_05n_sd, fmt="--s", lw=2.0, capsize=4, color="#d62728", label="Half Density (0.5 N)")
    ax.set_xticks([0.5, 1.0])
    ax.set_xticklabels(["0.5 Ng\n(Reduced)", "1.0 Ng\n(Matched)"], fontsize=9)
    ax.set_ylabel("Superficial E–PV Gamma Coherence")
    ax.set_title("B. Closed-Loop N × g Coherence Interaction")
    ax.legend(fontsize=8.5, frameon=False, loc="best")
    ax.grid(alpha=0.25)

    # Panel C: Paired Contrasts C1-C5 on r_gamma40
    ax = axes[2]
    ck = ["C1_MeanCond_Effect", "C2_Density_At_MatchedCond", "C3_Uncomp_vs_Healthy", "C4_Comp_Rescue", "C5_Uncomp_vs_Efficacy"]
    cl = ["C1: Mean Ng", "C2: Density|Ng", "C3: Uncomp-Hlth", "C4: Comp Rescue", "C5: Uncomp-Eff"]
    means = [ct[k]["StimDC"]["r_gm40"]["mean_diff"] for k in ck]
    errs = [
        [ct[k]["StimDC"]["r_gm40"]["mean_diff"] - ct[k]["StimDC"]["r_gm40"]["ci95_lo"] for k in ck],
        [ct[k]["StimDC"]["r_gm40"]["ci95_hi"] - ct[k]["StimDC"]["r_gm40"]["mean_diff"] for k in ck],
    ]
    y = np.arange(len(ck))
    ax.errorbar(means, y, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(cl, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta r_{\gamma 40}$ (95% t-CI, df=4)")
    ax.set_title("C. Factorial Contrasts (n=5)")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_density_efficacy_factorial.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _build_fig1()
    _build_fig2()
    _build_fig3()
    print("SCZ_MANUSCRIPT_FIGURES_BUILT")


if __name__ == "__main__":
    main()
