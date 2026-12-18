#!/usr/bin/env python3
"""Generate clean journal-grade Figures 10 & 11 for paper/jomission_lansa_v6/figures/.

Reads strictly from archived receipts:
  - results/lansa_divergence/lansa_p17b_phase_dipole_n5_v1.json
  - results/lansa_divergence/lansa_p17c_causal_ablation_v1.json

Eliminates raw code tokens (rec 2, S_PV-S_SST, R0, [NULL_OR_INCONCLUSIVE]) and adds
per-seed dots + SEM error bars to Fig. 10C and Fig. 11B.
"""
from __future__ import annotations

import json
import math
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "lansa_divergence"
OUT = ROOT / "paper" / "jomission_lansa_v6" / "figures"


def _build_fig10() -> None:
    d = json.loads((RES / "lansa_p17b_phase_dipole_n5_v1.json").read_text())
    r0 = d["summary"]["R0_Baseline"]
    geoms = ("LSA_Pia", "LSA_Unipolar", "Point_Pia")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=200)

    # Panel A: Geometry invariance (95% t-CI)
    ax = axes[0]
    x = np.arange(len(geoms))
    w = 0.34
    th_m = [r0["geometries"][g]["theta"]["pv_sst_pair_frac"]["mean"] for g in geoms]
    th_e = [r0["geometries"][g]["theta"]["pv_sst_pair_frac"]["ci95_hi"] - m for g, m in zip(geoms, th_m)]
    ab_m = [r0["geometries"][g]["ab"]["pv_sst_pair_frac"]["mean"] for g in geoms]
    ab_e = [r0["geometries"][g]["ab"]["pv_sst_pair_frac"]["ci95_hi"] - m for g, m in zip(geoms, ab_m)]
    ax.bar(x - w / 2, th_m, w, yerr=th_e, capsize=4, label=r"Superficial $\theta$ (4–8 Hz)", color="#4c78a8")
    ax.bar(x + w / 2, ab_m, w, yerr=ab_e, capsize=4, label=r"Superficial $\alpha/\beta$ (10–30 Hz)", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(["LSA\n(Pia ref.)", "LSA\n(Unipolar)", "Point\n(Pia ref.)"], fontsize=9)
    ax.set_ylabel("PV–SST cross-power fraction (95% t-CI)")
    ax.set_title("A. Observation-Geometry Invariance (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: SST vs VIP separation
    ax = axes[1]
    bands_b = ("theta", "ab", "high_beta")
    xb = np.arange(len(bands_b))
    sst_sh = [r0["sst_vip_budget"][b]["rec_sst_power_share"]["mean"] for b in bands_b]
    vip_sh = [r0["sst_vip_budget"][b]["rec_vip_power_share"]["mean"] for b in bands_b]
    ax.bar(xb, sst_sh, 0.5, label=r"$\mathrm{GABA}_{\mathrm{SST}}$ ($\tau=15$ ms)", color="#54a24b")
    ax.bar(xb, vip_sh, 0.5, bottom=sst_sh, label=r"$\mathrm{GABA}_{\mathrm{VIP}}$ ($\tau=8$ ms)", color="#f58518")
    ax.set_xticks(xb)
    ax.set_xticklabels([r"$\theta$" + "\n(4–8 Hz)", r"$\alpha/\beta$" + "\n(10–30 Hz)", r"High $\beta$" + "\n(22–30 Hz)"], fontsize=9)
    ax.set_ylabel("Share of apical inhibitory power onto L2/3 E")
    ax.set_ylim(0.0, 1.15)
    ax.set_title("B. SST vs. VIP Separation (n=5)")
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Spiking vs Current PV-SST Phase with SEM + per-seed dots
    ax = axes[2]
    w3 = 0.30
    spk_m = [r0["sst_vip_budget"][b]["spk_cos_PV_SST"]["mean"] for b in bands_b]
    spk_se = [r0["sst_vip_budget"][b]["spk_cos_PV_SST"]["sd"] / math.sqrt(5) for b in bands_b]
    rec_m = [r0["sst_vip_budget"][b]["rec_cos_PV_SST"]["mean"] for b in bands_b]
    rec_se = [r0["sst_vip_budget"][b]["rec_cos_PV_SST"]["sd"] / math.sqrt(5) for b in bands_b]
    ax.bar(xb - w3 / 2, spk_m, w3, yerr=spk_se, capsize=3, label=r"Spiking PV–SST $\cos\phi$", color="#4c78a8", alpha=0.85)
    ax.bar(xb + w3 / 2, rec_m, w3, yerr=rec_se, capsize=3, label=r"Current $I_{\mathrm{PV}}$–$I_{\mathrm{SST}}$ $\cos\phi$", color="#e45756", alpha=0.85)
    for bi, b in enumerate(bands_b):
        sv = r0["sst_vip_budget"][b]["spk_cos_PV_SST"]["values"]
        rv = r0["sst_vip_budget"][b]["rec_cos_PV_SST"]["values"]
        ax.scatter(np.full(len(sv), bi - w3 / 2), sv, s=16, color="#111111", zorder=4, alpha=0.7)
        ax.scatter(np.full(len(rv), bi + w3 / 2), rv, s=16, color="#111111", zorder=4, alpha=0.7)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([r"$\theta$" + "\n(4–8 Hz)", r"$\alpha/\beta$" + "\n(10–30 Hz)", r"High $\beta$" + "\n(22–30 Hz)"], fontsize=9)
    ax.set_ylabel(r"Phase cosine $\cos\phi$ (mean ± SEM)")
    ax.set_title("C. Spiking vs. Current PV–SST Phase (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT / "fig10_v6_p17b_phase_dipole_n5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_fig11() -> None:
    d = json.loads((RES / "lansa_p17c_causal_ablation_v1.json").read_text())
    arms = ("I0_Baseline", "I1_Uniform_PV_SST_Kinetics", "I2_No_SST_PV_Mutual", "I3_No_VIP_Disinhib")
    short = ["Baseline", "Uniform\nKinetics", "No PV↔SST\nMutual Inh.", "No VIP\nDisinhib."]
    sm = d["arm_summary"]
    ct = d["contrasts"]
    x = np.arange(len(arms))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=200)

    # Panel A: PV-SST cross-power fraction
    ax = axes[0]
    th_m = [sm[a]["pv_sst_pair_frac_theta"]["mean"] for a in arms]
    th_se = [sm[a]["pv_sst_pair_frac_theta"]["sd"] / math.sqrt(5) for a in arms]
    ab_m = [sm[a]["pv_sst_pair_frac_ab"]["mean"] for a in arms]
    ab_se = [sm[a]["pv_sst_pair_frac_ab"]["sd"] / math.sqrt(5) for a in arms]
    ax.bar(x - w / 2, th_m, w, yerr=th_se, capsize=3, label=r"$\theta$ (4–8 Hz)", color="#4c78a8")
    ax.bar(x + w / 2, ab_m, w, yerr=ab_se, capsize=3, label=r"$\alpha/\beta$ (10–30 Hz)", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("PV–SST cross-power fraction (mean ± SEM)")
    ax.set_title("A. Causal Ablation on PV–SST Interference (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Spiking PV-SST phase cosine with SEM + per-seed dots
    ax = axes[1]
    s_th = [sm[a]["spk_cos_PV_SST_theta"]["mean"] for a in arms]
    s_th_se = [sm[a]["spk_cos_PV_SST_theta"]["sd"] / math.sqrt(5) for a in arms]
    s_hb = [sm[a]["spk_cos_PV_SST_high_beta"]["mean"] for a in arms]
    s_hb_se = [sm[a]["spk_cos_PV_SST_high_beta"]["sd"] / math.sqrt(5) for a in arms]
    ax.bar(x - w / 2, s_th, w, yerr=s_th_se, capsize=3, label=r"Spiking $\cos\phi$ ($\theta$)", color="#4c78a8", alpha=0.85)
    ax.bar(x + w / 2, s_hb, w, yerr=s_hb_se, capsize=3, label=r"Spiking $\cos\phi$ (high $\beta$)", color="#f58518", alpha=0.85)
    for ai, a in enumerate(arms):
        vt = sm[a]["spk_cos_PV_SST_theta"]["values"]
        vh = sm[a]["spk_cos_PV_SST_high_beta"]["values"]
        ax.scatter(np.full(len(vt), ai - w / 2), vt, s=16, color="#111111", zorder=4, alpha=0.7)
        ax.scatter(np.full(len(vh), ai + w / 2), vh, s=16, color="#111111", zorder=4, alpha=0.7)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel(r"Spiking PV–SST $\cos\phi$ (mean ± SEM)")
    ax.set_title("B. Spiking PV–SST Coordination (n=5)")
    ax.legend(fontsize=8, loc="best", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Paired contrasts (clean journal title, no raw enum)
    ax = axes[2]
    ck = ["C1_Kin_vs_Base", "C2_NoMutInh_vs_Base", "C3_NoVIP_vs_Base", "C4_NoMutInh_vs_Kin"]
    cl = ["Uniform Kin.\n− Baseline", "No PV↔SST\n− Baseline", "No VIP\n− Baseline", "No PV↔SST\n− Uniform Kin."]
    means = [ct[k]["pv_sst_pair_frac_theta"]["mean"] for k in ck]
    errs = [
        [ct[k]["pv_sst_pair_frac_theta"]["mean"] - ct[k]["pv_sst_pair_frac_theta"]["ci95_lo"] for k in ck],
        [ct[k]["pv_sst_pair_frac_theta"]["ci95_hi"] - ct[k]["pv_sst_pair_frac_theta"]["mean"] for k in ck],
    ]
    yc = np.arange(len(ck))
    ax.errorbar(means, yc, xerr=errs, fmt="o", color="#222222", ecolor="#d62728", capsize=4, lw=1.6)
    ax.axvline(0.0, color="black", ls="--", lw=0.9)
    ax.set_yticks(yc)
    ax.set_yticklabels(cl, fontsize=8.5)
    ax.set_xlabel(r"Paired $\Delta$ PV–SST $\theta$ cross frac (95% t-CI, df=4)")
    ax.set_title("C. Paired Contrasts on Constructive $\\theta$")
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT / "fig11_v6_p17c_causal_ablation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _build_fig10()
    _build_fig11()
    print("LANSA_V6_FIGS_10_11_BUILT")


if __name__ == "__main__":
    main()
