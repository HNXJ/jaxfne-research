#!/usr/bin/env python3
"""Generate LANSA v2.12 figures (fig12 & figS32) from results/lansa_divergence/mode_selective_and_ephaptic_sweep_v1.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results/lansa_divergence/mode_selective_and_ephaptic_sweep_v1.json"
OUT_MAIN = ROOT / "paper/_archive/jomission_lansa_v2_12/figures/fig12_mode_selective_and_ephaptic_sweep.png"
OUT_SUPP = ROOT / "paper/_archive/jomission_lansa_v2_12/supplement_figures/figS32_mode_geometry_and_ephaptic_reopt.png"


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    p1 = d["part1_mode_selective_sweep_MS0_to_MS4"]
    p2 = d["part2_ephaptic_sweep"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "legend.fontsize": 7.0,
        "figure.dpi": 220,
    })

    conds = [
        ("MS0_baseline", "MS0"),
        ("MS1_laminar_selective_rec", "MS1"),
        ("MS2_pop_specific_kinetics", "MS2"),
        ("MS3_structured_adaptation", "MS3"),
        ("MS4_combined_mode_selective", "MS4"),
    ]
    x = np.arange(len(conds))
    labels = [lbl for _, lbl in conds]

    # --- Main Figure 12 ---
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9), constrained_layout=True)

    # Panel A: V1_r_ab & V1_r_gm40 across MS0..MS4
    ax = axes[0]
    rab_m = [p1[k]["V1_r_ab"]["mean"] for k, _ in conds]
    rab_s = [p1[k]["V1_r_ab"]["sd"] for k, _ in conds]
    rgm_m = [p1[k]["V1_r_gm40"]["mean"] for k, _ in conds]
    rgm_s = [p1[k]["V1_r_gm40"]["sd"] for k, _ in conds]
    w = 0.34
    ax.bar(x - w / 2, rab_m, w, yerr=rab_s, capsize=3, color="#1f77b4", label=r"$r_{\alpha\beta}$ (V1 LFP)")
    ax.bar(x + w / 2, rgm_m, w, yerr=rgm_s, capsize=3, color="#ff7f0e", label=r"$r_\gamma$ (V1 LFP)")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Empirical SL correlation")
    ax.set_ylim(-0.4, 0.8)
    ax.set_title(r"A. Mode-selective AdEx sweep ($N=1{,}200$, $n=2$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Mode geometry D/S in alpha/beta & S/D in gamma
    ax = axes[1]
    ds_ab = [max(p1[k]["u1_D_over_S_loading_ab"]["mean"], 1e-3) for k, _ in conds]
    sd_gm = [max(p1[k]["u1_S_over_D_loading_gm40"]["mean"], 1e-3) for k, _ in conds]
    ax.bar(x - w / 2, ds_ab, w, color="#2ca02c", label=r"$u_1$ D/S loading ($\alpha/\beta$)")
    ax.bar(x + w / 2, sd_gm, w, color="#9467bd", label=r"$u_1$ S/D loading ($\gamma$)")
    ax.axhline(1.0, color="gray", ls="--", lw=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.015, 32.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mode spatial loading ratio (log)")
    ax.set_title(r"B. Dominant-mode laminar loading ($u_1$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: 5-point ephaptic sweep (linear acute, linear reopt, AdEx MS4 acute)
    ax = axes[2]
    g = np.asarray(p2["g_eph_grid"], dtype=float)
    ac_ab = [r["V1_r_ab"] for r in p2["linear_acute_Gmax05"]]
    ac_gm = [r["V1_r_gm40"] for r in p2["linear_acute_Gmax05"]]
    ro_ab = [r["V1_r_ab"] for r in p2["linear_reoptimized_Gmax05"]]
    ad_ab = [r["V1_r_ab"] for r in p2["spiking_AdEx_MS4_acute_seed0"]]
    ad_gm = [r["V1_r_gm40"] for r in p2["spiking_AdEx_MS4_acute_seed0"]]
    ax.plot(g, ac_ab, "o-", color="#1f77b4", lw=1.6, label=r"Lin. acute $r_{\alpha\beta}$")
    ax.plot(g, ac_gm, "o--", color="#1f77b4", lw=1.4, label=r"Lin. acute $r_\gamma$")
    ax.plot(g, ro_ab, "s-", color="#2ca02c", lw=1.6, label=r"Lin. reopt $r_{\alpha\beta}$")
    ax.plot(g, ad_ab, "^-", color="#d62728", lw=1.6, label=r"AdEx MS4 $r_{\alpha\beta}$")
    ax.plot(g, ad_gm, "^--", color="#d62728", lw=1.4, label=r"AdEx MS4 $r_\gamma$")
    ax.axhline(0.0, color="black", lw=0.7)
    ax.set_xlabel(r"Ephaptic coupling $g_{\mathrm{eph}}$ / $\alpha_{\mathrm{eph}}$")
    ax.set_ylabel("Empirical SL correlation")
    ax.set_ylim(-0.35, 1.15)
    ax.set_title(r"C. 5-point ephaptic sweep ($G_{\max}=0.5$ & AdEx MS4)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=6.4, ncol=2)

    OUT_MAIN.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_MAIN, dpi=220)
    plt.close(fig)

    # --- Supplement Figure S32 ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)

    ax = axes2[0]
    sv_m = [p1[k]["linear_L_analysis"]["min_sigma_min_I_minus_L"] for k, _ in conds]
    res_ab = [p1[k]["linear_L_analysis"]["peak_resolvent_ab"] for k, _ in conds]
    ax2 = ax.twinx()
    ax.bar(x - 0.18, sv_m, 0.34, color="#1f77b4", label=r"Unstructured $\min_\omega \sigma_{\min}(I-L)$")
    ax2.plot(x + 0.18, res_ab, "o-", color="#d62728", lw=1.8, label=r"Peak $\alpha/\beta$ resolvent")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Unstructured SV margin (not Nyquist cert.)", color="#1f77b4")
    ax2.set_ylabel(r"Peak $\alpha/\beta$ resolvent gain", color="#d62728")
    ax.set_title(r"A. Unstructured SV margin vs. $\alpha/\beta$ resolvent")
    ax.grid(True, axis="y", alpha=0.25)

    ax = axes2[1]
    eig_ac = [r["max_re_eig_dc"] for r in p2["linear_acute_Gmax05"]]
    eig_ro = [r["max_re_eig_dc"] for r in p2["linear_reoptimized_Gmax05"]]
    ax.plot(g, eig_ac, "o-", color="#1f77b4", lw=1.6, label=r"Acute $G_{\max}=0.5$")
    ax.plot(g, eig_ro, "s--", color="#2ca02c", lw=1.6, label=r"Reoptimized $G_{\max}=0.5$")
    ax.axhline(0.0, color="red", ls=":", lw=1.0, label="Stability boundary (0)")
    eig_10x = p2["linear_acute_10x_sensitivity"]["max_re_eig_dc"]
    ax.set_xlabel(r"Ephaptic coupling $g_{\mathrm{eph}}$")
    ax.set_ylabel(r"$\max \mathrm{Re}(\lambda_{\mathrm{DC}})$ ($\mathrm{s}^{-1}$)")
    ax.set_title(f"B. Linear stability under ephaptic feedback (10x: {eig_10x:+.1f} s$^{{-1}}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True, framealpha=0.9)

    OUT_SUPP.parent.mkdir(parents=True, exist_ok=True)
    fig2.savefig(OUT_SUPP, dpi=220)
    plt.close(fig2)
    print(f"Saved {OUT_MAIN} and {OUT_SUPP}", flush=True)


if __name__ == "__main__":
    main()
