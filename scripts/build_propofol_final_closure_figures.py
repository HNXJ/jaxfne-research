#!/usr/bin/env python3
"""Build Figure 6 for SCI-PROPOFOL-MULTISCALE final closure.

2x2 panel figure:
  (A) 5-seed closed-loop vs open-loop vs phase-shuffled / IAAFT / matched-DC PAC MI (mean +/- SD)
  (B) Population-size sensitivity (N_TC = N_RE in {10, 20, 50}, n=5 seeds)
  (C) EEG observation audit: exact dipole-scale vs depth/orientation/conductivity decomposition
  (D) OED Block 6A: plug-in CRN F_cov vs split-half unbiased F_cov vs CRN sign-flip null (1/R)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROP_PATH = REPO_ROOT / "results" / "propofol" / "propofol_final_closure_controls_v1.json"
OED_PATH = REPO_ROOT / "results" / "biophysics" / "biophys_block6_crn_wishart_convergence_v1.json"
OUT_PNG = REPO_ROOT / "results" / "propofol" / "figures" / "fig6_closed_loop_pac_popsize_eeg_audit.png"


def main() -> None:
    pd = json.loads(PROP_PATH.read_text())
    od = json.loads(OED_PATH.read_text())

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.32, top=0.90, bottom=0.09, left=0.07, right=0.92)
    fig.suptitle(
        "Propofol Final Closure Controls & OED Covariance Convergence (Exploratory, Non-Clinical)",
        fontsize=12.5,
        fontweight="bold",
    )

    # Panel A: 5-seed PAC MI across arms (nominal gain=0.06)
    ax = axes[0, 0]
    cl = pd["part_a1_a2_closed_loop_gain_0p06"]["arms"]
    arm_order = [
        ("M5_true_closed_loop", "M5\nClosed"),
        ("M4_open_loop_biophys_tc", "M4\nOpen TC"),
        ("M4_phase_shuffled_tc", "M4\nPhase Shuf"),
        ("M4_spectrum_matched_iaaft", "M4\nIAAFT"),
        ("M4_matched_dc", "M4\nMatch DC"),
        ("M2_nmm_only", "M2\nNMM Only"),
    ]
    labels = [lbl for _, lbl in arm_order]
    means = [cl[k]["tort_pac_mi"]["mean"] for k, _ in arm_order]
    sds = [cl[k]["tort_pac_mi"]["sd"] for k, _ in arm_order]
    xs = np.arange(len(arm_order))
    colors = ["#1f5a8a", "#3d85b8", "#d97706", "#e09f3e", "#6b7280", "#9ca3af"]
    ax.bar(xs, means, yerr=sds, capsize=4, color=colors, edgecolor="#1f2937", linewidth=0.7)
    for i, (k, _) in enumerate(arm_order):
        vals = cl[k]["tort_pac_mi"]["values"]
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), vals, s=14, color="#111827", zorder=5, alpha=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Cortical Tort PAC MI (0.5–4 vs 8–14 Hz)")
    ax.set_title("A. Closed-Loop vs Surrogate Controls (n=5 seeds, gain=0.06)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Population-size sensitivity (N=10, 20, 50)
    ax = axes[0, 1]
    ps = pd["part_a3_population_size_sensitivity"]
    ns = [10, 20, 50]
    pac_m = [ps[f"N_{n}"]["cort_tort_pac_mi"]["mean"] for n in ns]
    pac_s = [ps[f"N_{n}"]["cort_tort_pac_mi"]["sd"] for n in ns]
    coh_m = [ps[f"N_{n}"]["cort_alpha_coherence"]["mean"] for n in ns]
    coh_s = [ps[f"N_{n}"]["cort_alpha_coherence"]["sd"] for n in ns]
    ax.errorbar(ns, pac_m, yerr=pac_s, marker="o", capsize=4, color="#1f5a8a", lw=1.8, label="Cortical PAC MI")
    ax.set_xlabel("Population size ($N_{TC} = N_{RE}$)")
    ax.set_ylabel("Cortical Tort PAC MI", color="#1f5a8a")
    ax.tick_params(axis="y", labelcolor="#1f5a8a")
    ax.set_xticks(ns)
    ax2 = ax.twinx()
    ax2.errorbar(ns, coh_m, yerr=coh_s, marker="s", linestyle="--", capsize=4, color="#b45309", lw=1.8, label="Alpha Coherence")
    ax2.set_ylabel("Mean Pairwise Alpha Coherence", color="#b45309")
    ax2.tick_params(axis="y", labelcolor="#b45309")
    ax.set_title("B. Closed-Loop Population-Size Sensitivity (n=5 seeds)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)

    # Panel C: EEG power ratio factorization (log10)
    ax = axes[1, 0]
    eeg = pd["part_a4_eeg_observation_audit"]
    fac = eeg["exact_power_ratio_factorization"]
    ds = eeg["depth_sweep_matched_1nAm"]
    c_labels = [
        "Raw Proxy /\n10-cell TC",
        "Dipole Scale\nMismatch",
        "Depth Gain\n(7 vs 2 cm)",
        "Radial vs Tang\n(z=7 cm)",
    ]
    z7_rad = eeg["orientation_sweep_matched_1nAm"]["z_0.07m_radial"]["rms_V_per_nAm"]
    z7_tan = eeg["orientation_sweep_matched_1nAm"]["z_0.07m_tangential"]["rms_V_per_nAm"]
    c_vals = [
        np.log10(max(eeg["baseline_uncalibrated"]["raw_proxy_to_physical_alpha_power_ratio"], 1e-12)),
        np.log10(max(fac["dipole_moment_power_ratio"], 1e-12)),
        np.log10(max(fac["leadfield_depth_power_ratio_0p07_over_0p02"], 1e-12)),
        np.log10(max((z7_rad / max(z7_tan, 1e-300)) ** 2, 1e-12)),
    ]
    xc = np.arange(len(c_labels))
    ax.bar(xc, c_vals, color=["#374151", "#991b1b", "#2563eb", "#0f766e"], edgecolor="#111827", linewidth=0.7)
    for i, v in enumerate(c_vals):
        ax.text(i, v + (0.25 if v >= 0 else -0.6), f"$10^{{{v:.2f}}}$", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5)
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=8.5)
    ax.set_ylabel("Power Ratio ($\\log_{10}$)")
    ax.set_ylim(min(min(c_vals) - 1.2, -0.8), max(c_vals) + 1.5)
    ax.set_title("C. EEG Proxy-to-Physical Alpha Power Factorization", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: OED Block 6A CRN Wishart convergence (sigma_OU = 30 pA, fixed_0.15)
    ax = axes[1, 1]
    s30 = od["results_by_sigma_OU"]["sigma_30.0_pA"]["estimators"]["fixed_0.15"]["by_R"]
    r_vals = od["r_grid"]
    plug_tr = [s30[f"R_{r}"]["isotropic_obs"]["cov_plugin_trace"] for r in r_vals]
    unb_tr = [s30[f"R_{r}"]["isotropic_obs"]["cov_unbiased_trace"] for r in r_vals]
    null_plug = [s30[f"R_{r}"]["crn_sign_flip_null_isotropic"]["null_plugin_trace_mean"] for r in r_vals]
    null_unb_q95 = [s30[f"R_{r}"]["crn_sign_flip_null_isotropic"]["null_unbiased_trace_q95"] for r in r_vals]

    ax.plot(r_vals, plug_tr, "o-", color="#b91c1c", lw=1.8, label="Plug-in CRN $\\mathrm{tr}(F_{\\mathrm{cov}})$")
    ax.plot(r_vals, unb_tr, "s-", color="#1d4ed8", lw=1.8, label="Split-half unbiased $\\mathrm{tr}(F_{\\mathrm{cov}})$")
    ax.plot(r_vals, null_plug, "^--", color="#6b7280", lw=1.5, label="CRN sign-flip null (plug-in)")
    ax.plot(r_vals, null_unb_q95, "v:", color="#0f766e", lw=1.5, label="CRN sign-flip null q95 (unbiased)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(18.0, 5000.0)
    ax.set_xticks(r_vals)
    ax.set_xticklabels([str(r) for r in r_vals])
    ax.set_xlabel("Ensemble size $R$ (per pool, $m=20$ features)")
    ax.set_ylabel("Covariance Fisher Trace (log)")
    ax.set_title("D. OED Block 6A CRN Wishart Bias ($\\sigma_{OU}=30$ pA, fixed 0.15)", fontsize=10, fontweight="bold")
    ax.legend(loc="best", fontsize=7.5)
    ax.grid(alpha=0.3)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"WROTE {OUT_PNG}")


if __name__ == "__main__":
    main()
