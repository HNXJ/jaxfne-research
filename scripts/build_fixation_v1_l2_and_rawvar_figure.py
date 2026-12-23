#!/usr/bin/env python3
"""Build 4-panel Fixation v1 figure: lagged B_pred, L2@ep100 4-regime deficit, L0/L1 matched-trajectory & R_n*e_n decomposition."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAG_JSON = ROOT / "results/fixation_boat/stage1_lagged_reserve_audit_2025.json"
DEF_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_l2_deficit_and_rawvar.png"


def main() -> None:
    lag = json.loads(LAG_JSON.read_text(encoding="utf-8"))
    d = json.loads(DEF_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=220)

    # Panel A: Contemporaneous B_min vs Lagged B_pred_min, B_pred3_min, and denominator-free h_min
    ax = axes[0, 0]
    preds = ["B_contemp_min", "B_pred_min", "B_pred3_min", "h_min"]
    plabels = ["B_min\n(contemp.)", "B_pred\n(lag-1)", "B_pred3\n(3-ep RMS)", "h_min\n(geom. only)"]
    pc = lag["predictor_comparisons"]
    rho_clip = [abs(pc[p]["pooled"]["clip0"]["spearman_rho"]) for p in preds]
    rho_inst = [abs(pc[p]["pooled"]["next_instability"]["spearman_rho"]) for p in preds]
    rho_deg = [abs(pc[p]["pooled"]["probe_degradation"]["spearman_rho"]) for p in preds]
    x = np.arange(len(preds))
    w = 0.25
    b1 = ax.bar(x - w, rho_clip, w, color="#c0392b", label="|rho| Zero Clipping")
    b2 = ax.bar(x, rho_inst, w, color="#6c3483", label="|rho| Next Instability")
    b3 = ax.bar(x + w, rho_deg, w, color="#2980b9", label="|rho| Stability Drop")
    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(plabels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("|Spearman rho| (n=595, p_block <= 0.0085)")
    ax.set_title("A: Lagged & Denominator-Free Reserve Predictors")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: L2@ep100 4-Regime + Counterfactual Sustained Fixation & Acquisition
    ax = axes[0, 1]
    regs = d["part_a_l2_ep100_deficit"]["regimes"]
    r_keys = [
        "spiking_actual",
        "linear_ode",
        "nonlinear_det_ode",
        "cf_halfspace_symmetrized",
        "cf_gain_1p5x",
        "cf_gain_2p0x",
    ]
    r_labels = ["Spiking\nActual", "Linear\nODE", "NL Det.\nODE", "Half-Space\nSymm.", "Spiking\n1.5x Gain", "Spiking\n2.0x Gain"]
    acq_vals = [regs[k]["acquisition_rate"] for k in r_keys]
    sust_vals = [regs[k]["sustained_fixation_rate"] for k in r_keys]
    xr = np.arange(len(r_keys))
    wr = 0.36
    ba = ax.bar(xr - wr / 2, acq_vals, wr, color="#2471a3", label="Acquisition Rate")
    bs = ax.bar(xr + wr / 2, sust_vals, wr, color="#1e8449", label="Sustained Fixation Rate")
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.1, label="Task F Threshold (0.50)")
    for rect in bs:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xr)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Rate (20 starts, seed 2025)")
    ax.set_title("B: L2@ep100 Deficit (Noise-Limited, Not Basin/Asymmetry)")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: L0 vs L1 Matched-Trajectory Counterfactual & Multiplicative R_n*e_n Ratios
    ax = axes[1, 0]
    l0_o = d["part_b_l0_vs_l1_raw_variance"]["L0_strata"]["overall"]
    l1_o = d["part_b_l0_vs_l1_raw_variance"]["L1_strata"]["overall"]
    ratios = [
        1.0,  # Matched-trajectory operator invariance (0% direct change)
        l1_o["E_R_sq"] / l0_o["E_R_sq"],
        l1_o["E_ed_sq"] / l0_o["E_ed_sq"],
        l1_o["dependence_factor"] / l0_o["dependence_factor"],
        l1_o["E_dd_raw_sq"] / l0_o["E_dd_raw_sq"],
    ]
    clabels = ["Matched-Traj\nOperator", "Reward\nE[R^2]", "Eligibility\nE[||e_d||^2]", "Dependence\nFactor", "Total Raw\nE[||dd||^2]"]
    colors = ["#7f8c8d", "#d35400", "#2980b9", "#8e44ad", "#c0392b"]
    xc = np.arange(len(clabels))
    bc = ax.bar(xc, ratios, 0.56, color=colors)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 180.0)
    for rect, val in zip(bc, ratios):
        lbl = "1.00x\n(0% diff)" if val == 1.0 else f"{val:.2f}x"
        ax.text(rect.get_x() + rect.get_width() / 2.0, val * 1.18, lbl, ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(clabels)
    ax.set_ylabel("L1 / L0 Ratio (log scale)")
    ax.set_title("C: Matched-Traj Invariance & R_n * e_n Decomposition")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Stability-Regime Stratified E[||dd_raw||^2] & Kitagawa Split
    ax = axes[1, 1]
    l0_in = d["part_b_l0_vs_l1_raw_variance"]["L0_strata"]["stability_regime"]["in_S_alpha_lt_0"]["E_dd_raw_sq"] * 1e4
    l0_un = d["part_b_l0_vs_l1_raw_variance"]["L0_strata"]["stability_regime"]["unstable_alpha_ge_0"]["E_dd_raw_sq"] * 1e4
    l1_in = d["part_b_l0_vs_l1_raw_variance"]["L1_strata"]["stability_regime"]["in_S_alpha_lt_0"]["E_dd_raw_sq"] * 1e4
    l1_un = d["part_b_l0_vs_l1_raw_variance"]["L1_strata"]["stability_regime"]["unstable_alpha_ge_0"]["E_dd_raw_sq"] * 1e4
    kit = d["part_b_l0_vs_l1_raw_variance"]["kitagawa_occupancy_vs_within_regime"]
    xd = np.arange(2)
    wd = 0.34
    b_l0 = ax.bar(xd - wd / 2, [l0_in, l0_un], wd, color="#2e86c1", label="L0 (20.8% unstable)")
    b_l1 = ax.bar(xd + wd / 2, [l1_in, l1_un], wd, color="#e67e22", label="L1 (79.2% unstable)")
    for rect in list(b_l0) + list(b_l1):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xd)
    ax.set_xticklabels(["In S (alpha < 0)", "Unstable (alpha >= 0)"])
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("E[||dd_raw||^2] (x 10^-4)")
    ax.set_title(
        f"D: State-Stratified Raw Variance (Kitagawa: {kit['occupancy_shift_share']*100:.1f}% Occ. / {kit['within_regime_share']*100:.1f}% Within)"
    )
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PNG}")


if __name__ == "__main__":
    main()
