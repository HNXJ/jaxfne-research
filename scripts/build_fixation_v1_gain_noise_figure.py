#!/usr/bin/env python3
"""Build 4-panel Fixation v1 figure: gain-noise conditions, Lyapunov scaling, h_min vs B_pred, and 3-part rule."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GN_JSON = ROOT / "results/fixation_boat/stage1_gain_noise_mechanism_2025.json"
HB_JSON = ROOT / "results/fixation_boat/stage1_hmin_vs_bpred_and_normalizers_2025.json"
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_gain_noise_and_hmin.png"


def main() -> None:
    gn = json.loads(GN_JSON.read_text(encoding="utf-8"))
    hb = json.loads(HB_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), dpi=220)

    # Panel A: 6-condition sustained fixation rates + 95% Wilson CIs
    ax = axes[0, 0]
    conds = gn["conditions"]
    c_keys = [
        "C1_frozen_L2_1p0x_native",
        "C5_native_spiking_gain_2p0x",
        "C2_det_gain_2p0x",
        "C3_reduced_noise_1p0x_0p5x_sigma",
        "C4_gain_2p0x_matched_1x_noise",
        "C6_det_1p0x_reconstructed_colored_noise",
    ]
    c_labels = [
        "C1: Native\n1.0x",
        "C5: Native\n2.0x (+ctrl)",
        "C2: Det.\n2.0x",
        "C3: Det.\n1.0x (0.5x n)",
        "C4: Det.\n2.0x (1x n)",
        "C6: Det.\n1.0x (AR1 n)",
    ]
    rates = [conds[k]["sustained_fixation_rate"] for k in c_keys]
    lo = [conds[k]["sustained_fixation_rate"] - conds[k]["sustained_wilson_95ci"][0] for k in c_keys]
    hi = [conds[k]["sustained_wilson_95ci"][1] - conds[k]["sustained_fixation_rate"] for k in c_keys]
    colors = ["#c0392b", "#2980b9", "#1e8449", "#1e8449", "#1e8449", "#8e44ad"]
    x = np.arange(len(c_keys))
    bars = ax.bar(x, rates, 0.56, yerr=[lo, hi], capsize=3.5, color=colors, ecolor="#2c3e50", alpha=0.9)
    ax.axhline(0.50, color="#c0392b", linestyle="--", linewidth=1.1, label="Task F Threshold (0.50)")
    for rect, r in zip(bars, rates):
        ax.text(rect.get_x() + rect.get_width() / 2.0, min(r + 0.04, 1.04), f"{r:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Sustained Fixation Rate (95% Wilson CI)")
    ax.set_title("A: Gain-Noise Conditions (Additive AR1 != Native LIF)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Empirical sigma_eff(g) and Late Var(x) vs Lyapunov Prediction
    ax = axes[0, 1]
    pts = gn["gain_noise_scaling_law"]["points"]
    gm = [p["gain_mult"] for p in pts]
    seff = [p["sigma_eff"] for p in pts]
    v_lyap = [p["lyapunov_var_x_pred"] for p in pts]
    v_emp = [p["empirical_late_var_x"] for p in pts]
    gamma = gn["gain_noise_scaling_law"]["fitted_exponent_gamma"]
    ax2 = ax.twinx()
    l1 = ax.plot(gm, v_emp, "o-", color="#c0392b", linewidth=1.8, label="Empirical Late Var(x)")
    l2 = ax.plot(gm, v_lyap, "s--", color="#2980b9", linewidth=1.6, label="Lyapunov Var(x) Pred.")
    l3 = ax2.plot(gm, seff, "^:", color="#1e8449", linewidth=1.8, label=f"sigma_eff (gamma={gamma:.3f})")
    ax.set_xticks(gm)
    ax.set_xticklabels(["1.0x", "1.5x", "2.0x"])
    ax.set_xlabel("Gain Multiplier on L2@ep100")
    ax.set_ylabel("Position Variance Var(x)")
    ax2.set_ylabel("Effective Noise sigma_eff", color="#1e8449")
    ax.set_ylim(0, 4.1)
    ax2.set_ylim(0.10, 0.24)
    lines = l1 + l2 + l3
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, loc="upper right", frameon=True)
    ax.set_title("B: Nearly Gain-Invariant Noise (gamma=0.076) Boosts SNR")
    ax.grid(alpha=0.25)

    # Panel C: h_min vs B_pred vs B_pred3 Leave-One-Arm-Out ROC-AUC
    ax = axes[1, 0]
    loao = hb["leave_one_arm_out_roc_auc"]
    tgts = ["clip0_bin", "next_instab_bin", "probe_deg_bin"]
    tlabels = ["Zero Clipping\n(clip0 > 0)", "Next-Probe\nInstability", "Stability\nDegradation"]
    xt = np.arange(len(tgts))
    wt = 0.25
    b_h = ax.bar(xt - wt, [loao["h_min"][t]["pooled_loao_auc"] for t in tgts], wt, color="#2e86c1", label="h_min (geom. only)")
    b_b1 = ax.bar(xt, [loao["B_pred_min"][t]["pooled_loao_auc"] for t in tgts], wt, color="#d35400", label="B_pred (lag-1)")
    b_b3 = ax.bar(xt + wt, [loao["B_pred3_min"][t]["pooled_loao_auc"] for t in tgts], wt, color="#1e8449", label="B_pred3 (3-ep RMS)")
    for bars in (b_h, b_b1, b_b3):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.axhline(0.50, color="#7f8c8d", linestyle=":", linewidth=1.0)
    ax.set_xticks(xt)
    ax.set_xticklabels(tlabels)
    ax.set_ylim(0.4, 1.08)
    ax.set_ylabel("Pooled Leave-One-Arm-Out ROC-AUC")
    ax.set_title("C: h_min Suffices for Clipping; B_pred3 Aids Instability")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: W_ep100 Row-Norm Headroom vs w_norm_target = 1.60
    ax = axes[1, 1]
    hr = gn["w_norm_headroom_audit"]
    rows = ["Row 0 (+x)", "Row 1 (-x)", "Row 2 (+y)", "Row 3 (-y)"]
    xr = np.arange(len(rows))
    wr = 0.26
    r1 = ax.bar(xr - wr, hr["row_norms_1x"], wr, color="#2e86c1", label="1.0x L2@ep100")
    r15 = ax.bar(xr, hr["row_norms_1p5x_unclipped"], wr, color="#e67e22", label="1.5x (unclipped)")
    r20 = ax.bar(xr + wr, hr["row_norms_2p0x_unclipped"], wr, color="#c0392b", label="2.0x (unclipped)")
    ax.axhline(hr["w_norm_target"], color="#111111", linestyle="--", linewidth=1.3, label="w_norm_target = 1.60")
    for rect in r20:
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(xr)
    ax.set_xticklabels(rows)
    ax.set_ylim(0, 3.4)
    ax.set_ylabel("Row L2 Norm ||W[i,:]||_2")
    ax.set_title("D: Row-Norm Cap (1.60) Blocks Autonomous 2.0x Gain")
    ax.legend(loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PNG}")


if __name__ == "__main__":
    main()
