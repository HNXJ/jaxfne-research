#!/usr/bin/env python3
"""Generate Figure 17: Propofol v8 Endogenous Bandpass, Cross-Animal & D-Opt P7b OED (4 panels, 300 DPI).

Panels:
  (A) Block 1: 2 Hz smoothed Delta-coherence (0.2-12 Hz): held-out data (n=6) vs
      M0_indep, M1c_exog_res, M4_endog_cort_exc_adapt, M5a_endog_tc_openloop,
      and M5b_endog_tc_closedloop annotated with f_peak and R_bp.
  (B) Block 2: Cross-animal generalization waterfall (v7 global hb -> causal
      awake-anchored across allometric_exp in {0.0, 0.25, 0.50} -> +1-scalar EC50).
  (C) Block 3A: Exact 1D profile-loss curves (Delta loss from min) for
      ec50, hill_n, g_tonic_max, and k_e0_per_min under causal anchoring.
  (D) Block 3C: Normalized 4-param FIM log det(F) across P1..P6, v7 P7, and
      constrained D-optimal P7b_dopt_6seg evaluated at BOTH k_e0=0.05 and 0.456 min^-1.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v8_automata_qual_v1.json"
OUT_RESULTS = REPO_ROOT / "results" / "propofol" / "fig17_v8_endog_bandpass_xanimal_oed.png"
OUT_PAPER = REPO_ROOT / "paper" / "jomission_propofol_multiscale" / "figures" / "fig17_v8_endog_bandpass_xanimal_oed.png"


def main() -> None:
    d = json.loads(IN_PATH.read_text(encoding="utf-8"))
    b1 = d["block1_endog_bandpass"]
    b2 = d["block2_cross_animal_decomp"]
    b3 = d["block3_identifiability_and_p7b_oed"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.3), dpi=300)
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.98, top=0.91, bottom=0.10)
    fig.suptitle(
        "Propofol v8 OCMA Automata Qualification: Endogenous Bandpass, Cross-Animal & Robust OED",
        fontsize=11.0,
        fontweight="bold",
    )

    # Panel A: Block 1 5-model endogenous bandpass ladder
    ax = axes[0, 0]
    freqs = np.asarray(b1["freqs_hz"])
    mp = freqs <= 12.0
    emp = np.asarray(b1["emp_heldout_dspec42"])
    emp_bp = b1["emp_heldout_bandpass_metrics"]
    ax.plot(freqs[mp], emp[mp], "k-", lw=2.0, label=f"Data (f_pk={emp_bp['peak_freq_hz']:.1f}Hz, R={emp_bp['bandpass_prominence_ratio']:.2f})")
    styles = [
        ("M0_indep", "#999999", "--", "M0 indep"),
        ("M1c_exog_res", "#3d405b", ":", "M1c exog res"),
        ("M4_endog_cort_exc_adapt", "#f2a900", "-.", "M4 cort E-adapt"),
        ("M5a_endog_tc_openloop", "#4c78a8", "-", "M5a TC open"),
        ("M5b_endog_tc_closedloop", "#1b8a5a", "-", "M5b TC closed"),
    ]
    for mid, col, ls, lbl in styles:
        m = b1["models"][mid]
        bp = m["bandpass_metrics"]
        r_str = (
            f"R={bp['bandpass_prominence_ratio']:.2f}"
            if (bp["peak_band_1p4_2p0_mean"] > 0.0 and bp["low_band_0p2_0p4_mean"] > 0.0)
            else "R=n/a"
        )
        ax.plot(
            freqs[mp], np.asarray(m["pred_delta_coh_42bin"])[mp],
            color=col, ls=ls, lw=1.4,
            label=f"{lbl} (RMSE={m['inband_rmse_seedavg']:.3f}, {r_str})",
        )
    ax.axvspan(0.5, 4.0, color="#e8f1fb", alpha=0.55, zorder=0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Delta Coherence (LOC - Awake)")
    ax.set_title("A. Endogenous 1.8 Hz Bandpass Ladder (n=24 Seeds)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Block 2 cross-animal generalization waterfall
    ax = axes[0, 1]
    labels_b = ["v7 glob\nh_base", "Causal\na=0.00", "Causal\na=0.25", "Causal\na=0.50", "+1-scalar\nEC50"]
    m2j = [
        b2["v7_global_hb_baseline"]["mary_to_mrjones"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.00"]["mary_to_mrjones"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.25"]["mary_to_mrjones"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.50"]["mary_to_mrjones"]["oos_loss_mean"],
        b2["one_scalar_ec50_transfer"]["mary_to_mrjones_ec50_only"]["oos"]["oos_loss_mean"],
    ]
    j2m = [
        b2["v7_global_hb_baseline"]["mrjones_to_mary"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.00"]["mrjones_to_mary"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.25"]["mrjones_to_mary"]["oos_loss_mean"],
        b2["allometric_ablation_causal_anchored"]["exp_0.50"]["mrjones_to_mary"]["oos_loss_mean"],
        b2["one_scalar_ec50_transfer"]["mrjones_to_mary_ec50_only"]["oos"]["oos_loss_mean"],
    ]
    x = np.arange(len(labels_b))
    w = 0.36
    ax.bar(x - w / 2, m2j, width=w, color="#4c78a8", edgecolor="#222222", lw=0.6, label="Mary -> MrJones (n=3)")
    ax.bar(x + w / 2, j2m, width=w, color="#e07a5f", edgecolor="#222222", lw=0.6, label="MrJones -> Mary (n=3)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b)
    ax.set_ylabel("Strict Held-Out OOS Loss")
    ax.set_title("B. Cross-Animal Transfer Decomposition")
    ax.legend(loc="upper right", frameon=True)

    # Panel C: Block 3A 1D profile-loss curves
    ax = axes[1, 0]
    p_styles = [
        ("ec50", "#1b8a5a", "EC50 (ug/mL)"),
        ("hill_n", "#4c78a8", "Hill n"),
        ("g_tonic_max", "#f2a900", "g_tonic,max"),
        ("k_e0_per_min", "#c0392b", "k_e0 (min^-1)"),
    ]
    for pname, col, lbl in p_styles:
        pr = b3["profiles_1d"][pname]
        g = np.asarray(pr["grid"], dtype=np.float64)
        gn = (g - g.min()) / max(g.max() - g.min(), 1e-12)
        dl = np.asarray(pr["delta_loss_from_min"], dtype=np.float64)
        ax.plot(gn, dl, marker="o", ms=4.0, lw=1.6, color=col, label=f"{lbl} [{g.min():.2g}, {g.max():.2g}]")
    ax.set_xlabel("Normalized Parameter Position (0=min, 1=max)")
    ax.set_ylabel("Delta Training Loss from Profile Minimum")
    ax.set_title("C. Exact 1D Profile-Loss Curves (Causal-Anchored)")
    ax.legend(loc="upper center", frameon=True)

    # Panel D: Block 3C cross-ridge FIM logdet comparison
    ax = axes[1, 1]
    porder = [
        ("P1_bolus_2p5", "P1"),
        ("P2_low_inf_0p15", "P2"),
        ("P3_std_inf_0p25", "P3"),
        ("P4_high_inf_0p40", "P4"),
        ("P5_eisen_load_maint", "P5"),
        ("P6_two_step_ramp", "P6"),
        ("P7_OED_bolus_pause_ramp", "P7"),
        ("P7b_dopt_6seg", "P7b*"),
    ]
    xd = np.arange(len(porder))
    ld05 = [b3["protocols_cross_ridge"][k]["at_ke0_0p05"]["fim_logdet_norm"] for k, _ in porder]
    ld45 = [b3["protocols_cross_ridge"][k]["at_ke0_0p456"]["fim_logdet_norm"] for k, _ in porder]
    ax.bar(xd - w / 2, ld05, width=w, color="#7f63b8", edgecolor="#222222", lw=0.6, label="k_e0 = 0.05 min^-1 (fit)")
    ax.bar(xd + w / 2, ld45, width=w, color="#1b8a5a", edgecolor="#222222", lw=0.6, label="k_e0 = 0.456 min^-1 (lit)")
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in porder])
    ax.set_ylabel("Normalized 4-Param FIM log det(F)")
    ax.set_title("D. Cross-Ridge D-Optimality (P1..P6, P7, P7b*)")
    ax.legend(loc="lower right", frameon=True)

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_RESULTS, dpi=300)
    fig.savefig(OUT_PAPER, dpi=300)
    plt.close(fig)
    print(f"WROTE {OUT_RESULTS} and {OUT_PAPER}")


if __name__ == "__main__":
    main()
