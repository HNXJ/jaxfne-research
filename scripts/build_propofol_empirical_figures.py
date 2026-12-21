#!/usr/bin/env python3
"""Build Figures 7 & 8 for SCI-PROPOFOL-MULTISCALE public empirical calibration.

fig7_bastos_empirical_calibration_and_models.png (2x2):
  (A) Held-out 4-area firing-rate trajectories (Partition C 70/30: empirical mean +/- SD vs model)
  (B) Cross-animal vs within-animal Awake->LOC suppression (dB) across PFC, FEF, PPC, STG
  (C) Nested model comparison on held-out empirical rates (M2, M4_dc, M4_phase_shuf, M4_open_tc, M5_closed)
  (D) Empirical bootstrap parameter intervals (20 session resamples, normalized to median)

fig8_empirical_dosing_and_coherence.png (1x2):
  (A) 21-session Bastos cortico-cortical coherence shifts (Awake -> LOC across 5 frequency bands) vs NMM
  (B) Empirically constrained IV dosing predictions (P1..P6, 20-member bootstrap q05/med/q95 peak C_e & min rate)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CAL_PATH = REPO_ROOT / "results" / "propofol" / "propofol_empirical_calibration_v1.json"
FIG_DIR = REPO_ROOT / "results" / "propofol" / "figures"


def main() -> None:
    d = json.loads(CAL_PATH.read_text())
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Figure 7 ---
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, top=0.90, bottom=0.09, left=0.07, right=0.97)
    fig.suptitle(
        "Public Empirical Calibration — Bastos et al. (2021) 21 SUA + 21 Coherence Sessions (Non-Clinical)",
        fontsize=12.5,
        fontweight="bold",
    )

    pc = d["partition_c_chrono_70_30"]
    ho = pc["heldout_metrics"]
    tv_min = np.asarray(ho["timevec_s"], dtype=np.float64) / 60.0
    obs_m = np.asarray(ho["mean_obs_traj"], dtype=np.float64)
    obs_sd = np.asarray(ho["sd_obs_traj"], dtype=np.float64)
    pred_m = np.asarray(ho["mean_pred_traj"], dtype=np.float64)

    # Panel A: Held-out 4-area firing-rate trajectories
    ax = axes[0, 0]
    area_colors = ["#1f5a8a", "#b45309", "#0f766e", "#7c2d12"]
    area_names = ["PFC", "FEF", "PPC", "STG"]
    for a, (an, col) in enumerate(zip(area_names, area_colors)):
        ax.plot(tv_min, obs_m[:, a], color=col, lw=1.6, alpha=0.85, label=f"{an} obs")
        ax.fill_between(tv_min, obs_m[:, a] - 0.5 * obs_sd[:, a], obs_m[:, a] + 0.5 * obs_sd[:, a], color=col, alpha=0.10)
        ax.plot(tv_min, pred_m[:, a], color=col, lw=1.6, linestyle="--")
    ax.axvline(0.0, color="#111827", linestyle=":", lw=1.2, label="LOC (0 min)")
    ax.set_xlabel("Time relative to LOC (min)")
    ax.set_ylabel("Firing rate (Hz)")
    ax.set_title(f"A. Held-Out 70/30 Trajectories (RMSE={ho['overall_rmse_hz']:.2f} Hz, r={ho['overall_r']:.2f})", fontsize=10, fontweight="bold")
    ax.legend(ncol=3, fontsize=7, loc="upper right")
    ax.grid(alpha=0.3)

    # Panel B: Awake -> LOC suppression (dB) across 4 areas
    ax = axes[0, 1]
    x = np.arange(4)
    w = 0.25
    obs_db = [ho["per_area"][a]["obs_suppression_dB"] for a in area_names]
    pred_db_c = [ho["per_area"][a]["pred_suppression_dB"] for a in area_names]
    pred_db_a = [d["partition_a_mary_to_mrjones"]["heldout_metrics"]["per_area"][a]["pred_suppression_dB"] for a in area_names]
    ax.bar(x - w, obs_db, width=w, color="#374151", label="Observed (HO 70/30)")
    ax.bar(x, pred_db_c, width=w, color="#1f5a8a", label="Pred (70/30 fit)")
    ax.bar(x + w, pred_db_a, width=w, color="#b45309", label="Pred (Mary→Jones)")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(area_names)
    ax.set_ylabel("Awake → LOC change (dB)")
    ax.set_title("B. Regional Suppression Hierarchy (Held-Out)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Nested model comparison on held-out empirical rates
    ax = axes[1, 0]
    nm = d["nested_model_comparison_heldout"]["models"]
    m_order = [
        ("M5_true_closed_loop", "M5\nClosed"),
        ("M4_open_loop_biophys_tc", "M4\nOpen TC"),
        ("M4_phase_shuffled_tc", "M4\nPhase Shuf"),
        ("M4_matched_dc", "M4\nMatch DC"),
        ("M2_nmm_only", "M2\nNMM Only"),
    ]
    xm = np.arange(len(m_order))
    r_aw = [nm[k]["rmse_awake_hz"] for k, _ in m_order]
    r_lc = [nm[k]["rmse_loc_hz"] for k, _ in m_order]
    r_dr = [nm[k]["rmse_drop_hz"] for k, _ in m_order]
    bw = 0.25
    ax.bar(xm - bw, r_aw, width=bw, color="#1f5a8a", label="Awake RMSE")
    ax.bar(xm, r_lc, width=bw, color="#0f766e", label="LOC RMSE")
    ax.bar(xm + bw, r_dr, width=bw, color="#b45309", label="Drop RMSE")
    ax.set_xticks(xm)
    ax.set_xticklabels([l for _, l in m_order], fontsize=8.5)
    ax.set_ylabel("4-area firing-rate RMSE (Hz)")
    ax.set_title("C. Nested Model Comparison (Held-Out Sessions)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Bootstrap parameter uncertainty (q05..q95 normalized to point estimate)
    ax = axes[1, 1]
    bs = d["bootstrap_20_part_c"]["summary"]
    pkeys = ["ec50_ug_ml", "hill_n", "nmm_lambda_max_add", "i_drive_cort", "reg_hetero", "k_e0_per_min"]
    plabels = ["EC50", "Hill n", "lam_add", "i_drive", "reg_het", "k_e0"]
    yp = np.arange(len(pkeys))
    pt_vals = [max(abs(pc["fitted_params"][k]), 0.1) for k in pkeys]
    meds = [bs[k]["mean"] / pt for k, pt in zip(pkeys, pt_vals)]
    lo = [bs[k]["q05"] / pt for k, pt in zip(pkeys, pt_vals)]
    hi = [bs[k]["q95"] / pt for k, pt in zip(pkeys, pt_vals)]
    err_lo = np.maximum(0.0, np.array(meds) - np.array(lo))
    err_hi = np.maximum(0.0, np.array(hi) - np.array(meds))
    ax.errorbar(meds, yp, xerr=[err_lo, err_hi], fmt="o", capsize=4, color="#1f5a8a", lw=1.8)
    ax.axvline(1.0, color="#6b7280", linestyle="--", lw=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(plabels)
    ax.set_xlabel("Bootstrap value / |point estimate| (q05–q95)")
    ax.set_title(f"D. Session Bootstrap (B=20, Fisher rank={pc['fisher_rank']}/6)", fontsize=10, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    out7 = FIG_DIR / "fig7_bastos_empirical_calibration_and_models.png"
    fig.savefig(out7, dpi=180)
    plt.close(fig)
    print(f"WROTE {out7}")

    # --- Figure 8 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=180)
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.17, left=0.07, right=0.92)
    fig.suptitle(
        "Empirical Coherence Qualification & Bootstrapped IV Dosing Predictions (Non-Clinical)",
        fontsize=12.0,
        fontweight="bold",
    )

    # Panel A: 21-session Bastos coherence shifts vs 4-region NMM
    ax = axes[0]
    cb = d["coherence_audit_21_sessions"]
    bnames = ["slow_0p5_4", "theta_4_8", "alpha_8_14", "beta_14_30", "gamma_40_80"]
    blabels = ["Slow\n0.5–4", "Theta\n4–8", "Alpha\n8–14", "Beta\n14–30", "Gamma\n40–80"]
    xb = np.arange(len(bnames))
    emp_d = [cb["empirical_bands"][b]["delta_mean"] for b in bnames]
    emp_sd = [cb["empirical_bands"][b]["delta_sd"] for b in bnames]
    mod_d = [cb["model_4region_nmm_bands"][b]["delta"] for b in bnames]
    ax.bar(xb - 0.18, emp_d, width=0.34, yerr=emp_sd, capsize=3, color="#1f5a8a", label="Empirical (21 DBS sess.)")
    ax.bar(xb + 0.18, mod_d, width=0.34, color="#b45309", label="4-region NMM")
    ax.axhline(0.0, color="#111827", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(blabels, fontsize=8.5)
    ax.set_ylabel("Coherence change (LOC − Awake)")
    ax.set_title("A. Cortico-Cortical Coherence Shifts (21 Sessions)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Empirically constrained IV dosing predictions (P1..P6)
    ax = axes[1]
    pr = d["empirically_constrained_dosing_p1_p6"]["protocols"]
    pnames = list(pr.keys())
    plbls = [p.split("_")[0] for p in pnames]
    xp = np.arange(len(pnames))
    ce_med = [pr[p]["peak_ce_ug_ml_q05_med_q95"][1] for p in pnames]
    ce_lo = [pr[p]["peak_ce_ug_ml_q05_med_q95"][0] for p in pnames]
    ce_hi = [pr[p]["peak_ce_ug_ml_q05_med_q95"][2] for p in pnames]
    mr_med = [pr[p]["min_rate_hz_q05_med_q95"][1] for p in pnames]
    mr_lo = [pr[p]["min_rate_hz_q05_med_q95"][0] for p in pnames]
    mr_hi = [pr[p]["min_rate_hz_q05_med_q95"][2] for p in pnames]

    ax.bar(xp, ce_med, yerr=[np.maximum(0.0, np.array(ce_med) - np.array(ce_lo)), np.maximum(0.0, np.array(ce_hi) - np.array(ce_med))], capsize=4, color="#0f766e", alpha=0.85, label="Peak $C_e$ (µg/mL)")
    ax.set_xticks(xp)
    ax.set_xticklabels(plbls)
    ax.set_ylabel("Peak effect-site $C_e$ (µg/mL)", color="#0f766e")
    ax.tick_params(axis="y", labelcolor="#0f766e")
    ax2 = ax.twinx()
    ax2.errorbar(xp, mr_med, yerr=[np.maximum(0.0, np.array(mr_med) - np.array(mr_lo)), np.maximum(0.0, np.array(mr_hi) - np.array(mr_med))], fmt="s--", capsize=4, color="#991b1b", lw=1.6, label="Min rate (Hz)")
    ax2.set_ylabel("Min cortical rate (Hz)", color="#991b1b")
    ax2.tick_params(axis="y", labelcolor="#991b1b")
    ax.set_title("B. Empirical-Bootstrap IV Dosing (6.6 kg ref., B=20)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    out8 = FIG_DIR / "fig8_empirical_dosing_and_coherence.png"
    fig.savefig(out8, dpi=180)
    plt.close(fig)
    print(f"WROTE {out8}")


if __name__ == "__main__":
    main()
