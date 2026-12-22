#!/usr/bin/env python3
"""Generate Figure 16: Propofol v7 OCMA Automata Qualification (4 panels, 300 DPI).

Panels:
  (A) Block 1: Leakage-free 5-cell observation comparison (held-out n=6 OOS loss, boot 95% CI)
      annotated with train-only F_raw vs F_local and exact n=6 sign-flip p_sf.
  (B) Block 2: 3-mechanism slow-wave ladder (0.5-4 Hz smoothed Delta-coherence: data vs
      M0_indep, M1d_ou_fast, M1c_res_input, M2_endog_cort_adapt, M3_tc_feedback_loop).
  (C) Block 3: P1..P6 + P7 OED normalized 4-param FIM logdet vs suppression dB (B=30 boot CI),
      colored by INTERPOLATION vs EXTRAPOLATION.
  (D) Block 4: Numerical convergence summary (PK expm vs rk4 across dt, GH-15 vs GH-31,
      SDE dt=0.5 vs 0.25 ms, sigma=0 null control).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_automata_qual_v1.json"
IN_B4B_PATH = REPO_ROOT / "results" / "propofol" / "propofol_v7_block4_exact_checks_v1.json"
OUT_RESULTS = REPO_ROOT / "results" / "propofol" / "fig16_v7_automata_qualification.png"
OUT_PAPER = REPO_ROOT / "paper" / "jomission_propofol_multiscale" / "figures" / "fig16_v7_automata_qualification.png"


def main() -> None:
    d = json.loads(IN_PATH.read_text(encoding="utf-8"))
    b4b = json.loads(IN_B4B_PATH.read_text(encoding="utf-8"))
    b1 = d["block1_leakage_free_obs_and_audit"]
    b2 = d["block2_3mech_slowwave"]
    b3 = d["block3_dosing_fim_oed"]
    b4 = d["block4_convergence_and_nulls"]

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.subplots_adjust(hspace=0.36, wspace=0.28, left=0.07, right=0.98, top=0.91, bottom=0.09)
    fig.suptitle(
        "Propofol v7 OCMA Automata Qualification (Public Bastos et al. 2021; Non-Clinical Macaque Model)",
        fontsize=11.0,
        fontweight="bold",
    )

    # Panel A: Block 1 5-cell held-out loss
    ax = axes[0, 0]
    order = [
        ("det__sigmoid", "Det\nsigmoid"),
        ("poisson__exp", "Poisson\nexp"),
        ("fano_raw_train__exp", "F_raw (tr)\nexp"),
        ("fano_raw_train__nb", "F_raw (tr)\nNB"),
        ("fano_local_train__nb", "F_local (tr)\nNB (prim)"),
    ]
    xs = np.arange(len(order))
    means = [b1["cells_5"][k]["strict_oos_loss_mean"] for k, _ in order]
    lo = [m - b1["cells_5"][k]["strict_oos_loss_ci95_boot"][0] for (k, _), m in zip(order, means)]
    hi = [b1["cells_5"][k]["strict_oos_loss_ci95_boot"][1] - m for (k, _), m in zip(order, means)]
    colors = ["#888888", "#5b8fd9", "#d98c4a", "#7f63b8", "#1b8a5a"]
    ax.bar(xs, means, yerr=[lo, hi], capsize=3, color=colors, edgecolor="#222222", linewidth=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in order])
    ax.set_ylabel("Strict Held-Out Loss (n=6 sessions)")
    ax.set_ylim(0.0, 6.4)
    ax.set_title("A. Leakage-Free Observation Model (Train-Only Fano)")
    p_sf = b1["paired_contrasts"]["fano_local_nb_minus_det_sigmoid"]["exact_sign_flip_p"]
    f_raw = b1["train_dispersion_and_nonstat"]["fano_raw_combined_median"]
    f_loc = b1["train_dispersion_and_nonstat"]["fano_local_combined_median"]
    ax.text(
        0.02, 0.96,
        f"Train F_raw={f_raw:.2f}, F_local={f_loc:.2f}\nF_local+NB vs Det: p_sf={p_sf:.4f}",
        transform=ax.transAxes, va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f4f6f8", edgecolor="#cccccc"),
    )

    # Panel B: Block 2 3-mechanism slow-wave coherence spectrum
    ax = axes[0, 1]
    freqs = np.asarray(b2["freqs_hz"])
    m_plot = freqs <= 12.0
    emp = np.asarray(b2["emp_heldout_dspec42"])
    ax.plot(freqs[m_plot], emp[m_plot], "k-", lw=2.0, label="Held-out data (n=6)")
    style_map = [
        ("M0_indep", "#999999", "--", "M0 indep"),
        ("M1d_ou_fast", "#e07a5f", "-.", "M1d fast OU"),
        ("M1c_res_input", "#3d405b", "-", "M1c res input"),
        ("M2_endog_cort_adapt", "#f2a900", "-", "M2 OU+adapt"),
        ("M3_tc_feedback_loop", "#1b8a5a", "-", "M3 TC-RE loop"),
    ]
    for mid, col, ls, lbl in style_map:
        m = b2["models"][mid]
        y = np.asarray(m["pred_delta_coh_42bin"])
        ax.plot(freqs[m_plot], y[m_plot], color=col, ls=ls, lw=1.4, label=f"{lbl} (RMSE={m['inband_rmse_seedavg']:.3f})")
    ax.axvspan(0.5, 4.0, color="#e8f1fb", alpha=0.55, zorder=0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Delta Coherence (LOC - Awake)")
    ax.set_title("B. 3-Mechanism Slow-Wave Ladder (2 Hz Smoothed, n=24 Seeds)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

    # Panel C: Block 3 P1..P7 FIM logdet vs suppression dB
    ax = axes[1, 0]
    pnames = list(b3["protocols"].keys())
    short = {
        "P1_bolus_2p5": "P1",
        "P2_low_inf_0p15": "P2",
        "P3_std_inf_0p25": "P3",
        "P4_high_inf_0p40": "P4",
        "P5_eisen_load_maint": "P5",
        "P6_two_step_ramp": "P6",
        "P7_OED_bolus_pause_ramp": "P7 OED",
    }
    offsets = {
        "P1_bolus_2p5": (7, 4),
        "P2_low_inf_0p15": (7, 4),
        "P3_std_inf_0p25": (7, 6),
        "P4_high_inf_0p40": (-16, -12),
        "P5_eisen_load_maint": (8, -9),
        "P6_two_step_ramp": (7, -12),
        "P7_OED_bolus_pause_ramp": (-46, 12),
    }
    for pn in pnames:
        pr = b3["protocols"][pn]
        x = pr["fim_logdet_norm"]
        y = pr["suppression_dB_point"]
        ci = pr["suppression_dB_boot_ci95"]
        col = "#1b8a5a" if pr["domain_regime"] == "INTERPOLATION" else "#c0392b"
        mk = "*" if "P7" in pn else "o"
        ms = 10 if "P7" in pn else 6.5
        ax.errorbar(x, y, yerr=[[y - ci[0]], [ci[1] - y]], fmt=mk, color=col, markersize=ms, capsize=2.5, elinewidth=1.0)
        ox, oy = offsets.get(pn, (5, 4))
        ax.annotate(short.get(pn, pn), (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=7.0, fontweight="bold" if "P7" in pn else "normal")
    ax.scatter([], [], c="#1b8a5a", label="INTERPOLATION")
    ax.scatter([], [], c="#c0392b", label="EXTRAPOLATION")
    ax.set_xlabel("Normalized 4-Param FIM log det(F)")
    ax.set_ylabel("Peak Cortical Suppression (dB, B=30 boot CI)")
    ax.set_title("C. Dosing Protocols & P7 OED Identifiability")
    ax.legend(loc="best", frameon=True)

    # Panel D: Exact Block 4b convergence & null controls (log10 error)
    ax = axes[1, 1]
    pk = b4["pk_expm_vs_rk4"]
    pke = b4b["exact_pk_mass_balance_k_plus_3"]
    gh = b4["gh15_vs_gh31"]
    sde_p = b4b["paired_brownian_sde_convergence_m3"]
    null_ex = max(b4b["matched_prng_null_controls"]["exact_zero_drive_occ0_sig0_max_abs_dcoh"], 1e-16)
    items = [
        ("PK mass bal\n(exact dt=30s)", max(pke["dt_30s"]["exact_mass_balance_rel_err"], 1e-16)),
        ("PK mass bal\n(exact dt=1s)", max(pke["dt_1s"]["exact_mass_balance_rel_err"], 1e-16)),
        ("PK expm-rk4\n(dt=1s)", max(pk["dt_1s"]["max_abs_ce_diff_expm_vs_rk4"], 1e-16)),
        ("PK expm-rk4\n(dt=30s)", max(pk["dt_30s"]["max_abs_ce_diff_expm_vs_rk4"], 1e-16)),
        ("GH15 vs GH31\n(rate Hz)", max(gh["max_abs_rate_diff_hz"], 1e-16)),
        ("GH15 vs GH31\n(silence)", max(gh["max_abs_silence_diff"], 1e-16)),
        ("SDE dt=0.5/0.25\n(paired mean)", max(sde_p["slow_band_abs_mean_diff"], 1e-16)),
        ("Null occ=0,sig=0\n(matched PRNG)", null_ex),
    ]
    labels_d = [k for k, _ in items]
    log_vals = [np.log10(v) for _, v in items]
    ax.barh(np.arange(len(items)), log_vals, color="#4c78a8", edgecolor="#222222", linewidth=0.6)
    ax.set_yticks(np.arange(len(items)))
    ax.set_yticklabels(labels_d)
    ax.invert_yaxis()
    ax.set_xlim(-17.0, 0.5)
    ax.set_xlabel("log10(max absolute error / residual)")
    ax.set_title("D. Exact Convergence & Matched-PRNG Null Controls")
    ax.axvline(-14, color="#1b8a5a", ls="--", lw=1.0, label="1e-14 tol")
    ax.legend(loc="lower right", frameon=True)

    OUT_RESULTS.parent.mkdir(parents=True, exist_ok=True)
    OUT_PAPER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_RESULTS, dpi=300)
    fig.savefig(OUT_PAPER, dpi=300)
    plt.close(fig)
    print(f"WROTE {OUT_RESULTS} and {OUT_PAPER}")


if __name__ == "__main__":
    main()
