#!/usr/bin/env python3
"""Build Figure 14 for SCI-PROPOFOL-MULTISCALE v5 (Poisson obs model & calibrated slow-wave generators)."""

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


def main() -> None:
    v5 = json.loads((RES_DIR / "propofol_v5_poisson_obs_and_slowwave_v1.json").read_text())
    pa = v5["part_a_poisson_obs_and_ke0"]
    pb = v5["part_b_calibrated_slowwave_generators"]

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.9))
    fig.subplots_adjust(hspace=0.38, wspace=0.30, left=0.075, right=0.96, top=0.92, bottom=0.10)

    # Panel A: 1D sigma_h sweep (deterministic vs exact 5 s Poisson obs)
    ax = axes[0, 0]
    sw_d = pa["sigma_h_sweep_ke0_0p456"]["det"]
    sw_p = pa["sigma_h_sweep_ke0_0p456"]["poisson"]
    sh = [r["sigma_h_mv"] for r in sw_d]
    ax.plot(sh, [r["strict_oos_loss"] for r in sw_d], marker="s", lw=2.0, color="#d95f02", label="Deterministic obs.")
    ax.plot(sh, [r["strict_oos_loss"] for r in sw_p], marker="o", lw=2.0, color="#1b9e77", label="Exact 5 s Poisson obs.")
    ax.axvline(10.0, color="#1b9e77", ls="--", lw=1.0, alpha=0.8, label="Interior min (10 mV)")
    ax.set_xlabel("Excitability heterogeneity σ_h (mV)")
    ax.set_ylabel("Strict OOS joint loss (k_e0=0.456)")
    ax.set_title("A. Poisson Counting Noise Creates Interior σ_h Minimum")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Variant comparison (OOS loss + P1 bolus flip)
    ax = axes[0, 1]
    vkeys = ("S1_det_free_ke0", "S1_poisson_free_ke0", "S1_poisson_lit_ke0")
    vlbls = ("S1 det.\n(k_e0=0.05)", "S1 Poisson\n(k_e0=0.05)", "S1 Poisson\n(k_e0=0.456 lit.)")
    xv = np.arange(3)
    oos = [pa["variants"][k]["heldout_strict_oos"]["joint_norm_loss"] for k in vkeys]
    p1_sup = [pa["variants"][k]["p1_single_bolus"]["peak_suppression_dB"] for k in vkeys]
    ax.bar(xv - 0.18, oos, 0.34, color="#7570b3", label="Strict OOS loss")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(xv + 0.18, [-s for s in p1_sup], 0.34, color="#e6ab02", label="P1 bolus −supp. (dB)")
    for i, k in enumerate(vkeys):
        loc = pa["variants"][k]["p1_single_bolus"]["reaches_loc_55pct"]
        ax2.text(i + 0.18, -p1_sup[i] + 0.4, "LOC" if loc else "No LOC", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xv)
    ax.set_xticklabels(vlbls)
    ax.set_ylabel("Strict OOS joint loss", color="#7570b3")
    ax2.set_ylabel("P1 bolus suppression depth (dB)", color="#b38200")
    ax.set_ylim(0, 5.2)
    ax2.set_ylim(0, 18.0)
    ax.set_title("B. Free vs. Literature k_e0 Resolves P1 Bolus Failure")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, loc="upper left", fontsize=6.7)

    # Panel C: 42-bin Δcoh(f) calibrated generators vs held-out empirical
    ax = axes[1, 0]
    fx = np.asarray(pb["freqs_hz"], dtype=np.float64)
    ax.plot(fx, pb["emp_heldout_dspec42"], color="#202124", lw=2.3, label="Empirical (held-out, harm.)")
    for mid, lbl, col, ls in (
        ("M0_indep", "M0 indep.", "#7f7f7f", ":"),
        ("M1_rank1_ou", "M1 rank-1 OU (σ=0.15)", "#e6ab02", "--"),
        ("M1b_rank2_ou", "M1b rank-2 OU (σ=0.30)", "#7570b3", "-."),
        ("M1c_resonant_1p8hz", "M1c 1.8 Hz res. (σ=0.20)", "#1b9e77", "-"),
    ):
        ax.plot(fx, pb["models"][mid]["pred_delta_coh_42bin"], color=col, lw=1.6, ls=ls, label=lbl)
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 200.0)
    ax.set_ylim(-0.04, 0.22)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Δ coherence (LOC − Awake)")
    ax.set_title("C. Calibrated 42-Bin Δcoh(f) (12 Unseen Seeds)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.7)

    # Panel D: Held-out 42-bin RMSE comparison (mean ± SD across 12 unseen seeds)
    ax = axes[1, 1]
    mids = ("M0_indep", "M1_rank1_ou", "M1b_rank2_ou", "M1c_resonant_1p8hz")
    mlbls = ("M0\nindep", "M1\nrank-1 OU", "M1b\nrank-2 OU", "M1c\n1.8 Hz res.")
    xm = np.arange(len(mids))
    rm = [pb["models"][m]["heldout_spec42_rmse_mean"] for m in mids]
    rs = [pb["models"][m]["heldout_spec42_rmse_sd"] for m in mids]
    cols = ["#7f7f7f", "#e6ab02", "#7570b3", "#1b9e77"]
    ax.bar(xm, rm, 0.54, yerr=rs, capsize=3, error_kw={"lw": 0.9, "ecolor": "#444444"}, color=cols)
    for i, (mval, dsw) in enumerate(zip(rm, [pb["models"][m]["heldout_delta_slow_mean"] for m in mids])):
        ax.text(i, mval + rs[i] + 0.002, f"ΔSW\n{dsw:+.3f}", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls)
    ax.set_ylabel("Held-out 42-bin RMSE (mean ± SD)")
    ax.set_ylim(0, 0.088)
    ax.set_title("D. 12-Seed Held-Out Spectral RMSE (Emp ΔSW = +0.095)")

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v5: Exact 5 s Poisson Obs. Model & 1.80 Hz Resonant Generator", fontsize=10.6, fontweight="bold")
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = RES_DIR / "fig14_v5_poisson_obs_and_slowwave_generators.png"
    fig.savefig(out)
    shutil.copy2(out, PAPER_FIG_DIR / out.name)
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
