#!/usr/bin/env python3
"""Build Figure 15 for SCI-PROPOFOL-MULTISCALE v6 (Opus 5.6 falsifiers A, B, C)."""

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
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 6.7,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def main() -> None:
    v6 = json.loads((RES_DIR / "propofol_v6_opus_falsifiers_v1.json").read_text())
    b1 = v6["block_b1_lag_pretest"]
    pa = v6["block_a_and_b2_obs_factorial"]
    pc = v6["block_c_nonpeeked_slowwave"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    fig.subplots_adjust(hspace=0.39, wspace=0.30, left=0.075, right=0.96, top=0.92, bottom=0.10)

    # Panel A: 2x3 observation-model factorial (strict OOS loss + session-bootstrap 95% CI)
    ax = axes[0, 0]
    keys = ("det__sigmoid", "poisson__sigmoid", "fano__sigmoid", "det__exp", "poisson__exp", "fano__exp")
    lbls = ("det\nsig", "pois\nsig", "fano\nsig", "det\nexp", "pois\nexp", "fano\nexp")
    x = np.arange(len(keys))
    vals = [pa["factorial_2x3"][k]["strict_oos_loss_mean"] for k in keys]
    cis = [pa["factorial_2x3"][k]["strict_oos_loss_ci95"] for k in keys]
    yerr = np.array([[v - lo for v, (lo, hi) in zip(vals, cis)], [hi - v for v, (lo, hi) in zip(vals, cis)]])
    cols = ["#d95f02", "#7570b3", "#2b8cbe", "#e6ab02", "#1b9e77", "#006d5b"]
    ax.bar(x, vals, 0.58, yerr=yerr, capsize=3, error_kw={"lw": 0.9, "ecolor": "#333333"}, color=cols)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls)
    ax.set_ylabel("Strict OOS loss (session-boot 95% CI)")
    ax.set_ylim(0, max(hi for _, hi in cis) * 1.18)
    ax.set_title(f"A. 2×3 Obs. Factorial (F={pa['obs_meta']['fano_fixed_combined']:.2f}, T=5.001 s)")

    # Panel B: B1 non-circular lag pre-test (Delta_s vs LOC_latency)
    ax = axes[0, 1]
    lats = np.asarray(b1["loc_latencies_s"], dtype=np.float64)
    dels = np.asarray(b1["deltas_s"], dtype=np.float64)
    ax.scatter(lats, dels, s=36, color="#1b9e77", alpha=0.85, edgecolors="#222222", lw=0.5, label="Sessions (n=21)")
    xl = np.linspace(float(np.min(lats)), float(np.max(lats)), 50)
    ax.plot(xl, b1["ols_intercept_s"] + b1["ols_slope_loc_latency"] * xl, color="#d95f02", lw=1.8, label=f"OLS slope={b1['ols_slope_loc_latency']:+.2f}±{b1['ols_se_loc_latency']:.2f}")
    ax.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax.set_xlabel("LOC latency = −drug_start_s (s)")
    ax.set_ylabel("Optimal Ce lag Δ_s (s, k_e0=0.456)")
    ax.set_title("B. B1 Non-Circular Lag Pre-Test (No Refit)")
    ax.legend(frameon=False, loc="best")

    # Panel C: 2 Hz-smoothed 42-bin Δcoh(f) (30-seed avg, non-peeked training fits)
    ax = axes[1, 0]
    fx = np.asarray(pc["freqs_hz"], dtype=np.float64)
    ax.plot(fx, pc["emp_heldout_dspec42"], color="#202124", lw=2.3, label="Empirical (held-out, harm.)")
    for mid, lbl, col, ls in (
        ("M0_indep", "M0 indep.", "#7f7f7f", ":"),
        ("M1d_ou_fast", f"M1d fast OU (τ={int(round(pc['models']['M1d_ou_fast']['params']['tau_ms']))} ms)", "#e6ab02", "--"),
        ("M1c_res_fit", f"M1c res. (f0={pc['models']['M1c_res_fit']['params']['f0_hz']:.1f} Hz, Q={pc['models']['M1c_res_fit']['params']['Q']:.2f})", "#1b9e77", "-"),
        ("M1e_detuned_high", "M1e detuned (2×f0)", "#d95f02", "-."),
    ):
        ax.plot(fx, pc["models"][mid]["pred_delta_coh_42bin"], color=col, lw=1.6, ls=ls, label=lbl)
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.2, 200.0)
    ax.set_ylim(-0.03, 0.17)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Δ coherence (2 Hz smoothed)")
    ax.set_title("C. Non-Peeked Generators (30-Seed Avg, 2 Hz Smooth)")
    ax.legend(frameon=False, loc="upper right", fontsize=6.4)

    # Panel D: In-band (0.5–4 Hz) seed-averaged RMSE with session-bootstrap 95% CIs
    ax = axes[1, 1]
    mids = ("M0_indep", "M1d_ou_fast", "M1c_res_fit", "M1e_detuned_low", "M1e_detuned_high")
    mlbls = ("M0\nindep", "M1d\nfast OU", "M1c\nres. fit", "M1e\n0.5×f0", "M1e\n2×f0")
    xm = np.arange(len(mids))
    rm = [pc["models"][m]["inband_rmse_seedavg"] for m in mids]
    rc = [pc["models"][m]["inband_rmse_session_ci95"] for m in mids]
    rerr = np.array([[v - lo for v, (lo, hi) in zip(rm, rc)], [hi - v for v, (lo, hi) in zip(rm, rc)]])
    ax.bar(xm, rm, 0.54, yerr=rerr, capsize=3, error_kw={"lw": 0.9, "ecolor": "#333333"}, color=["#7f7f7f", "#e6ab02", "#1b9e77", "#7570b3", "#d95f02"])
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls)
    ax.set_ylabel("In-band 0.5–4 Hz RMSE (session-boot 95% CI)")
    ax.set_ylim(0, max(hi for _, hi in rc) * 1.18)
    ax.set_title("D. In-Band Held-Out RMSE (Session-Boot CI, n=30 Seeds)")

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v6: Execution of Opus 5.6 Falsifiers (A, B1/B2, C)", fontsize=10.6, fontweight="bold")
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = RES_DIR / "fig15_v6_opus_falsifiers.png"
    fig.savefig(out)
    shutil.copy2(out, PAPER_FIG_DIR / out.name)
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
