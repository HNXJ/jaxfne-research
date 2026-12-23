"""Build Fixation v1 Figure 4: Survival/RMST, Three-Factor Learning, and Eligibility Window."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "fixation_boat" / "learning_survival_and_inference.json"
OUT_PATH = ROOT / "paper" / "_archive" / "jomission_fixation_v1" / "figures" / "fig_fixation_v1_plasticity_and_survival.png"


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), dpi=300)

    # Panel A: Kaplan-Meier Survival & RMST across motor noise sigma_u
    ax = axes[0]
    km_sweep = payload["survival_and_boundedness"]["km_noise_sweep"]
    palette = ["#0072B2", "#56B4E9", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#332288"]
    for idx, entry in enumerate(km_sweep):
        t = np.asarray(entry["curve_t_s"], dtype=float)
        s = np.asarray(entry["curve_S"], dtype=float)
        color = palette[idx % len(palette)]
        ls = "--" if abs(entry["sigma_u"] - 2.0) < 1e-9 else "-"
        label = rf"$\sigma_u={entry['sigma_u']:.1f}$ (RMST {entry['rmst_s']:.2f}s)"
        ax.step(t, s, where="post", lw=1.7, ls=ls, color=color, label=label)
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Fixation survival $\hat{S}(t)$")
    ax.set_title("A. Right-censored KM survival & RMST")
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", handlelength=1.4)

    # Panel B: Three-factor plasticity restoring gain trajectories
    ax = axes[1]
    conds = payload["three_factor_learning_mechanisms"]["conditions"]
    specs = [
        ("S4_rpe_homeostatic", "S4 RPE+Homeo (0.40s)", "#0072B2", "-", 2.0),
        ("S3_rpe_centered", "S3 RPE centered (0.40s)", "#56B4E9", "--", 1.5),
        ("S5_fast_stdp_20ms", "S5 Fast STDP (20ms)", "#E69F00", "-.", 1.6),
        ("S2_uncentered_hebbian", "S2 Uncentered Hebb", "#D55E00", "-", 1.5),
        ("S1_static", "S1 Static", "#7F7F7F", ":", 1.4),
        ("S6_case1_unsigned", "S6 Case 1 null", "#009E73", "--", 1.3),
        ("S7_case3_scalar", "S7 Case 3 null", "#CC79A7", ":", 1.3),
    ]
    for key, label, color, ls, lw in specs:
        curve = conds[key]["learning_curve"]
        ep = [pt["episode"] for pt in curve]
        kp = [pt["kp_eff"] for pt in curve]
        ax.plot(ep, kp, linestyle=ls, lw=lw, color=color, marker="o", ms=3.2, label=label)
    ax.axhline(0.0, color="#333333", lw=0.8, alpha=0.6)
    ax.set_xlabel("Episode")
    ax.set_ylabel(r"Effective restoring gain $k_{p,\mathrm{eff}}$")
    ax.set_title("B. Three-factor plasticity (Case 2 vs nulls)")
    ax.set_xlim(0, 125)
    ax.set_ylim(-0.11, 0.27)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.8)

    # Panel C: Two-sided eligibility window tau_e**
    ax = axes[2]
    elig = payload["eligibility_two_sided_window"]
    curve = elig["curve"]
    tau_e = np.asarray([pt["tau_e_s"] for pt in curve], dtype=float)
    lag_surv = np.asarray([pt["lag_survival"] for pt in curve], dtype=float)
    iti_bleed = np.asarray([pt["iti_bleed"] for pt in curve], dtype=float)
    net_eff = np.asarray([pt["net_clean_efficiency"] for pt in curve], dtype=float)
    w_lo, w_hi = elig["admissible_window_s"]
    tau_opt = elig["tau_e_double_star_exact_s"]
    j_opt = elig["j_clean_at_exact_opt"]

    ax.axvspan(w_lo, w_hi, color="#009E73", alpha=0.14, label=f"Admissible [{w_lo:.2f}, {w_hi:.2f}]s")
    ax.plot(tau_e, lag_surv, color="#56B4E9", lw=1.5, ls="--", label="Lag survival")
    ax.plot(tau_e, iti_bleed, color="#D55E00", lw=1.5, ls=":", label="ITI bleed-through")
    ax.plot(tau_e, net_eff, color="#0072B2", lw=2.0, label="Net clean efficiency")
    ax.axvline(tau_opt, color="#111111", lw=1.0, ls="-.")
    ax.plot(tau_opt, j_opt, marker="*", ms=8, color="#111111", zorder=5)
    ax.annotate(
        rf"$\tau_e^{{**}}={tau_opt:.2f}\,\mathrm{{s}}$",
        xy=(tau_opt, j_opt),
        xytext=(tau_opt * 1.45, j_opt - 0.14),
        arrowprops={"arrowstyle": "->", "lw": 0.8, "color": "#111111"},
        fontsize=7.6,
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Eligibility time constant $\tau_e$ (s)")
    ax.set_ylabel("Normalized weight / efficiency")
    ax.set_title("C. Two-sided eligibility window")
    ax.set_xlim(5e-3, 5.0)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="center left", frameon=False, handlelength=1.5)

    fig.tight_layout(w_pad=1.6)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
