#!/usr/bin/env python3
"""Build closed-loop stability, symmetry-breaking, and statistical qualification figure for Fixation v1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
THEORY_JSON = ROOT / "results/fixation_boat/closed_loop_theory_and_qualification.json"
OUT_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_closed_loop_theory.png"


def _check_text_overlaps(fig: plt.Figure) -> int:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for txt in ax.texts:
            if not txt.get_text().strip():
                continue
            boxes.append(txt.get_window_extent(renderer=renderer))
    overlaps = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                overlaps += 1
    return overlaps


def main() -> int:
    data = json.loads(THEORY_JSON.read_text(encoding="utf-8"))
    grid = data["stability"]["stability_grid"]
    kps = sorted({row["kp"] for row in grid})
    kds = sorted({row["kd"] for row in grid})
    tau_mat = np.zeros((len(kds), len(kps)), dtype=np.float64)
    for row in grid:
        i = kds.index(row["kd"])
        j = kps.index(row["kp"])
        tau_mat[i, j] = row["critical_delay_s"]

    elig_curve = data["eligibility_credit_assignment"]["curve"]
    taus = [r["tau_e_s"] for r in elig_curve]
    surv = [r["lag_survival_exp"] for r in elig_curve]
    eff = [r["credit_efficiency"] for r in elig_curve]

    stat = data["statistical_qualification"]
    deltas = [r["delta"] for r in stat["power_curve"]]
    powers = [r["power"] for r in stat["power_curve"]]

    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "legend.fontsize": 7.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)

    # Panel A: Critical loop delay tau_max(Kp, Kd)
    ax = axes[0]
    im = ax.imshow(tau_mat, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(kps)))
    ax.set_xticklabels([f"{k:.1f}" for k in kps])
    ax.set_yticks(range(len(kds)))
    ax.set_yticklabels([f"{k:.1f}" for k in kds])
    ax.set_xlabel("Proportional gain K_p")
    ax.set_ylabel("Derivative damping K_d")
    ax.set_title("A. Delayed Loop Stability Boundary (tau_max, s)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("tau_max (s)")
    # Mark nominal (kp=1.5, kd=1.2)
    ax.plot(kps.index(1.5), kds.index(1.2), marker="*", color="#ff4444", ms=9, mec="white")
    ax.text(0.04, 0.88, f"Nominal tau_max={data['stability']['nominal_critical_delay_s']:.3f}s",
            transform=ax.transAxes, fontsize=7.2, color="white", fontweight="bold")

    # Panel B: Eligibility lag survival & Case 3 symmetry breaking
    ax = axes[1]
    ax.semilogx(taus, surv, color="#1f77b4", lw=2.0, label="Lag survival exp(-tau_loop/tau_e)")
    ax.semilogx(taus, eff, color="#2ca02c", lw=2.0, ls="--", label="Credit efficiency I_eff(tau_e)")
    ax.axvline(data["eligibility_credit_assignment"]["optimal_tau_e_s"], color="#d62728", ls=":", lw=1.3,
               label=f"Optimal tau_e* = {data['eligibility_credit_assignment']['optimal_tau_e_s']:.2f}s")
    ax.set_xlabel("Eligibility time constant tau_e (s)")
    ax.set_ylabel("Normalized efficiency")
    ax.set_ylim(0.0, 1.12)
    ax.set_title("B. Eligibility Lag & Case 3 Symmetry Breaking")
    ax.legend(loc="lower right", frameon=False)
    ax.text(0.04, 0.72, "Case 3 acquisition (k=0):\nMemoryless = 0%\nActive probe = 100%",
            transform=ax.transAxes, fontsize=7.2, color="#222222")

    # Panel C: Statistical Power & MDE Qualification
    ax = axes[2]
    ax.plot(deltas, powers, marker="o", color="#4c72b0", lw=2.0, label="Power (n=20, m=7 Holm)")
    ax.axhline(0.80, color="#555555", ls="--", lw=1.1, label="80% power target")
    ax.axvline(stat["mde_80pct_power"], color="#d62728", ls=":", lw=1.3,
               label=f"MDE_80 = {stat['mde_80pct_power']:.3f}")
    ax.set_xlabel("True paired effect size Delta (sigma=0.20)")
    ax.set_ylabel("Empirical rejection probability")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("C. Statistical Qualification (seed 2025)")
    ax.legend(loc="lower right", frameon=False)
    ax.text(0.05, 0.85, f"Global null FWER = {stat['empirical_fwer_under_global_null']:.3f}\n(seed 2026 locked)",
            transform=ax.transAxes, fontsize=7.2, color="#222222")

    fig.tight_layout()
    overlaps = _check_text_overlaps(fig)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"FIXATION_V1_THEORY_FIG_PASS: out={OUT_PNG} overlaps={overlaps}")
    return 0 if overlaps == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
