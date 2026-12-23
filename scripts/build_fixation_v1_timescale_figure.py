"""Build Figure 10 for Fixation v1: 3x3 reward- vs eligibility-timescale factorial at k_v=0.0 vs CARE LQR."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/stage1_timescale_factorial_2025.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_timescale_factorial.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    lqr = data["normative_lqr_reference"]
    arms = data["factorial_3x3_arms"]

    rew_modes = ["lyap_av1p0", "lyap_av0p15", "task_integral"]
    rew_labels = ["Lyap (a_v=1.0)", "Lyap (a_v=0.15)", "Task Integral"]
    taus = [0.15, 0.40, 0.80]
    tau_labels = ["0.15 s", "0.40 s", "0.80 s"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # Panel A: 3x3 Heatmap of Normative Integrated Cost J (vs CARE LQR J*)
    j_mat = np.zeros((3, 3), dtype=np.float64)
    eig_mat = np.zeros((3, 3), dtype=np.float64)
    for i, rm in enumerate(rew_modes):
        for j, te in enumerate(taus):
            k = f"{rm}__tau_{str(te).replace('.', 'p')}"
            j_mat[i, j] = float(arms[k]["normative_J_mean"])
            eig_mat[i, j] = float(arms[k]["final_jacobian"]["max_real_eig_kv0"])

    im = axes[0, 0].imshow(j_mat, cmap="YlOrRd", aspect="auto", vmin=200.0, vmax=530.0)
    for i in range(3):
        for j in range(3):
            axes[0, 0].text(
                j, i, f"J={j_mat[i, j]:.1f}\neig={eig_mat[i, j]:+.2f}",
                ha="center", va="center", fontsize=8.0, fontweight="bold",
                color="white" if j_mat[i, j] > 380 else "#111111",
            )
    axes[0, 0].set_xticks(range(3), tau_labels)
    axes[0, 0].set_yticks(range(3), rew_labels)
    axes[0, 0].set_xlabel("Eligibility Timescale tau_e")
    axes[0, 0].set_title(f"A: 3x3 Normative Cost J (CARE LQR J*={lqr['normative_J_mean']:.1f})", fontsize=9.2, fontweight="bold")
    fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04, label="Normative J")

    # Panel B: Final (kp_iso, kd_iso) Parameter Space vs CARE LQR (kp*, kd*)
    cols = {"lyap_av1p0": "#1565c0", "lyap_av0p15": "#2e7d32", "task_integral": "#d84315"}
    markers = {0.15: "o", 0.40: "s", 0.80: "^"}
    axes[0, 1].axvline(0.0, color="#555555", lw=0.9, ls="--")
    axes[0, 1].axhline(-0.5, color="#888888", lw=0.9, ls=":")
    axes[0, 1].fill_between([0.0, 1.2], -0.5, 2.1, color="#e8f5e9", alpha=0.50)
    # LQR star
    axes[0, 1].scatter([lqr["kp_star"]], [lqr["kd_star"]], s=170, marker="*", color="#ffb300", edgecolors="k", zorder=6, label=f"CARE LQR (kp*={lqr['kp_star']:.2f}, kd*={lqr['kd_star']:.2f})")
    for i, rm in enumerate(rew_modes):
        for j, te in enumerate(taus):
            k = f"{rm}__tau_{str(te).replace('.', 'p')}"
            fj = arms[k]["final_jacobian"]
            lbl = f"{rew_labels[i]}" if j == 0 else None
            axes[0, 1].scatter([fj["kp_iso"]], [fj["kd_iso"]], s=75, color=cols[rm], marker=markers[te], edgecolors="k", zorder=4, label=lbl)
            axes[0, 1].text(fj["kp_iso"] + 0.02, fj["kd_iso"] + 0.03, f"{te}s", fontsize=7.2, color=cols[rm])
    axes[0, 1].set_xlim(-0.55, 1.15)
    axes[0, 1].set_ylim(-0.45, 2.0)
    axes[0, 1].set_xlabel("Final Restoring Stiffness k_p (s^-2)")
    axes[0, 1].set_ylabel("Final Velocity Damping k_d (s^-1)")
    axes[0, 1].set_title("B: Learned (k_p, k_d) vs CARE LQR Optimum (k_v=0.0)", fontsize=9.2, fontweight="bold")
    axes[0, 1].legend(fontsize=7.4, frameon=True, loc="lower right")
    axes[0, 1].grid(alpha=0.25)

    # Panel C: Trajectory of max_real_eig(t) Across Training for tau_e = 0.80 s (Showing Transient Stabilization)
    for rm, rlbl in zip(rew_modes, rew_labels):
        k = f"{rm}__tau_0p8"
        snaps = arms[k]["snapshots"]
        eps = [s["episode"] for s in snaps]
        eigs = [s["max_real_eig_kv0"] for s in snaps]
        axes[1, 0].plot(eps, eigs, "o-", color=cols[rm], lw=1.9, ms=4.0, label=f"{rlbl} (tau_e=0.80 s)")
    axes[1, 0].axhline(0.0, color="#111111", lw=0.9, ls="--", label="Stability boundary")
    axes[1, 0].axhline(lqr["max_real_eig"], color="#ffb300", lw=1.5, ls=":", label=f"CARE LQR ({lqr['max_real_eig']:.2f} s^-1)")
    axes[1, 0].set_xlabel("Training Episode (seed 2025, k_v = 0.0)")
    axes[1, 0].set_ylabel("Worst Closed-Loop max Re(lambda) (s^-1)")
    axes[1, 0].set_title("C: Spectral Abscissa Evolution at tau_e = 0.80 s", fontsize=9.2, fontweight="bold")
    axes[1, 0].legend(fontsize=7.3, frameon=True, loc="upper left")
    axes[1, 0].grid(alpha=0.25)

    # Panel D: Behavioral Acquisition & Sustained Fixation at k_v = 0.0
    keys_ordered = [f"{rm}__tau_{str(te).replace('.', 'p')}" for rm in rew_modes for te in taus]
    short_x = [f"{r_short}\n{te}s" for r_short in ("av1.0", "av0.15", "TaskJ") for te in taus]
    acq = [float(arms[k]["acquisition_rate"]) for k in keys_ordered]
    sust = [float(arms[k]["sustained_fixation_rate"]) for k in keys_ordered]
    xd = np.arange(len(keys_ordered))
    w = 0.36
    axes[1, 1].bar(xd - w / 2, acq, width=w, color="#1565c0", label="Acquisition")
    axes[1, 1].bar(xd + w / 2, sust, width=w, color="#2e7d32", label="Sustained (1.0 s)")
    axes[1, 1].set_xticks(xd, short_x, fontsize=7.5)
    axes[1, 1].set_ylim(0.0, 0.25)
    axes[1, 1].set_ylabel("Behavioral Rate (k_v = 0.0)")
    axes[1, 1].set_title("D: Autonomous k_v=0.0 Fixation (CARE LQR sust = 1.00)", fontsize=9.2, fontweight="bold")
    axes[1, 1].legend(fontsize=7.6, frameon=True, loc="upper right")
    axes[1, 1].grid(alpha=0.25, axis="y")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
