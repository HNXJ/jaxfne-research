"""Build Figure 11 for Fixation v1: learning-dynamics vector field, common-mode nullspace, and symmetry breaking."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/stage1_learning_dynamics_forensics_2025.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_learning_dynamics.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    pa = data["part_a_all_15_sealed_arms"]
    pb = data["part_b_episode_wise_replays"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # Panel A: Episode-by-episode theta_n = (kp_w, kd_w) trajectory in stability plane
    axes[0, 0].axvline(0.0, color="#555555", lw=0.9, ls="--")
    axes[0, 0].axhline(-0.5, color="#888888", lw=0.9, ls=":")
    axes[0, 0].fill_between([0.0, 0.50], -0.5, 0.70, color="#e8f5e9", alpha=0.50, label="Local stability (kp>0, kd>-0.5)")
    for ak, lbl, col in (
        ("lyap_av0p15__tau_0p8", "lyap_av0p15 (tau_e=0.80s)", "#2e7d32"),
        ("A5_H1_H2_H3_combined", "A5 (lyap_av1p0, tau_e=0.40s)", "#1565c0"),
    ):
        recs = pb[ak]["episode_records"]
        kps = np.array([r["kp_eff_w"] for r in recs])
        kds = np.array([r["kd_eff_w"] for r in recs])
        axes[0, 0].plot(kps, kds, "-", color=col, lw=1.3, alpha=0.85, label=lbl)
        # Quiver every 10 episodes
        idx = np.arange(0, len(kps) - 1, 10)
        axes[0, 0].quiver(kps[idx], kds[idx], kps[idx + 1] - kps[idx], kds[idx + 1] - kds[idx], angles="xy", scale_units="xy", scale=0.35, color=col, width=0.004, alpha=0.75)
        axes[0, 0].scatter([kps[0]], [kds[0]], s=55, marker="o", color="white", edgecolors=col, zorder=5)
        axes[0, 0].scatter([kps[-1]], [kds[-1]], s=75, marker="X", color=col, edgecolors="k", zorder=6)
    axes[0, 0].set_xlim(-0.18, 0.45)
    axes[0, 0].set_ylim(-0.35, 0.65)
    axes[0, 0].set_xlabel("Weight-Space Restoring Gain kp_w")
    axes[0, 0].set_ylabel("Weight-Space Damping Gain kd_w")
    axes[0, 0].set_title("A: Episode-Wise Learning Trajectory theta_n (ep 0->120)", fontsize=9.2, fontweight="bold")
    axes[0, 0].legend(fontsize=7.4, frameon=True, loc="lower left")
    axes[0, 0].grid(alpha=0.25)

    # Panel B: Common-mode nullspace fraction across 9 factorial arms
    tsf_keys = [k for k in sorted(pa["per_arm"].keys()) if k.startswith("tsf::")]
    short_lbl = [k.replace("tsf::", "").replace("__tau_", "\n").replace("lyap_", "").replace("task_integral", "TaskJ").replace("p", ".") for k in tsf_keys]
    cm_pos = [100.0 * pa["per_arm"][k]["cm_frac_pos"] for k in tsf_keys]
    cm_vel = [100.0 * pa["per_arm"][k]["cm_frac_vel"] for k in tsf_keys]
    xb = np.arange(len(tsf_keys))
    w = 0.36
    axes[0, 1].bar(xb - w / 2, cm_pos, width=w, color="#d84315", label="Position Weights (% Common-Mode)")
    axes[0, 1].bar(xb + w / 2, cm_vel, width=w, color="#1565c0", label="Velocity Weights (% Common-Mode)")
    axes[0, 1].axhline(100.0 * pa["aggregate_common_mode_fractions"]["mean_cm_frac_total"], color="#222222", lw=1.1, ls="--", label=f"15-Arm Mean Total ({100*pa['aggregate_common_mode_fractions']['mean_cm_frac_total']:.1f}%)")
    axes[0, 1].set_xticks(xb, short_lbl, fontsize=7.2)
    axes[0, 1].set_ylim(0, 112)
    axes[0, 1].set_ylabel("Nullspace Energy Fraction (%)")
    axes[0, 1].set_title("B: Common-Mode Nullspace Energy ||W_cm||^2 / ||W||^2", fontsize=9.2, fontweight="bold")
    axes[0, 1].legend(fontsize=7.3, frameon=True, loc="lower right")
    axes[0, 1].grid(alpha=0.25, axis="y")

    # Panel C: Half-space restoring weights in lyap_av0p15__tau_0p8 showing absorbing zero & symmetry breaking
    recs_l = pb["lyap_av0p15__tau_0p8"]["episode_records"]
    eps = [r["episode"] for r in recs_l]
    for wkey, lbl, col, ls in (
        ("W_negx_pospx", "-x <- +px (hits 0 at ep 97)", "#c62828", "-"),
        ("W_posx_negpx", "+x <- -px", "#ef6c00", "--"),
        ("W_negy_pospy", "-y <- +py", "#1565c0", "-"),
        ("W_posy_negpy", "+y <- -py (hits 0 at ep 58)", "#6a1b9a", ":"),
    ):
        vals = [r["restoring_halfspace_weights"][wkey] for r in recs_l]
        axes[1, 0].plot(eps, vals, ls=ls, color=col, lw=1.8, label=lbl)
    axes[1, 0].axvline(97, color="#c62828", lw=0.9, ls="--", alpha=0.6)
    axes[1, 0].set_xlabel("Training Episode (lyap_av0p15__tau_0p8)")
    axes[1, 0].set_ylabel("Restoring Synaptic Weight")
    axes[1, 0].set_title("C: Opponent Half-Space Symmetry Breaking & Zero Clipping", fontsize=9.2, fontweight="bold")
    axes[1, 0].legend(fontsize=7.3, frameon=True, loc="upper left")
    axes[1, 0].grid(alpha=0.25)

    # Panel D: Unannealed per-episode ||Delta W_n||_F and Peclet ratios
    for ak, lbl, col in (
        ("lyap_av0p15__tau_0p8", "lyap_av0p15_0p8 (Pe_kp=0.044, Pe_kd=0.081)", "#2e7d32"),
        ("A5_H1_H2_H3_combined", "A5_combined (Pe_kp=0.014, Pe_kd=0.143)", "#1565c0"),
    ):
        recs = pb[ak]["episode_records"][1:]
        axes[1, 1].plot([r["episode"] for r in recs], [r["update_norm_fro"] for r in recs], color=col, lw=1.3, alpha=0.85, label=lbl)
    axes[1, 1].set_xlabel("Training Episode")
    axes[1, 1].set_ylabel("Per-Episode Weight Step ||Delta W_n||_F")
    axes[1, 1].set_title("D: Unannealed Diffusion Step Norm (Pe << 1)", fontsize=9.2, fontweight="bold")
    axes[1, 1].legend(fontsize=7.3, frameon=True, loc="upper right")
    axes[1, 1].grid(alpha=0.25)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
