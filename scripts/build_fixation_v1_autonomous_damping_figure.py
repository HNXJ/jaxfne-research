"""Build Figure 9 for Fixation v1: isolated S3 curl/anisotropy counterfactuals & autonomous k_v=0 restoring-dissipative control."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results/fixation_boat/stage1_autonomous_damping_study_2025.json"
OUT_PATH = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_autonomous_damping.png"


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    p1 = data["part1_isolated_s3_counterfactuals"]
    p2 = data["part2_autonomous_damping_kv0_arms"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), constrained_layout=True)

    # Panel A: Isolated S3 Curl vs Anisotropy Counterfactuals & Energy Growth
    cf_order = [
        ("S3_raw", "S3 raw"),
        ("S3_cross_axis_zeroed", "Curl=0\n(aniso kept)"),
        ("S3_anisotropy_removed_only", "Aniso~0\n(curl kept)"),
        ("S3_cross_axis_zeroed_gain_matched", "Curl=0\n(S4 gain)"),
        ("S3_isotropic_sym", "Isotropic\nsym"),
        ("S4_raw", "S4 raw"),
    ]
    x = np.arange(len(cf_order))
    w = 0.36
    sust = [float(p1[k]["sustained_fixation_rate"]) for k, _ in cf_order]
    egrow = [float(p1[k]["energy_budget"]["frac_net_energy_growth"]) for k, _ in cf_order]
    axes[0, 0].bar(x - w / 2, sust, width=w, color="#1565c0", label="Sustained Fixation")
    axes[0, 0].bar(x + w / 2, egrow, width=w, color="#d84315", label="Net Energy Growth P(dE_lin>0)")
    axes[0, 0].set_xticks(x, [lbl for _, lbl in cf_order], fontsize=7.8)
    axes[0, 0].set_ylim(0.0, 1.15)
    axes[0, 0].set_ylabel("Rate / Step Fraction")
    axes[0, 0].set_title("A: Isolated S3 Curl vs Anisotropy Counterfactuals (k_v=1.2)", fontsize=9.2, fontweight="bold")
    axes[0, 0].legend(fontsize=7.6, frameon=True, loc="upper right")
    axes[0, 0].grid(alpha=0.25, axis="y")

    # Panel B: Jacobian Training Trajectories kd(t) & kp(t) at k_v = 0.0
    arm_styles = [
        ("A0_baseline_rprog_unconstrained", "A0: R_prog (kd=-1.30)", "#c62828", "--"),
        ("A2_H2_decorr_starts", "A2: H2 decorr (kd=+0.17)", "#ef6c00", ":"),
        ("A1_H1_lyap_modulator", "A1: H1 Lyap (kd=+1.48)", "#1565c0", "-"),
        ("A3_H1_H2_lyap_decorr", "A3: H1+H2 (kd=+1.13)", "#6a1b9a", "-."),
        ("A4_H1_H3_lyap_axis_segregated", "A4: H1+H3 (kd=+1.48)", "#00838f", "-"),
        ("A5_H1_H2_H3_combined", "A5: H1+H2+H3 (kd=+1.76)", "#2e7d32", "-"),
    ]
    for ak, lbl, col, ls in arm_styles:
        snaps = p2[ak]["snapshots"]
        eps = [s["episode"] for s in snaps]
        kds = [s["kd_iso"] for s in snaps]
        axes[0, 1].plot(eps, kds, ls=ls, color=col, lw=1.9, marker="o", ms=3.5, label=lbl)
    axes[0, 1].axhline(0.0, color="#222222", lw=0.9, ls="--")
    axes[0, 1].set_xlabel("Training Episode (seed 2025, k_v = 0.0)")
    axes[0, 1].set_ylabel("Effective Velocity Damping k_d (s^-1)")
    axes[0, 1].set_title("B: Learned Velocity Damping k_d(t) Across Training (k_v=0.0)", fontsize=9.2, fontweight="bold")
    axes[0, 1].legend(fontsize=7.3, frameon=True, loc="lower left", ncol=2)
    axes[0, 1].set_ylim(-1.6, 2.1)
    axes[0, 1].grid(alpha=0.25)

    # Panel C: Final (kp_iso, kd_iso) Stability Plane at k_v = 0.0
    kp_grid = np.linspace(-0.4, 0.5, 100)
    axes[1, 0].axvline(0.0, color="#555555", lw=0.9, ls="--", label="k_p = 0")
    axes[1, 0].axhline(-0.5, color="#888888", lw=0.9, ls=":", label="beta + k_d = 0 (k_d = -0.5)")
    axes[1, 0].fill_between([0.0, 0.5], -0.5, 2.1, color="#e8f5e9", alpha=0.55, label="Linearly Stable (k_p>0, beta+k_d>0)")
    for ak, lbl, col, _ in arm_styles:
        fj = p2[ak]["final_jacobian"]
        short = ak.split("_")[0]
        axes[1, 0].scatter([fj["kp_iso"]], [fj["kd_iso"]], s=95, color=col, edgecolors="k", zorder=4)
        dx = 0.015 if fj["kp_iso"] < 0.22 else -0.095
        dy = 0.07 if ak != "A1_H1_lyap_modulator" else -0.16
        axes[1, 0].text(fj["kp_iso"] + dx, fj["kd_iso"] + dy, f"{short} (curl={fj['curl_K']:.2f})", fontsize=7.6, color=col, fontweight="bold")
    axes[1, 0].set_xlim(-0.38, 0.42)
    axes[1, 0].set_ylim(-1.6, 2.05)
    axes[1, 0].set_xlabel("Final Restoring Stiffness k_p (s^-2)")
    axes[1, 0].set_ylabel("Final Velocity Damping k_d (s^-1)")
    axes[1, 0].set_title("C: Final (k_p, k_d) Stability Plane & Curl at k_v=0.0", fontsize=9.2, fontweight="bold")
    axes[1, 0].legend(fontsize=7.3, frameon=True, loc="lower left")
    axes[1, 0].grid(alpha=0.25)

    # Panel D: Closed-Loop Eigenvalue vs Effective Damping Ratio & Capacity Trade-Off
    arm_keys = [ak for ak, _, _, _ in arm_styles]
    short_lbls = [ak.split("_")[0] for ak in arm_keys]
    max_eigs = [float(p2[ak]["final_jacobian"]["max_real_eig_kv0"]) for ak in arm_keys]
    cols_d = [col for _, _, col, _ in arm_styles]
    xd = np.arange(len(arm_keys))
    bars = axes[1, 1].bar(xd, max_eigs, width=0.55, color=cols_d, edgecolor="k", lw=0.6)
    axes[1, 1].axhline(0.0, color="#111111", lw=1.0, ls="--")
    for b, ak in zip(bars, arm_keys):
        fj = p2[ak]["final_jacobian"]
        val = fj["max_real_eig_kv0"]
        va = "bottom" if val >= 0 else "top"
        off = 0.03 if val >= 0 else -0.04
        axes[1, 1].text(b.get_x() + b.get_width() / 2, val + off, f"{val:+.3f}\n(acq={p2[ak]['acquisition_rate']:.2f})", ha="center", va=va, fontsize=7.3)
    axes[1, 1].set_xticks(xd, short_lbls, fontsize=8.4)
    axes[1, 1].set_ylim(-0.35, 1.32)
    axes[1, 1].set_ylabel("Worst Closed-Loop max Re(lambda) (s^-1)")
    axes[1, 1].set_title("D: Linear Stability vs Overdamped Settling (k_v=0.0)", fontsize=9.2, fontweight="bold")
    axes[1, 1].grid(alpha=0.25, axis="y")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220)
    plt.close(fig)
    print(f"WROTE {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
