"""Build LANSA v2 Figure 6: Coherence Attainability, Cross-Area Heterogeneity, and Kirchhoff Non-Uniqueness."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "anatomy" / "lansa_heterogeneity_and_coherence.json"
OUT_PATH = ROOT / "paper" / "_archive" / "jomission_lansa_v2" / "figures" / "fig_v2_t4_attainability_and_heterogeneity.png"


def main() -> None:
    payload = json.loads(DATA_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), dpi=300)

    # Panel A: Coherence attainability across 11 cortical areas
    ax = axes[0]
    areas_dict = payload["coherence_attainability_gamma_0p20"]["per_area"]
    areas = list(areas_dict.keys())
    r_inc = np.asarray([areas_dict[a]["r_incoherent"] for a in areas], dtype=float)
    r_max = np.asarray([areas_dict[a]["r_max"] for a in areas], dtype=float)
    tiers = [areas_dict[a]["tier"] for a in areas]
    tier_colors = {
        "INCOHERENT_PASS": "#009E73",
        "PHYS_COHERENCE_PASS": "#0072B2",
        "EXTREME_COHERENCE_ONLY": "#E69F00",
        "UNATTAINABLE": "#D55E00",
    }

    y = np.arange(len(areas))
    for i in range(len(areas)):
        c = tier_colors[tiers[i]]
        if r_max[i] < 0.47:
            ax.text(0.474, y[i], rf"$\leftarrow r_{{\max}}={r_max[i]:.2f}$", color=c, va="center", fontsize=7.0)
        else:
            ax.plot([r_inc[i], r_max[i]], [y[i], y[i]], color=c, lw=2.0, zorder=2)
            ax.scatter(r_inc[i], y[i], color="#555555", s=22, zorder=3, marker="o")
            ax.scatter(r_max[i], y[i], color=c, s=30, zorder=4, marker="D")

    ax.axvline(0.60, color="#111111", ls="--", lw=1.0, label="Gate threshold (0.60)")
    ax.set_yticks(y)
    ax.set_yticklabels(areas)
    ax.invert_yaxis()
    ax.set_xlabel(r"Spectrolaminar match $r$ ($\gamma = 0.20$)")
    ax.set_title(r"A. Coherence attainability ($\xi \in [-1, 0]$)")
    ax.set_xlim(0.47, 0.725)
    ax.grid(axis="x", alpha=0.25, lw=0.6)

    for tier, label in [
        ("INCOHERENT_PASS", "Incoherent pass (4)"),
        ("PHYS_COHERENCE_PASS", r"Phys. $|\xi|\leq 0.40$ (2)"),
        ("EXTREME_COHERENCE_ONLY", "Extreme only (3)"),
        ("UNATTAINABLE", "Unattainable (2)"),
    ]:
        ax.scatter([], [], color=tier_colors[tier], marker="D", s=28, label=label)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", handletextpad=0.4)

    # Panel B: 1-DOF area-adapted sink vs fixed z_snk=0.30 mm + 8-area regression summary
    ax = axes[1]
    sweep = payload["finite_sweep_1dof_area_adapted_sink"]["per_area"]
    r_adapt = np.asarray([sweep[a]["r_incoherent_adapted"] for a in areas], dtype=float)
    z_best = [sweep[a]["best_z_snk_mm"] for a in areas]
    y2 = np.arange(len(areas))
    ax.scatter(r_inc, y2, color="#7F7F7F", s=26, label=r"Fixed $z_{\mathrm{snk}}=0.30\,$mm", zorder=3)
    ax.scatter(r_adapt, y2, color="#0072B2", marker="^", s=34, label="1-DOF area-adapted", zorder=4)
    for i in range(len(areas)):
        if r_adapt[i] > r_inc[i] + 1e-4:
            ax.plot([r_inc[i], r_adapt[i]], [y2[i], y2[i]], color="#0072B2", lw=1.4, zorder=2)
            ax.text(r_adapt[i] + 0.004, y2[i], f"{z_best[i]:.2f} mm", va="center", fontsize=6.6, color="#0072B2")
    ax.axvline(0.60, color="#111111", ls="--", lw=1.0)
    ax.set_yticks(y2)
    ax.set_yticklabels(areas)
    ax.invert_yaxis()
    ax.set_xlabel(r"Incoherent match $r_{\mathrm{incoh}}$")
    ax.set_title("B. 1-DOF sink adaptation (4/11 pass)")
    ax.set_xlim(0.49, 0.65)
    ax.grid(axis="x", alpha=0.25, lw=0.6)

    het = payload["heterogeneity_regression_8_unambiguous_areas"]
    sst_r = het["measured_chen2023_SST_over_PV"]["pearson_r"]
    sst_p = het["measured_chen2023_SST_over_PV"]["pearson_p"]
    e_r = het["measured_chen2023_E_fraction"]["pearson_r"]
    ax.text(
        0.494, 4.9,
        f"8-area OLS (7A quar.):\nSST/PV $r={sst_r:.2f}$ ($p={sst_p:.2f}$)\nE frac $r={e_r:.2f}$",
        fontsize=6.7,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )
    ax.legend(loc="lower right", frameon=False, handletextpad=0.3)

    # Panel C: Kirchhoff non-uniqueness (LFP potential vs 1D CSD second diff)
    ax = axes[2]
    knu = payload["kirchhoff_non_uniqueness"]
    depths = np.asarray(knu["z_mm"], dtype=float)
    depths_csd = depths[1:-1]
    v_a = np.asarray(knu["v_A_nV"], dtype=float)
    v_b = np.asarray(knu["v_B_nV"], dtype=float)
    csd_a = np.asarray(knu["csd_A"], dtype=float)
    csd_b = np.asarray(knu["csd_B"], dtype=float)

    v_a_n = v_a / max(np.max(np.abs(v_a)), 1e-12)
    v_b_n = v_b / max(np.max(np.abs(v_b)), 1e-12)
    csd_a_n = csd_a / max(np.max(np.abs(csd_a)), 1e-12)
    csd_b_n = csd_b / max(np.max(np.abs(csd_b)), 1e-12)

    ax.plot(v_a_n, depths, color="#0072B2", lw=1.8, label=f"LFP V: A solid, B dashed (r={knu['lfp_potential_corr']:.2f})")
    ax.plot(v_b_n, depths, color="#56B4E9", lw=1.6, ls="--")
    ax.plot(csd_a_n, depths_csd, color="#D55E00", lw=1.6, label=f"1D CSD: A solid, B dotted (r={knu['csd_second_diff_corr']:.2f})")
    ax.plot(csd_b_n, depths_csd, color="#E69F00", lw=1.5, ls=":")
    ax.axvline(0.0, color="#333333", lw=0.7, alpha=0.5)
    ax.invert_yaxis()
    ax.set_xlabel("Normalized amplitude (a.u.)")
    ax.set_ylabel("Cortical depth relative to L4 (mm)")
    ax.set_title("C. Kirchhoff non-uniqueness (0.0 pA residual)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout(w_pad=1.5)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
