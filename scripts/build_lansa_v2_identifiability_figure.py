"""Build LANSA v2 Figure 7: Exact vs. Ill-Conditioned Non-Identifiability, Propagated Noise Covariance, and Constraint Funnel."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ID_PATH = ROOT / "results/anatomy/lansa_identifiability_and_constraints.json"
NOISE_PATH = ROOT / "results/anatomy/lansa_noise_and_identifiability.json"
OUT_PATH = ROOT / "paper/_archive/jomission_lansa_v2/figures/fig_v2_identifiability_and_joint_constraints.png"


def main() -> None:
    id_data = json.loads(ID_PATH.read_text(encoding="utf-8"))
    ns_data = json.loads(NOISE_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.3,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=300)

    # Panel A: Exact non-identifiability vs. ill-conditioned SVD decay
    ax = axes[0]
    ni = id_data["kirchhoff_lfp_nonidentifiability"]
    ex = ns_data["exact_vs_illconditioned"]
    s_lfp = np.asarray(ni["singular_values_lfp_norm"], dtype=float)
    s_csd = np.asarray(ni["singular_values_csd_norm"], dtype=float)
    ax.semilogy(np.arange(1, len(s_lfp) + 1), s_lfp, color="#0072B2", lw=1.9, marker="o", ms=3.2,
                label=rf"$A_{{\mathrm{{LFP}}}}$ rank 20 ($\kappa={ex['A_LFP_matched']['kappa']:.1f}$)")
    ax.semilogy(np.arange(1, len(s_csd) + 1), s_csd, color="#D55E00", lw=1.9, marker="s", ms=3.2,
                label=rf"$A_{{\mathrm{{CSD}}}}$ 19-D range ($\kappa={ex['A_CSD_interior']['kappa_19d_range']:.1f}$)")
    ax.set_xlabel("Kirchhoff mode index $k$")
    ax.set_ylabel(r"Normalized singular value $\sigma_k / \sigma_1$")
    ax.set_title("A. Ill-conditioning vs. exact nullspace")
    ax.set_xlim(0.5, 20.5)
    ax.set_ylim(1e-3, 1.4)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    u_dim = ex["A_LFP_underdetermined"]["nullspace_dim"]
    u_norm = ex["A_LFP_underdetermined"]["silent_lfp_norm"]
    ax.text(
        0.97, 0.96,
        f"Exact nullspaces:\n"
        f"Sub-grid 21x40: dim ker={u_dim}\n"
        f"($\\|K_{{\\mathrm{{LFP}}}} I_{{\\mathrm{{null}}}}\\|={u_norm:.1e}$)\n"
        f"$A_{{\\mathrm{{CSD}}}}$ 19x20: dim ker=1",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    # Panel B: Propagated LFP noise covariance (whitened DPI vs. unwhitened SNR ratio)
    ax = axes[1]
    pn = ns_data["propagated_lfp_noise"]
    sw = pn["noise_sweep"]
    ells = np.asarray([r["corr_length_mm"] for r in sw], dtype=float)
    dpi_r = np.asarray([r["dpi_ratio_csd_over_lfp_whitened"] for r in sw], dtype=float)
    raw_r = np.asarray([r["raw_ratio_csd_over_lfp"] for r in sw], dtype=float)
    ell_star = pn["crossover_corr_length_mm"]

    ax.plot(ells, dpi_r, color="#009E73", lw=1.9, marker="^", ms=4.0, label=r"Whitened $\mathrm{SNR}_{\mathrm{CSD}}/\mathrm{SNR}_{\mathrm{LFP}}$ (DPI $\leq 1$)")
    ax.plot(ells, raw_r, color="#D55E00", lw=1.9, marker="o", ms=4.0, label=r"Unwhitened $\mathrm{SNR}_{\mathrm{CSD}}/\mathrm{SNR}_{\mathrm{LFP}}$")
    ax.axhline(1.0, color="#111111", ls="--", lw=1.0)
    if ell_star is not None:
        ax.axvline(ell_star, color="#555555", ls=":", lw=1.1)
        ax.text(ell_star + 0.02, 0.55, rf"$\ell_c^*={ell_star:.2f}$ mm", fontsize=7.0, color="#333333")
    ax.set_xlabel(r"LFP spatial noise correlation length $\ell_c$ (mm)")
    ax.set_ylabel("CSD / LFP discrimination SNR ratio")
    ax.set_title("B. Propagated LFP noise covariance")
    ax.set_xlim(-0.02, 0.83)
    ax.set_ylim(0.30, 2.15)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90, edgecolor="none")

    # Panel C: Nested joint constraint funnel C0 -> C4 + 11-area breakdown inset
    ax = axes[2]
    fn = id_data["joint_constraint_funnel"]
    stages = fn["stages"]
    labels = ["C0\nKirch.", "C1\n+LFP", "C2\n(non-b.)", "C3\n(non-b.)", "C4\n+|xi|<=0.4"]
    counts = [st["count"] for st in stages]
    x_s = np.arange(len(stages))
    colors = ["#7F7F7F", "#56B4E9", "#A6CEE3", "#FDBF6F", "#0072B2"]
    ax.bar(x_s, counts, color=colors, width=0.60)
    ax.set_yscale("log")
    for xi, cnt in zip(x_s, counts):
        ax.text(xi, cnt * 1.18, f"{cnt}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax.set_xticks(x_s)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylim(1, 3500)
    ax.set_ylabel("Surviving configs (log scale)")
    ax.set_title("C. Constraint funnel & 11-area tiers")
    ax.grid(axis="y", alpha=0.25, lw=0.6)

    ea = fn["eleven_area_math_vs_phys_summary"]
    ax.text(
        0.97, 0.96,
        "11-area tiers:\n"
        f"Incoh / 1-DOF null: {ea['incoherent_pass']}/11\n"
        f"Phys (|xi|<=0.40): {ea['phys_plausible_pass_xi_le_0p40']}/11\n"
        f"Math (|xi|<=1.0): {ea['math_attainable_pass_xi_le_1p0']}/11\n"
        f"Unattainable: {ea['unattainable']}/11",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.6,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F7F7F7", "edgecolor": "#CCCCCC"},
    )

    fig.tight_layout(w_pad=1.5)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
