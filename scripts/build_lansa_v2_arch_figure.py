#!/usr/bin/env python3
"""Build architecture, two-compartment circuit, and T4-A/T4-B scope audit figure for LANSA v2."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "paper/_archive/jomission_lansa_v2/figures/fig_v2_architecture_and_field_equations.png"
ANALYSIS_JSON = ROOT / "results/anatomy/discrepancy_and_prospective_analysis.json"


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
    analysis = json.loads(ANALYSIS_JSON.read_text(encoding="utf-8"))
    scope = analysis["h_cl1_t4_spatial_currents"]["scope_audit"]
    kkt_max = scope["T4-A_fixed_profile_cone"]["exact_kkt_cone_global_max_r"]
    signed_max = scope["T4-A_fixed_profile_cone"]["unconstrained_signed_subspace_max_r"]
    t4b_bounds = scope["T4-B_1d_dipole_grid"]["exact_incoherent_gamma_bounds"]
    coh = scope["T4-B_1d_dipole_grid"]["coherent_cross_term_sensitivity"]

    plt.rcParams.update({
        "font.size": 8.0,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.0,
        "legend.fontsize": 7.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)

    # Panel A: Five-layer causal testing hierarchy
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A. Five-Layer Causal Testing Hierarchy")

    layers_info = [
        (8.2, "#dce6f1", "L1: Point-Neuron RWS (PVE-KIN-1b)\nr_ab = 0.8595, r_gm = 0.3651"),
        (6.4, "#f2dcdb", "L2: Closed Forward LFP (Node 0 / 0c)\n0/324 joint pass; ref eta^2 = 0.6485"),
        (4.6, "#fde9d9", "L3: AdEx2Comp Dynamics (CL1 T2)\n0/64 pass (CL1_T2_NULL_OR_UNREPLICATED)"),
        (2.8, "#e2efda", "L4: Compartment FF/FB (H_CL1_T3)\nFF gamma 4.98x (p=0.0156); SST null"),
        (1.0, "#e4dfec", "L5: Exact Closure Dissection\nS share 53-86%; Paper-2 H_CL1_T4"),
    ]
    for y0, col, label in layers_info:
        box = FancyBboxPatch((0.6, y0), 8.8, 1.25, boxstyle="round,pad=0.12", fc=col, ec="#444444", lw=0.9)
        ax.add_patch(box)
        ax.text(5.0, y0 + 0.625, label, ha="center", va="center", fontsize=7.3, color="#111111")
    for y_top in (8.2, 6.4, 4.6, 2.8):
        ax.annotate("", xy=(5.0, y_top - 0.50), xytext=(5.0, y_top - 0.05),
                    arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2))

    # Panel B: Two-compartment AdEx2Comp laminar circuit & conservation
    ax = axes[1]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("B. AdEx2Comp Laminar Circuit & Closure")

    pops = [
        (7.4, "#d9e1f2", "S (L2/3): FF->soma (+4.98x gm)\nSST->dend (12.8 nS << 50.3 nS @ 80Hz)"),
        (4.6, "#fff2cc", "M (L4): FB->dend attenuates a/b\nAMPA_d +792k vs AMPA_s -77k pA/Hz"),
        (1.8, "#fce4d6", "D (L5/6): z_pk = +0.10 mm (< +0.30)\nAxial I_ax = g_c(V_d - V_s); I_ms + I_md = 0"),
    ]
    for y0, col, label in pops:
        box = FancyBboxPatch((0.5, y0), 9.0, 1.75, boxstyle="round,pad=0.15", fc=col, ec="#444444", lw=0.9)
        ax.add_patch(box)
        ax.text(5.0, y0 + 0.875, label, ha="center", va="center", fontsize=7.2, color="#111111")

    ax.annotate("", xy=(2.4, 7.25), xytext=(2.4, 6.50),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5))
    ax.text(1.75, 6.875, "FF", ha="center", va="center", fontsize=7.3, color="#2ca02c", fontweight="bold")
    ax.annotate("", xy=(7.6, 6.50), xytext=(7.6, 7.25),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))
    ax.text(8.25, 6.875, "FB", ha="center", va="center", fontsize=7.3, color="#d62728", fontweight="bold")
    ax.annotate("", xy=(2.4, 3.70), xytext=(2.4, 4.45),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5))
    ax.text(1.75, 4.075, "FF", ha="center", va="center", fontsize=7.3, color="#2ca02c", fontweight="bold")
    ax.annotate("", xy=(7.6, 4.45), xytext=(7.6, 3.70),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5))
    ax.text(8.25, 4.075, "FB", ha="center", va="center", fontsize=7.3, color="#d62728", fontweight="bold")
    ax.text(5.0, 0.75, "phi(z,t) = sum_i [K_s(z)I_ms + K_d(z)I_md] - phi_ref(t)",
            ha="center", va="center", fontsize=7.2, color="#222222", style="italic")

    # Panel C: T4-A/T4-B Scope Audit (Mathematical Bounds vs Finite Search)
    ax = axes[2]
    labels = ["T4-A KKT\nCone Bound", "Signed\nSubspace", "T4-B Search\n(phi=pi/2)", "Coherent\n(phi=pi)"]
    vals = [
        kkt_max,
        signed_max,
        coh["pi_2"]["r_ab"],
        coh["pi"]["r_ab"],
    ]
    colors = ["#4c72b0", "#8c8c8c", "#55a868", "#dd8452"]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.55, color=colors, edgecolor="#333333", linewidth=0.8)
    ax.axhline(0.60, color="#d62728", ls="--", lw=1.2, label="Pass threshold (r >= 0.60)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.4)
    ax.set_ylim(-0.1, 1.05)
    ax.set_ylabel("Alpha-beta correlation r_ab")
    ax.set_title("C. T4-A/T4-B Scope Audit (Zero-Sim)")
    ax.legend(loc="upper left", frameon=False)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, max(v, 0.0) + 0.03, f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.2)
    ax.text(0.52, 0.72, f"T4-B: 26 passing\nz_snk>=0.20, g<=0.25\n({len(t4b_bounds)} exact roots)",
            transform=ax.transAxes, fontsize=7.0, color="#222222")

    fig.tight_layout()
    overlaps = _check_text_overlaps(fig)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)
    print(f"LANSA_V2_ARCH_FIG_PASS: out={OUT_PNG} overlaps={overlaps}")
    return 0 if overlaps == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
