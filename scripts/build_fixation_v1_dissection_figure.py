"""Build Figure 8 for Fixation v1: Stage 1 mechanistic dissection & k_v damping dissociation."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    data = json.loads((ROOT / "results/fixation_boat/stage1_mechanistic_dissection_2025.json").read_text(encoding="utf-8"))
    decomp = data["part_a_policy_decomposition"]
    cf = data["part_b_2x2_counterfactual"]
    kv = data["part_c1_kv_eval_ablation"]
    zkv = data["part_c2_zero_kv_learning"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=220)
    fig.subplots_adjust(hspace=0.38, wspace=0.28, left=0.07, right=0.97, top=0.92, bottom=0.09)

    # Panel A: W_S3 vs W_S4 summary metrics (k_iso, anisotropy, curl, max_eig)
    ax = axes[0, 0]
    metrics = ["mean_k_iso", "mean_anisotropy", "mean_abs_curl", "row_norm_imbalance_ratio"]
    m_labels = [r"$k_{\mathrm{iso}}$", "Anisotropy", r"$|\omega_{\mathrm{rot}}|$", "Row Imbalance"]
    x = np.arange(len(metrics))
    w = 0.32
    s4_vals = [decomp["S4_rpe_homeostatic"][m] for m in metrics]
    s3_vals = [decomp["S3_rpe_centered"][m] for m in metrics]
    ax.bar(x - w / 2, s4_vals, width=w, label="S4 (RPE+Hom)", color="#2f855a")
    ax.bar(x + w / 2, s3_vals, width=w, label="S3 (RPE only)", color="#2b6cb0")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylabel("Measured Value (spiking Jacobian)")
    ax.set_title("A. Spiking Policy Geometry: S4 vs. S3", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 2x2 Causal Counterfactual (gain vs anisotropy/cross-axis)
    ax = axes[0, 1]
    cf_order = ["S4_raw", "S4_symmetrized_same_kp", "S3_scaled_to_S4_kp", "S3_symmetrized_same_kp", "S3_raw"]
    cf_lbls = ["S4\nraw", "S4\nsym", "S3->S4\ngain", "S3\nsym", "S3\nraw"]
    xc = np.arange(len(cf_order))
    wc = 0.32
    ax.bar(xc - wc / 2, [cf[k]["sustained_fixation_rate"] for k in cf_order], width=wc, label="Sustained (1 s)", color="#2f855a")
    ax.bar(xc + wc / 2, [cf[k]["mean_occupancy"] for k in cf_order], width=wc, label="Occupancy", color="#d69e2e")
    ax.set_xticks(xc)
    ax.set_xticklabels(cf_lbls, fontsize=8)
    ax.set_ylim(0.0, 1.1)
    ax.set_ylabel("Rate / Fraction")
    ax.set_title("B. 2x2 Counterfactual: Gain vs. Anisotropy/Curl", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Eval-time k_v decoder damping ablation
    ax = axes[1, 0]
    kv_keys = sorted(kv.keys(), key=lambda s: float(s.split("_")[1]))
    kv_vals = [float(k.split("_")[1]) for k in kv_keys]
    for arm_k, lbl, col, ls in (
        ("P1", "P1 (fixed)", "#2b6cb0", "-"),
        ("S4_raw", "S4 (RPE+Hom)", "#2f855a", "-"),
        ("S3_raw", "S3 (RPE)", "#c53030", "--"),
        ("S5_raw", "S5 (20ms)", "#d69e2e", "-."),
    ):
        ys = [kv[kk][arm_k]["sustained_fixation_rate"] for kk in kv_keys]
        ax.plot(kv_vals, ys, marker="o", linewidth=1.8, color=col, linestyle=ls, label=lbl)
    ax.set_xlabel(r"Decoder Velocity Damping $k_v$")
    ax.set_ylabel("Sustained Fixation Rate (1.0 s)")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title(r"C. External $k_v$ Decoder Damping Ablation", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel D: Zero-k_v learning vs k_v=1.2
    ax = axes[1, 1]
    z_labels = ["S4_pos_only\n(k_v=0.0)", "S4_neural_vel\n(k_v=0.0)", "S4_pos_only\n(k_v=1.2)"]
    z_sust = [
        zkv["S4_pos_only_kv0"]["sustained_fixation_rate"],
        zkv["S4_neural_vel_kv0"]["sustained_fixation_rate"],
        kv["kv_1.2"]["S4_raw"]["sustained_fixation_rate"],
    ]
    z_occ = [
        zkv["S4_pos_only_kv0"]["mean_occupancy"],
        zkv["S4_neural_vel_kv0"]["mean_occupancy"],
        kv["kv_1.2"]["S4_raw"]["mean_occupancy"],
    ]
    xz = np.arange(3)
    ax.bar(xz - wc / 2, z_sust, width=wc, label="Sustained (1 s)", color="#2f855a")
    ax.bar(xz + wc / 2, z_occ, width=wc, label="Occupancy", color="#d69e2e")
    ax.set_xticks(xz)
    ax.set_xticklabels(z_labels, fontsize=8.5)
    ax.set_ylim(0.0, 0.55)
    ax.set_ylabel("Rate / Fraction")
    ax.set_title(r"D. Learned Control vs. Engineered $k_v$ Damping", fontsize=9.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    out_path = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_stage1_dissection.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
