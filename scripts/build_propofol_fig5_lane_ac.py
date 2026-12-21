#!/usr/bin/env python3
"""Build fig5_dynamic_tc_eeg_and_oed.png for SCI-PROPOFOL-MULTISCALE (Lane A & C)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    d = json.loads((RES_DIR / "propofol_lane_a_audit_and_dynamic_tc_v1.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=160)

    # Panel A: Dynamic biophysical TC vs matched-DC across alpha fraction, PAC, and coherence
    ax = axes[0]
    models = d["part_a2_biophys_tc_vs_matched_dc"]["models"]
    mnames = list(models.keys())
    short = [m.replace("_biophys_tc_openloop", "\nTC open").replace("_biophys_tc_scaled095", "\nTC 0.95x").replace("_matched_dc", "\nDC").replace("_nmm_only", "\nNMM").replace("_static_tc", "\nstatic") for m in mnames]
    x = np.arange(len(mnames))
    w = 0.26
    ax.bar(x - w, [models[m]["alpha_fraction"] for m in mnames], width=w, color="#2a7b6f", label="Alpha frac")
    ax.bar(x, [models[m]["mean_pairwise_alpha_coherence"] for m in mnames], width=w, color="#3465a4", label="Alpha coh")
    ax.bar(x + w, [models[m]["tort_pac_mi"] * 10.0 for m in mnames], width=w, color="#d9822b", label="PAC MI ×10")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8)
    ax.set_ylabel("Observable value")
    ax.set_title("A. Biophysical TC–NMM vs Matched-DC")
    ax.set_ylim(0.0, 0.185)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: EEG provenance separation (physical TC dipole vs cortical NMM proxy dipole)
    ax = axes[1]
    eeg = d["part_a3_eeg_vs_lfp_qualification"]
    labels = ["Total\nEEG", "Cortical NMM\nproxy dipole", "Deep TC\nphysical dipole"]
    vals = [
        max(eeg["eeg_total_alpha_power_V2"], 1e-30),
        max(eeg["eeg_cortical_proxy_alpha_power_V2"], 1e-30),
        max(eeg["eeg_physical_tc_alpha_power_V2"], 1e-30),
    ]
    bars = ax.bar(labels, vals, color=["#4a5568", "#d9822b", "#2a7b6f"], width=0.55)
    ax.set_yscale("log")
    ax.set_ylabel("Scalp alpha band power ($\\mathrm{V}^2$)")
    ax.set_title("B. Scalp EEG Provenance Split")
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.6, f"{v:.1e}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(min(vals) * 0.1, max(vals) * 25.0)

    # Panel C: Propofol OED single-protocol D-optimal logdet(F) ranking
    ax = axes[2]
    singles = d["part_c1_propofol_oed_ranking"]["single_protocols"]
    pnames = list(singles.keys())
    p_short = [p.split("_")[0] + "\n" + " ".join(p.split("_")[1:2]) for p in pnames]
    d_vals = [singles[p]["logdet_F"] if singles[p]["logdet_F"] is not None else np.nan for p in pnames]
    colors = ["#2a7b6f" if np.isfinite(v) else "#a0aec0" for v in d_vals]
    y_vals = [v if np.isfinite(v) else 0.0 for v in d_vals]
    ax.bar(p_short, y_vals, color=colors, width=0.58)
    ax.set_ylabel("D-optimality $\\log\\det F$ (5 params)")
    ax.set_title("C. Propofol IV Protocol OED Ranking")
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Dynamic TC–NMM Discrimination, EEG Provenance Separation & Propofol IV OED (Exploratory Macaque Model)", fontsize=10, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=1.4)
    out = FIG_DIR / "fig5_dynamic_tc_eeg_and_oed.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
