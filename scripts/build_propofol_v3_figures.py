#!/usr/bin/env python3
"""Build Figure 11 for SCI-PROPOFOL-MULTISCALE v3 (Opus 5.6 synthesis)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results" / "propofol"
PAPER_FIG_DIR = REPO_ROOT / "paper" / "jomission_propofol_multiscale" / "figures"

plt.rcParams.update({
    "font.size": 8.8,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def build_fig11() -> None:
    v3 = json.loads((RES_DIR / "propofol_v3_slowwave_and_identifiability_v1.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.30, left=0.075, right=0.915, top=0.92, bottom=0.09)

    # Panel A: Full 42-bin Δcoh(f) spectrum (pre-DBS - Awake)
    ax = axes[0, 0]
    b2 = v3["block2_42bin_spectrum_and_tetrads"]
    freqs = np.asarray(b2["freqs_hz"], dtype=np.float64)
    mu = np.asarray(b2["mean_delta_coh_42bin"], dtype=np.float64)
    sem = np.asarray(b2["sem_delta_coh_42bin"], dtype=np.float64)
    ax.fill_between(freqs, mu - sem, mu + sem, color="#2b8cbe", alpha=0.25, label="±1 SEM (n=21)")
    ax.plot(freqs, mu, color="#2b8cbe", lw=2.0, label="Δcoh(f) pre-DBS − Awake")
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.axvline(b2["peak_freq_hz"], color="#d95f02", lw=1.2, ls="--", label=f"Peak {b2['peak_freq_hz']:.2f} Hz (+{b2['peak_delta_coh']:.3f})")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 200.0)
    ax.set_xlabel("Frequency (Hz, log scale)")
    ax.set_ylabel("Δ coherence (pre-DBS − Awake)")
    ax.set_title(f"A. Full 42-Bin Δcoh(f) (freq-shuffle p={b2['freq_shuffle_null']['p_value']:.4f})")
    ax.legend(frameon=False, loc="upper right")

    # Panel B: Per-unit SUA silence fraction (<0.1 Hz) & across-unit CV
    ax = axes[0, 1]
    b3 = v3["block3_per_unit_sua_and_roc"]
    x = np.arange(2)
    w = 0.34
    sil_vals = [b3["awake_silence_frac"], b3["loc_silence_frac"]]
    cv_vals = [b3["awake_across_unit_cv"], b3["loc_across_unit_cv"]]
    ax.bar(x - w / 2, sil_vals, w, color="#1b9e77", label="Silence frac. (<0.1 Hz)")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.bar(x + w / 2, cv_vals, w, color="#7570b3", label="Across-unit CV")
    ax.set_xticks(x)
    ax.set_xticklabels(("Awake\n[−900,−300] s", "LOC\n[120,900] s"))
    ax.set_ylabel("Silence fraction", color="#1b9e77")
    ax2.set_ylabel("Across-unit CV", color="#7570b3")
    ax.set_ylim(0, 0.56)
    ax2.set_ylim(0, 1.85)
    ax.set_title("B. Per-Unit Population Distribution (n=21)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, loc="upper left", fontsize=7.0)

    # Panel C: k_e0 widened-box falsifier (consistent W^0.75 PK)
    ax = axes[1, 0]
    kf = v3["block4_allometry_refit_and_ke0_falsifier"]["ke0_widened_box_falsifier"]
    ke = np.asarray(kf["grid_per_min"], dtype=np.float64)
    loss = np.asarray(kf["train_loss_consistent_pk"], dtype=np.float64)
    ax.plot(ke, loss, marker="o", lw=2.0, ms=5.0, color="#d95f02")
    ax.axvline(0.08, color="#1b9e77", lw=1.3, ls="--", label="Interior min (0.08 min⁻¹)")
    ax.set_xscale("log")
    ax.set_xlabel("k_e0 (min⁻¹, log scale)")
    ax.set_ylabel("Part C train MSE/2 (Hz²)")
    ax.set_title("C. k_e0 Widened-Box Falsifier (Consistent W^0.75 PK)")
    ax.legend(frameon=False, loc="upper right")

    # Panel D: Soplata G4 slow-wave admissibility gate (slow_frac by g_gabab)
    ax = axes[1, 1]
    b5 = v3["block5_soplata_g4_slow_wave_gate"]
    gbs = sorted({r["g_gabab"] for r in b5["configs"]})
    colors = ["#7f7f7f", "#377eb8", "#1b9e77", "#d95f02"]
    for idx, gb in enumerate(gbs):
        sub = [r for r in b5["configs"] if r["g_gabab"] == gb]
        sf = [r["slow_frac"] for r in sub]
        pk = [r["peak_hz"] for r in sub]
        pass_mask = [r["g4_pass"] for r in sub]
        for s_v, p_v, ok in zip(sf, pk, pass_mask):
            ax.scatter(
                p_v,
                s_v,
                s=52 if ok else 30,
                color=colors[idx],
                marker="D" if ok else "o",
                edgecolor="#111111" if ok else "none",
                linewidth=0.7,
                label=f"g_B={gb:.3f}" if (s_v == sf[0] and p_v == pk[0]) else None,
            )
    ax.axhline(0.40, color="#202124", lw=1.1, ls="--", label="G4 threshold (0.40)")
    ax.axvspan(0.5, 4.0, color="#1b9e77", alpha=0.08)
    ax.set_xlabel("Dominant TC-RE peak frequency (Hz)")
    ax.set_ylabel("Slow-wave power fraction (0.5–4 Hz)")
    ax.set_title(f"D. Soplata G4 Slow-Wave Gate ({b5['n_g4_pass']}/{b5['n_configs']} PASS)")
    ax.set_ylim(-0.02, 0.58)
    ax.set_xlim(-0.3, 14.5)
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", framealpha=0.9, loc="upper right", fontsize=6.7)

    fig.suptitle("SCI-PROPOFOL-MULTISCALE v3 (Opus 5.6 Synthesis): Spectra, Units, k_e0 & Thalamic G4 Gate", fontsize=10.6, fontweight="bold")
    out = RES_DIR / "fig11_v3_slowwave_topography_and_joint_identifiability.png"
    fig.savefig(out)
    shutil.copy2(out, PAPER_FIG_DIR / out.name)
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig11()
