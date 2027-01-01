#!/usr/bin/env python3
"""Regenerate polished figS04 (colorbar label) and figS17 (Q5 ticks) for LANSA v2.6."""
from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "_archive" / "jomission_lansa_v2_6" / "supplement_figures"

C_EXC = "#c62828"
C_PV = "#1565c0"
C_SST = "#2e7d32"
C_PROXY = "#ef6c00"
C_LFP = "#1565c0"
C_RED = "#d32f2f"

PNG_KW = {"dpi": 220, "bbox_inches": "tight", "pil_kwargs": {"optimize": True}}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.6,
    "axes.titlesize": 8.0,
    "axes.labelsize": 7.6,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.2,
    "axes.linewidth": 0.65,
    "lines.linewidth": 1.3,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_json(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def panel_lbl(ax, letter: str, x: float = -0.14, y: float = 1.06) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left")


def make_s04() -> None:
    yd = load_json("docs/laminar_motif/data/lansa_lfp_Y.json")
    Y = np.asarray(yd["Y"], dtype=float)
    depths = np.asarray(yd["axes"]["bin_center_rel_L4"], dtype=float)
    freqs = np.asarray(yd["axes"]["freq_hz"], dtype=float)
    areas = list(yd["axes"]["areas"])
    proto = Y.mean(axis=2)

    m_sl = (freqs >= 4) & (freqs <= 100)
    m_ab = (freqs >= 10) & (freqs <= 30)
    m_gm = (freqs >= 40) & (freqs <= 100)

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.6))
    fig.subplots_adjust(hspace=0.42, wspace=0.48, top=0.90)
    ab_pk = [depths[np.argmax(Y[:, m_ab, i].mean(axis=1))] for i in range(11)]
    gm_pk = [depths[np.argmax(Y[:, m_gm, i].mean(axis=1))] for i in range(11)]
    x_a = np.arange(11)
    axes[0, 0].plot(x_a, ab_pk, "o-", color=C_PV, label="α/β peak")
    axes[0, 0].plot(x_a, gm_pk, "s-", color=C_EXC, label="γ peak")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xticks(x_a)
    axes[0, 0].set_xticklabels(areas, rotation=45, ha="right", fontsize=6.0)
    axes[0, 0].set_ylabel("Peak depth rel. L4 (mm)")
    axes[0, 0].set_title("Band peak depths by area")
    axes[0, 0].legend(frameon=False, fontsize=6.0)
    panel_lbl(axes[0, 0], "A")

    sep = np.array(ab_pk) - np.array(gm_pk)
    axes[0, 1].bar(x_a, sep, color=[C_SST if s > 0.25 else C_RED for s in sep], width=0.6)
    axes[0, 1].axhline(0.0, color="#263238", lw=0.7)
    axes[0, 1].set_xticks(x_a)
    axes[0, 1].set_xticklabels(areas, rotation=45, ha="right", fontsize=6.0)
    axes[0, 1].set_ylabel("Δz = z_αβ − z_γ (mm)")
    axes[0, 1].set_title("Laminar peak separation")
    panel_lbl(axes[0, 1], "B")

    sim_mat = np.corrcoef(Y[:, m_sl, :].reshape(-1, 11).T)
    im_s = axes[1, 0].imshow(sim_mat, cmap="RdBu_r", vmin=-0.5, vmax=1.0)
    axes[1, 0].set_xticks(x_a)
    axes[1, 0].set_yticks(x_a)
    axes[1, 0].set_xticklabels(areas, rotation=45, ha="right", fontsize=5.8)
    axes[1, 0].set_yticklabels(areas, fontsize=5.8)
    axes[1, 0].set_title("Pairwise SL map correlation")
    cb = fig.colorbar(im_s, ax=axes[1, 0], fraction=0.046, pad=0.03)
    cb.set_label("Pairwise r", fontsize=6.8)
    panel_lbl(axes[1, 0], "C")

    for i, a in enumerate(areas):
        rf = [np.corrcoef(Y[:, fi, i], proto[:, fi])[0, 1] for fi in range(len(freqs))]
        col = C_RED if a == "V3" else (C_PROXY if a == "7A" else (C_LFP if a == "V1" else "#90a4ae"))
        ls = "--" if a == "7A" else "-"
        lw = 1.4 if a in ("V3", "7A", "V1") else 0.75
        axes[1, 1].plot(freqs, rf, color=col, ls=ls, lw=lw, label=(a if a in ("V1", "V3", "7A") else None))
    axes[1, 1].axhline(0.60, color="#111111", ls="--", lw=0.7)
    axes[1, 1].set_xlim(1, 150)
    axes[1, 1].set_xlabel("Frequency (Hz)")
    axes[1, 1].set_ylabel("r(area, PROTO)")
    axes[1, 1].set_title("Frequency-resolved similarity to PROTO")
    axes[1, 1].legend(frameon=False, fontsize=6.0, loc="lower right")
    panel_lbl(axes[1, 1], "D")
    fig.suptitle("Supplementary Fig. S4 (Empirical): Peak depths, separation, and cross-area similarity", fontsize=8.6, fontweight="bold")
    fig.savefig(OUT_DIR / "figS04_empirical_peaks_crossovers_similarity.png", **PNG_KW)
    plt.close(fig)


def make_s17() -> None:
    q = load_json("results/lansa_nulls/cl1_tier2_qual/qual_summary.json")
    fig, axes = plt.subplots(2, 4, figsize=(7.6, 4.7))
    fig.subplots_adjust(hspace=0.58, wspace=0.54, top=0.86)

    axes[0, 0].bar([0, 1], [q["Q1_decoupling"]["max_abs_Vs_diff_mV"], q["Q1_decoupling"]["max_abs_Vd_diff_mV"]], color=[C_EXC, C_LFP])
    axes[0, 0].set_xticks([0, 1])
    axes[0, 0].set_xticklabels(["ΔV_s", "ΔV_d"])
    axes[0, 0].set_title("Q1: g_c=0 decouple (0.0)", fontsize=7.0)

    q2s = q["Q2_isopotential_reduction"]["sweep"]
    axes[0, 1].loglog([r["g_c_nS"] for r in q2s], [r["max_abs_Vs_minus_Vd_mV"] for r in q2s], "o-", color=C_LFP)
    axes[0, 1].set_xlabel("g_c (nS)")
    axes[0, 1].set_ylabel("|V_s−V_d| (mV)")
    axes[0, 1].set_title("Q2: O(1/g_c) reduction", fontsize=7.0)

    q3t = q["Q3_passive_impedance"]["freq_table_dt025"]
    axes[0, 2].loglog([r["freq_hz"] for r in q3t], [r["Z_ds_ana_abs"] for r in q3t], "-", color="#111111", label="Ana")
    axes[0, 2].loglog([r["freq_hz"] for r in q3t], [r["Z_ds_sim_abs"] for r in q3t], "o", ms=3, color=C_EXC, label="Sim")
    axes[0, 2].set_xlabel("Freq (Hz)")
    axes[0, 2].set_title("Q3: Z(ω) match", fontsize=7.0)
    axes[0, 2].legend(frameon=False, fontsize=5.2)

    axes[0, 3].bar([0], [max(q["Q4_current_conservation"]["max_kirchhoff_err_pA"], 1e-12)], color=C_SST)
    axes[0, 3].set_yscale("log")
    axes[0, 3].set_ylim(1e-13, 1e-8)
    axes[0, 3].set_xticks([0])
    axes[0, 3].set_xticklabels(["Max |ΣI_m|"])
    axes[0, 3].set_title(f"Q4: Kirchhoff ({q['Q4_current_conservation']['max_kirchhoff_err_pA']:.1e})", fontsize=6.8)

    q5c = q["Q5_dt_convergence_and_covariance"]["convergence"]
    axes[1, 0].loglog([r["dt_ms"] for r in q5c], [r["rmse_Vs_mV"] for r in q5c], "o-", color=C_EXC, label="V_s")
    axes[1, 0].loglog([r["dt_ms"] for r in q5c], [r["rmse_Vd_mV"] for r in q5c], "s-", color=C_LFP, label="V_d")
    axes[1, 0].xaxis.set_major_locator(FixedLocator([0.025, 0.05, 0.1, 0.2]))
    axes[1, 0].xaxis.set_major_formatter(FixedFormatter(["0.025", "0.05", "0.1", "0.2"]))
    axes[1, 0].xaxis.set_minor_formatter(NullFormatter())
    axes[1, 0].tick_params(axis="x", labelsize=5.8)
    axes[1, 0].set_xlabel("Δt (ms)")
    axes[1, 0].set_title("Q5: Δt convergence", fontsize=7.0)
    axes[1, 0].legend(frameon=False, fontsize=5.2)

    q6f = q["Q6_jaxfne_point_reduction"]["fi_table"]
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["jaxfne_1comp_hz"] for r in q6f], "-", color="#111111", label="1-comp")
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["adex2comp_iso_hz"] for r in q6f], "o", ms=3, color=C_EXC, label="Iso 2c")
    axes[1, 1].plot([r["I_pA"] for r in q6f], [r["adex2comp_gc10_hz"] for r in q6f], "^--", ms=3, color=C_LFP, label="g_c=10")
    axes[1, 1].set_xlabel("I_ext (pA)")
    axes[1, 1].set_title("Q6: f–I reduction", fontsize=7.0)
    axes[1, 1].legend(frameon=False, fontsize=5.0)

    q7 = q["Q7_targeting_positive_control"]
    axes[1, 2].bar([0, 1], [q7["gc_5_nS"]["max_abs_Vs_diff_mV"], q7["gc_10_nS"]["max_abs_Vs_diff_mV"]], color=C_SST)
    axes[1, 2].set_xticks([0, 1])
    axes[1, 2].set_xticklabels(["g_c=5", "g_c=10"])
    axes[1, 2].set_ylabel("ΔV_s (mV)")
    axes[1, 2].set_title("Q7: SST pos. ctrl", fontsize=7.0)

    axes[1, 3].bar([0, 1], [q["Q8_targeting_negative_control"]["max_abs_Vs_diff_dend_sst_vs_no_sst_mV"],
                           abs(q["Q8_targeting_negative_control"]["mean_Vd_diff_mV"])], color=["#78909c", C_LFP])
    axes[1, 3].set_xticks([0, 1])
    axes[1, 3].set_xticklabels(["ΔV_s (0)", "|ΔV_d|"])
    axes[1, 3].set_title("Q8: g_c=0 neg. ctrl", fontsize=7.0)

    fig.suptitle("Supplementary Fig. S17 (Single-Neuron Qualification): Eight biophysical controls (Q1–Q8)", fontsize=8.4, fontweight="bold")
    fig.savefig(OUT_DIR / "figS17_single_neuron_biophysical_controls_q1_q8.png", **PNG_KW)
    plt.close(fig)


if __name__ == "__main__":
    make_s04()
    make_s17()
    print("GENERATED_V2_6_CLOSURE_FIGURES_S04_S17")
