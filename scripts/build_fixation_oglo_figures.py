#!/usr/bin/env python3
"""Build 4 receipt-driven 300-DPI figures for the Fixation-OGLO blind draft manuscript.

Reads ONLY sealed JSON receipts under results/fixation_oglo/ (zero hardcoded data arrays).
Outputs:
  paper/jomission_fixation_oglo/figures/fig_oglo_1_paradox_and_mechanisms.png
  paper/jomission_fixation_oglo/figures/fig_oglo_2_3area_blind_confirm.png
  paper/jomission_fixation_oglo/figures/fig_oglo_3_5area_ioi_bias_and_repair.png
  paper/jomission_fixation_oglo/figures/fig_oglo_4_5area_stage5_contrasts_and_limits.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "fixation_oglo"
OUT = ROOT / "paper" / "jomission_fixation_oglo" / "figures"

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GREY = "#666666"
C_DARK = "#222222"


def _load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def _err(stat: dict) -> tuple[float, float, float]:
    m = float(stat["mean"])
    lo, hi = float(stat["ci95"][0]), float(stat["ci95"][1])
    return m, max(0.0, m - lo), max(0.0, hi - m)


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def build_fig1() -> Path:
    s0 = _load("fixation_oglo_stage0_blind_screen_v1.json")
    s2 = _load("fixation_oglo_stage2_blind_screen_v1.json")
    s3 = _load("fixation_oglo_stage3_blind_screen_v1.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Stage 0 Sensory-Gating Paradox & Delay Trap
    ax = axes[0]
    arms = ["M0_Frozen_B8A", "M1_Ungated_NegPE", "M2_EntrainedOsc_Gate", "M3_CascadeRatio_Gate"]
    labels = ["M0\nFrozen", "M1\nUngated", "M2\nEntr. Osc", "M3\nCasc. Ratio"]
    x = np.arange(len(arms))
    w = 0.26
    d_vals = [float(s0["spiking_arms"][a]["blank_delay_diagnostics"]["delay_mean_gate_neg"]["mean"]) for a in arms]
    o_vals = [float(s0["spiking_arms"][a]["blank_delay_diagnostics"]["omit_mean_gate_neg"]["mean"]) for a in arms]
    sel_vals = [float(s0["spiking_arms"][a]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]["mean"]) for a in arms]
    ax.bar(x - w, d_vals, w, color=C_VERM, label="Blank delay ($g_D$)")
    ax.bar(x, o_vals, w, color=C_BLUE, label="Omission ($g_O$)")
    ax.bar(x + w, sel_vals, w, color=C_GREEN, label="Selectivity ($g_O - g_D$)")
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, labels)
    ax.set_ylim(-0.08, 1.15)
    ax.set_ylabel("Negative-PE gate activation")
    ax.set_title("A. Stage 0: Paradox & selective gating")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel B: Stage 2 -> Stage 3 scale-free fx quenching
    ax = axes[1]
    q_arms = [
        ("S2 C\n(SymITI)", s2["spiking_arms"]["S2_C_SymITI_SmoothOnset_Quad"]),
        ("S3 B\n(RelEnv)", s3["spiking_arms"]["S3_B_RelEnv_Quad"]),
        ("S3 C\n(+DivNorm)", s3["spiking_arms"]["S3_C_RelEnv_DivNormH_Quad"]),
        ("S3 D\n(NoSTD)", s3["spiking_arms"]["S3_D_RelEnv_DivNormH_NoSTD"]),
    ]
    x = np.arange(len(q_arms))
    otf_m, otf_lo, otf_hi = zip(*[_err(d["O_temp_vs_fx_hz"]["PFC"]) for _, d in q_arms])
    fxg = [float(d["blank_delay_diagnostics"]["fx_mean_gate_neg"]["mean"]) for _, d in q_arms]
    bars = ax.bar(x, otf_m, width=0.52, color=[C_VERM, C_SKY, C_BLUE, C_GREEN], edgecolor=C_DARK, linewidth=0.5)
    ax.errorbar(x, otf_m, yerr=[otf_lo, otf_hi], fmt="none", ecolor=C_DARK, capsize=3, lw=1.0)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    for xi, bm, lo, hi, fv in zip(x, otf_m, otf_lo, otf_hi, fxg):
        if bm >= 0:
            ax.text(xi, bm + hi + 0.14, f"fx={fv:.3f}", ha="center", va="bottom", fontsize=6.7, color=C_DARK)
        else:
            ax.text(xi, bm - lo - 0.14, f"fx={fv:.3f}", ha="center", va="top", fontsize=6.7, color=C_DARK)
    ax.set_xticks(x, [lbl for lbl, _ in q_arms])
    ax.set_ylim(-3.85, 5.8)
    ax.set_ylabel("PFC $O_{\\mathrm{temp}}$ vs. fixation (Hz)")
    ax.set_title("B. Stage 2$\\to$3: Scale-free fx quenching")

    # Panel C: Stage 3 Divisive Normalization (S3_C - S3_B) & Static STD (S3_D - S3_C)
    ax = axes[2]
    pos_keys = [
        ("p2", "divnorm_O_ident_p2_PFC", "divnorm_nostd_O_ident_p2_PFC"),
        ("p3", "divnorm_O_ident_p3_PFC", "divnorm_nostd_O_ident_p3_PFC"),
        ("p4", "divnorm_O_ident_p4_PFC", "divnorm_nostd_O_ident_p4_PFC"),
        ("Pool", "divnorm_O_ident_pooled_PFC", None),
    ]
    x = np.arange(len(pos_keys))
    w = 0.34
    pc = s3["paired_contrasts"]
    dn_stats = [_err(pc[k1]) for _, k1, _ in pos_keys]
    ax.bar(x - w / 2, [t[0] for t in dn_stats], w, color=C_BLUE, label="DivNorm ($S3_C - S3_B$)")
    ax.errorbar(x - w / 2, [t[0] for t in dn_stats], yerr=[[t[1] for t in dn_stats], [t[2] for t in dn_stats]], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.9)

    ns_idx, ns_vals, ns_lo, ns_hi = [], [], [], []
    for i, (_, _, k2) in enumerate(pos_keys):
        if k2 is not None and k2 in pc:
            m, lo, hi = _err(pc[k2])
            ns_idx.append(i + w / 2)
            ns_vals.append(m)
            ns_lo.append(lo)
            ns_hi.append(hi)
    if ns_idx:
        ax.bar(ns_idx, ns_vals, w, color=C_ORANGE, label="NoSTD ($S3_D - S3_C$)")
        ax.errorbar(ns_idx, ns_vals, yerr=[ns_lo, ns_hi], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.9)

    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, [lbl for lbl, _, _ in pos_keys])
    ax.set_ylim(-0.35, 2.95)
    ax.set_ylabel("Paired $\\Delta O_{\\mathrm{ident}}$ in PFC (Hz)")
    ax.set_title("C. Stage 3: DivNorm & STD contrast")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.suptitle("Fixation-OGLO (3-Area Dev, OGLO_DEV_SEEDS_8): Gating Paradox, Quenching, and Basis Normalization", fontsize=10.5, fontweight="bold", y=1.03)
    out = OUT / "fig_oglo_1_paradox_and_mechanisms.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig2() -> Path:
    c1 = _load("fixation_oglo_prospective_confirm_v1.json")
    sa = c1["spiking_arms"]
    pc = c1["paired_contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.1))
    fig.subplots_adjust(wspace=0.58)

    # Panel A: Entrainment bandpass + no-phase + 531 ms grid
    ax = axes[0]
    band_arms = [
        ("0.75\nHz", "S4_C_Freq_0p75Hz", C_SKY),
        ("1.00\nHz*", "S4_A_Ref_S3C", C_BLUE),
        ("1.25\nHz", "S4_D_Freq_1p25Hz", C_VERM),
        ("1.50\nHz", "S4_E_Freq_1p50Hz", C_VERM),
        ("No-\nphase", "S4_F_AmpMatched_NoPhase", C_GREY),
        ("531 ms\ngrid", "S4_G_Grid531ms", C_GREEN),
    ]
    x = np.arange(len(band_arms))
    stats_sel = [_err(sa[k]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]) for _, k, _ in band_arms]
    ax.bar(x, [t[0] for t in stats_sel], color=[c for _, _, c in band_arms], edgecolor=C_DARK, linewidth=0.5, width=0.62)
    ax.errorbar(x, [t[0] for t in stats_sel], yerr=[[t[1] for t in stats_sel], [t[2] for t in stats_sel]], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.9)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, [lbl for lbl, _, _ in band_arms])
    ax.set_ylim(-0.55, 0.68)
    ax.set_ylabel("Gate selectivity ($g_O - g_D$)")
    ax.set_title("A. Entrainment tuning & controls")

    # Panel B: Dynamic STD (S4_A) vs Rate-Matched Static STD (S4_B)
    ax = axes[1]
    a_d, b_d = sa["S4_A_Ref_S3C"], sa["S4_B_MatchedStaticSTD"]
    cats = ["LO V1", "p2", "p3", "p4", "Pooled"]
    a_stats = [
        _err(a_d["intact_LO_hz"]["V1"]),
        _err(a_d["O_ident_by_pos_hz"]["p2"]["PFC"]),
        _err(a_d["O_ident_by_pos_hz"]["p3"]["PFC"]),
        _err(a_d["O_ident_by_pos_hz"]["p4"]["PFC"]),
        _err(a_d["O_ident_pooled_hz"]["PFC"]),
    ]
    b_stats = [
        _err(b_d["intact_LO_hz"]["V1"]),
        _err(b_d["O_ident_by_pos_hz"]["p2"]["PFC"]),
        _err(b_d["O_ident_by_pos_hz"]["p3"]["PFC"]),
        _err(b_d["O_ident_by_pos_hz"]["p4"]["PFC"]),
        _err(b_d["O_ident_pooled_hz"]["PFC"]),
    ]
    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, [t[0] for t in a_stats], w, color=C_BLUE, label="Dynamic STD ($S4_A$)")
    ax.errorbar(x - w / 2, [t[0] for t in a_stats], yerr=[[t[1] for t in a_stats], [t[2] for t in a_stats]], fmt="none", ecolor=C_DARK, capsize=2.5, lw=0.8)
    ax.bar(x + w / 2, [t[0] for t in b_stats], w, color=C_ORANGE, label="Static STD ($S4_B$)")
    ax.errorbar(x + w / 2, [t[0] for t in b_stats], yerr=[[t[1] for t in b_stats], [t[2] for t in b_stats]], fmt="none", ecolor=C_DARK, capsize=2.5, lw=0.8)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Response contrast (Hz)")
    ax.set_title("B. STD antagonism (matched rates)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: F4 paired sign-flip contrasts (8/8 unanimous; Holm floor 7/128 = 0.05469)
    ax = axes[2]
    f4_items = [
        ("Matched STD: $p3$ $O_{\\mathrm{id}}$", "matched_std_O_ident_p3_PFC", C_ORANGE),
        ("Matched STD: pool $O_{\\mathrm{id}}$", "matched_std_O_ident_pooled_PFC", C_ORANGE),
        ("No-phase: PFC $O_{\\mathrm{del}}$", "nophase_O_temp_delay_PFC", C_GREEN),
        ("1.25 Hz: sel ($A-D$)", "freq_1p25_selectivity", C_BLUE),
        ("1.50 Hz: sel ($A-E$)", "freq_1p50_selectivity", C_BLUE),
        ("No-phase: sel ($A-F$)", "nophase_selectivity", C_BLUE),
        ("0.75 Hz: sel ($A-C$)", "freq_0p75_selectivity", C_SKY),
    ]
    y = np.arange(len(f4_items))
    f4_stats = [_err(pc[k]) for _, k, _ in f4_items]
    ax.barh(y, [t[0] for t in f4_stats], color=[c for _, _, c in f4_items], edgecolor=C_DARK, linewidth=0.5, height=0.62)
    ax.errorbar([t[0] for t in f4_stats], y, xerr=[[t[1] for t in f4_stats], [t[2] for t in f4_stats]], fmt="none", ecolor=C_DARK, capsize=2.5, lw=0.8)
    ax.axvline(0, color=C_DARK, linewidth=0.7)
    ax.set_yticks(y, [lbl for lbl, _, _ in f4_items])
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference (Hz or gate units)")
    ax.set_title("C. F4: all 7/7 ($8/8$, $p_{\\mathrm{sf}}=0.00781$)")
    ax.text(0.98, 0.03, "m=7, n=8 Holm floor:\n7/128 = 0.05469", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec=C_ORANGE, lw=0.8))

    fig.suptitle("Fixation-OGLO (3-Area Blind Confirm v1, OGLO_CONF_SEEDS_8 [3027..3034], retired): 7/7 Admissible", fontsize=10.4, fontweight="bold", y=1.03)
    out = OUT / "fig_oglo_2_3area_blind_confirm.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig3() -> Path:
    diag = _load("fixation_oglo_5area_stage4_ioi_diag_v1.json")
    s4 = _load("fixation_oglo_5area_stage4_v1.json")
    s5 = _load("fixation_oglo_5area_stage5_v1.json")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    fig.subplots_adjust(wspace=0.34)

    # Panel A: Stage 4 bimodal accepted IOI histograms across 3 SOAs
    ax = axes[0]
    arm_meta = [
        ("A5_S3_A2_SchmittIOI_Sin_SOA1000", "SOA 1.00 s", C_BLUE),
        ("A5_S3_A3_SchmittIOI_Sin_SOA1200", "SOA 1.20 s", C_ORANGE),
        ("A5_S3_A4_SchmittIOI_Sin_SOA1500", "SOA 1.50 s", C_GREEN),
    ]
    for key, lbl, col in arm_meta:
        ais = diag["arms"][key]["accepted_ioi_summary"]
        edges = np.asarray(ais["hist_edges_s"], dtype=float)
        centers = 0.5 * (edges[:-1] + edges[1:])
        counts = np.asarray(ais["hist_counts"], dtype=float)
        frac = counts / max(counts.sum(), 1.0)
        short_pct = 100.0 * float(ais["frac_short_lt_85pct_soa"])
        ax.plot(centers, frac, marker="o", ms=4, lw=1.6, color=col, label=f"{lbl} (short {short_pct:.1f}%)")
    ax.set_xlabel("Accepted IOI (s)")
    ax.set_ylabel("Fraction of accepted IOIs")
    ax.set_ylim(-0.02, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title("A. Stage 4 bimodal IOI contamination")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=True, framealpha=0.9, fontsize=6.7)

    # Small inset clearly above all histogram peaks
    ax_in = ax.inset_axes([0.52, 0.66, 0.44, 0.28])
    drv = diag["arms"]["A5_S3_A2_SchmittIOI_Sin_SOA1000"]["p4_pfc_excitatory_drive_mean_per_neuron"]
    tot = sum(drv.values())
    d_lbls = ["FF", "err+", "err-", "NMDA"]
    d_pct = [100.0 * drv[k] / tot for k in ("ff_pfc_mean", "err_pos_pfc_mean", "err_neg_pfc_mean", "nmda_pfc_mean")]
    dx = np.arange(len(d_lbls))
    ax_in.bar(dx, d_pct, color=[C_BLUE, C_ORANGE, C_VERM, C_PURPLE], width=0.6)
    ax_in.set_xticks(dx, d_lbls)
    ax_in.set_ylim(0, 108)
    ax_in.set_title("A2 PFC drive (%)", fontsize=6.8)
    ax_in.tick_params(labelsize=6.2)
    ax_in.grid(False)

    # Panel B: Stage 4 -> Stage 5 T_hat relative bias
    ax = axes[1]
    soas = [1.0, 1.2, 1.5]
    s4_keys = ["A5_S4_A2_StrictSchmitt_SOA1000", "A5_S4_A3_StrictSchmitt_SOA1200", "A5_S4_A4_StrictSchmitt_SOA1500"]
    s5_keys = ["A5_S5_A2_CalSchmitt_SOA1000", "A5_S5_A3_CalSchmitt_SOA1200", "A5_S5_A4_CalSchmitt_SOA1500"]
    b4 = [100.0 * (float(s4["spiking_arms"][k]["t_hat_final_s"]["mean"]) - t) / t for k, t in zip(s4_keys, soas)]
    b5 = [100.0 * float(s5["spiking_arms"][k]["t_hat_rel_bias"]) for k in s5_keys]
    x = np.arange(3)
    w = 0.34
    ax.bar(x - w / 2, b4, w, color=C_VERM, label="Stage 4 (ON=0.16, refr=0.35 s)")
    ax.bar(x + w / 2, b5, w, color=C_GREEN, label="Stage 5 (ON=0.80, refr=0.55$\\hat{T}$)")
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.axhline(-3.0, color=C_GREY, linewidth=0.8, linestyle=":")
    for xi, v4, v5 in zip(x, b4, b5):
        ax.text(xi - w / 2, v4 - 0.6, f"{v4:.1f}%", ha="center", va="top", fontsize=6.7)
        ax.text(xi + w / 2, v5 + 0.35, f"{v5:.2f}%", ha="center", va="bottom", fontsize=6.7)
    ax.set_xticks(x, ["1.00 s", "1.20 s", "1.50 s"])
    ax.set_ylim(-21.5, 3.0)
    ax.set_ylabel("Relative $\\hat{T}$ bias (%)")
    ax.set_title("B. Period-tracking bias eliminated")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=6.8)

    # Panel C: Stage 4 -> Stage 5 gate selectivity jump
    ax = axes[2]
    sel4 = [_err(s4["spiking_arms"][k]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]) for k in s4_keys]
    sel5 = [_err(s5["spiking_arms"][k]["blank_delay_diagnostics"]["gate_selectivity_omit_minus_delay"]) for k in s5_keys]
    ax.bar(x - w / 2, [t[0] for t in sel4], w, color=C_VERM, label="Stage 4")
    ax.errorbar(x - w / 2, [t[0] for t in sel4], yerr=[[t[1] for t in sel4], [t[2] for t in sel4]], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.8)
    ax.bar(x + w / 2, [t[0] for t in sel5], w, color=C_BLUE, label="Stage 5")
    ax.errorbar(x + w / 2, [t[0] for t in sel5], yerr=[[t[1] for t in sel5], [t[2] for t in sel5]], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.8)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, ["1.00 s", "1.20 s", "1.50 s"])
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Gate selectivity ($g_O - g_D$)")
    ax.set_title("C. Gate selectivity jump (1.5\u20132.8$\\times$)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.suptitle("Fixation-OGLO (5-Area Dev, OGLO5_DEV_SEEDS_8): Stage 4 Root-Cause Diagnosis & Stage 5 Repair", fontsize=10.4, fontweight="bold", y=1.03)
    out = OUT / "fig_oglo_3_5area_ioi_bias_and_repair.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def build_fig4() -> Path:
    s4 = _load("fixation_oglo_5area_stage4_v1.json")
    s5 = _load("fixation_oglo_5area_stage5_v1.json")
    pc = s5["primary_contrasts_m4"]
    holm = s5["primary_holm_p_sf"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    fig.subplots_adjust(wspace=0.35)

    # Panel A: Primary m=4 contrasts (A3 - A1 @ 1200 ms)
    ax = axes[0]
    items = [
        ("PFC $O_{\\mathrm{del}}$ (Hz)", "a3_minus_a1_O_temp_delay_PFC", C_BLUE),
        ("FEF $O_{\\mathrm{del}}$ (Hz)", "a3_minus_a1_O_temp_delay_FEF", C_SKY),
        ("Gate sel.", "a3_minus_a1_selectivity", C_GREEN),
        ("PFC $O_{\\mathrm{id}}$ pool (Hz)*", "a3_minus_a1_O_ident_pooled_PFC", C_ORANGE),
    ]
    y = np.arange(len(items))
    st = [_err(pc[k]) for _, k, _ in items]
    ax.barh(y, [t[0] for t in st], color=[c for _, _, c in items], edgecolor=C_DARK, linewidth=0.5, height=0.58)
    ax.errorbar([t[0] for t in st], y, xerr=[[t[1] for t in st], [t[2] for t in st]], fmt="none", ecolor=C_DARK, capsize=2.8, lw=0.9)
    ax.axvline(0, color=C_DARK, linewidth=0.7)
    for yi, (_, k, _), t in zip(y, items, st):
        ax.text(t[0] + t[2] + 0.08, yi, f"pH={holm[k]:.5f}", va="center", ha="left", fontsize=6.6)
    ax.set_yticks(y, [lbl for lbl, _, _ in items])
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 5.45)
    ax.set_xlabel("Paired $A3 - A1$ contrast (Hz or gate)")
    ax.set_title("A. Primary family ($m=4$, all $p_H < 0.05$)")
    ax.text(0.0, -0.22, "*parametric $t$-test $p=0.05001$ (CI $[-1.26\\times 10^{-5}, +0.6631]$)", transform=ax.transAxes, fontsize=6.3, color=C_DARK)

    # Panel B: O_ident_by_pos_PFC across A2/A3/A4 showing negative p3 & A4 attenuation
    ax = axes[1]
    arms = [
        ("A2 (1.0 s)", "A5_S5_A2_CalSchmitt_SOA1000", C_BLUE),
        ("A3 (1.2 s)", "A5_S5_A3_CalSchmitt_SOA1200", C_ORANGE),
        ("A4 (1.5 s)", "A5_S5_A4_CalSchmitt_SOA1500", C_GREEN),
    ]
    x = np.arange(3)
    w = 0.25
    for idx, (lbl, k, col) in enumerate(arms):
        pos_s = [_err(s5["spiking_arms"][k]["O_ident_by_pos_hz"][p]["PFC"]) for p in ("p2", "p3", "p4")]
        offs = x + (idx - 1) * w
        ax.bar(offs, [t[0] for t in pos_s], w, color=col, edgecolor=C_DARK, linewidth=0.4, label=lbl)
        ax.errorbar(offs, [t[0] for t in pos_s], yerr=[[t[1] for t in pos_s], [t[2] for t in pos_s]], fmt="none", ecolor=C_DARK, capsize=2.0, lw=0.7)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.set_xticks(x, ["p2", "p3", "p4"])
    ax.set_ylabel("PFC $O_{\\mathrm{ident}}$ by position (Hz)")
    ax.set_title("B. Negative p3 & A4 attenuation")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Panel C: A2 p4 PFC E headroom vs 19.0 Hz target (FAIL) and 20.0 Hz ceiling
    ax = axes[2]
    r4 = float(s4["spiking_arms"]["A5_S4_A2_StrictSchmitt_SOA1000"]["mean_rates_intact_p4_hz"]["PFC"]["E"])
    r5 = float(s5["spiking_arms"]["A5_S5_A2_CalSchmitt_SOA1000"]["mean_rates_intact_p4_hz"]["PFC"]["E"])
    a3_r5 = float(s5["spiking_arms"]["A5_S5_A3_CalSchmitt_SOA1200"]["mean_rates_intact_p4_hz"]["PFC"]["E"])
    a4_r5 = float(s5["spiking_arms"]["A5_S5_A4_CalSchmitt_SOA1500"]["mean_rates_intact_p4_hz"]["PFC"]["E"])
    vals = [r4, r5, a3_r5, a4_r5]
    cols = [C_VERM, C_ORANGE, C_BLUE, C_GREEN]
    lbls = ["S4 A2\n(FF=2.50)", "S5 A2\n(FF=2.35)", "S5 A3\n(FF=2.35)", "S5 A4\n(FF=2.35)"]
    ax.bar(np.arange(4), vals, color=cols, edgecolor=C_DARK, linewidth=0.5, width=0.56)
    ax.axhline(20.0, color=C_VERM, linestyle="--", lw=1.2, label="Ceiling (20.0 Hz)")
    ax.axhline(19.0, color=C_GREY, linestyle=":", lw=1.1, label="S5 target (19.0 Hz)")
    for xi, v in enumerate(vals):
        ax.text(xi, v + 0.2, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(np.arange(4), lbls)
    ax.set_ylim(10.0, 21.6)
    ax.set_ylabel("Mean intact p4 PFC E rate (Hz)")
    ax.set_title("C. Headroom (S5 A2 target FAIL)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    fig.suptitle("Fixation-OGLO (5-Area Stage 5, OGLO5_DEV_SEEDS_8): Primary Contrasts, Position Asymmetry & Headroom", fontsize=10.4, fontweight="bold", y=1.03)
    out = OUT / "fig_oglo_4_5area_stage5_contrasts_and_limits.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    _style()
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (build_fig1, build_fig2, build_fig3, build_fig4):
        p = fn()
        print(f"Wrote {p} ({p.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
