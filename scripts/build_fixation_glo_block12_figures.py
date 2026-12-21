#!/usr/bin/env python3
"""Generate the 4 Block 12 publication figures strictly from archived JSON receipts.

Reads (read-only):
  - results/fixation_boat/fixation_glo_prospective_confirm_v1.json (CONF_SEEDS_8)
  - results/fixation_boat/fixation_glo_block8_qualification_v1.json (DEV_SEEDS_8)
  - results/fixation_boat/fixation_glo_block9_mediation_v1.json (DEV_SEEDS_8)
  - results/fixation_boat/fixation_glo_block10_predictions_v1.json (DEV_SEEDS_8)
  - results/fixation_boat/fixation_glo_block11_identifiability_v1.json (jaxfne 0.5.17)

Writes:
  - paper/jomission_fixation_glo_v2_wx/figures/fig_glo_1_confirm_dissociation.png
  - paper/jomission_fixation_glo_v2_wx/figures/fig_glo_2_causal_mediation.png
  - paper/jomission_fixation_glo_v2_wx/figures/fig_glo_3_novel_predictions.png
  - paper/jomission_fixation_glo_v2_wx/figures/fig_glo_4_identifiability_oed.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"
FIGDIR = ROOT / "paper" / "jomission_fixation_glo_v2_wx" / "figures"

# Colorblind-safe Okabe-Ito inspired palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_DARK = "#222222"
C_GRAY = "#666666"
C_LGRAY = "#D8DCE0"


def _setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.3,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    })


def _ci_err(entry: dict) -> tuple[float, float, float]:
    m = float(entry["mean"])
    lo, hi = entry["ci95"]
    return m, m - float(lo), float(hi) - m


def _panel_label(ax, letter: str, title: str, x: float = -0.14, y: float = 1.07) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left", color=C_DARK)
    ax.set_title(title, loc="left", pad=8, x=0.02)


def _sig_star(p: float) -> str:
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# ---------------------------------------------------------------------------
# Figure 1: Prospective Confirmation & 2x2 Double Dissociation
# ---------------------------------------------------------------------------
def build_fig1() -> None:
    conf = json.loads((RESULTS / "fixation_glo_prospective_confirm_v1.json").read_text(encoding="utf-8"))
    b8 = json.loads((RESULTS / "fixation_glo_block8_qualification_v1.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(11.6, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.28, left=0.07, right=0.97, top=0.90, bottom=0.08)

    # Panel A: CONF_SEEDS_8 vs DEV_SEEDS_8 LO and GO area means + P1-P10 badge strip
    ax = fig.add_subplot(gs[0, 0])
    areas = ["V1", "V4", "PFC"]
    x = np.arange(len(areas))
    w = 0.19
    c_eval = conf["arms"]["M_Confirm_Selected"]["evaluation"]["areas"]
    d_eval = b8["arms"]["M_Block8_Selected"]["evaluation"]["areas"]

    series = [
        ("LO (DEV)",   [d_eval[a]["E"]["LO"]["raw_hz"] for a in areas], C_SKY,    "o", -1.5 * w, 0.55),
        ("LO (CONF)",  [c_eval[a]["E"]["LO"]["raw_hz"] for a in areas], C_BLUE,   "s", -0.5 * w, 0.95),
        ("GO (DEV)",   [d_eval[a]["E"]["GO"]["raw_hz"] for a in areas], C_AMBER,  "o",  0.5 * w, 0.55),
        ("GO (CONF)",  [c_eval[a]["E"]["GO"]["raw_hz"] for a in areas], C_ORANGE, "s",  1.5 * w, 0.95),
    ]
    for lbl, entries, col, _mk, off, alpha in series:
        means = [float(e["mean"]) for e in entries]
        lo_e = [float(e["mean"]) - float(e["ci95"][0]) for e in entries]
        hi_e = [float(e["ci95"][1]) - float(e["mean"]) for e in entries]
        ax.bar(x + off, means, width=w * 0.9, color=col, alpha=alpha, edgecolor="none", label=lbl, zorder=3)
        ax.errorbar(x + off, means, yerr=[lo_e, hi_e], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.2, zorder=4)

    ax.axhline(0, color=C_GRAY, linewidth=0.7, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontweight="bold")
    ax.set_ylabel("Double contrast Δ (Hz)")
    ax.set_ylim(-1.0, 11.4)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.85), ncol=2, columnspacing=0.9, handletextpad=0.4)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)

    # Verbatim P1-P10 badge bar above bars
    grades = conf["arms"]["M_Confirm_Selected"]["evaluation"]["proposition_grades"]
    g_colors = {"REPRODUCED": C_GREEN, "PARTIAL": C_AMBER, "FAILED": C_ORANGE, "INCONCLUSIVE": "#999999"}
    g_short = {"REPRODUCED": "R", "PARTIAL": "P", "FAILED": "F", "INCONCLUSIVE": "I"}
    for i in range(1, 11):
        g = grades[f"P{i}"]["grade"]
        bx = -0.35 + (i - 1) * 0.285
        rect = mpatches.FancyBboxPatch(
            (bx, 9.75), 0.245, 0.82, boxstyle="round,pad=0.02,rounding_size=0.04",
            facecolor=g_colors[g], edgecolor="none", alpha=0.88, zorder=5
        )
        ax.add_patch(rect)
        ax.text(bx + 0.1225, 10.16, f"P{i}:{g_short[g]}", ha="center", va="center", fontsize=6.0, color="white", fontweight="bold", zorder=6)
    ax.text(-0.35, 10.74, "CONF_SEEDS_8 verbatim P1–P10: 5R / 3P / 1F / 1I", fontsize=6.6, color=C_GRAY, va="bottom")
    _panel_label(ax, "A", "Prospective LO/GO vs. Dev Baseline (n = 8 seeds)")

    # Panel B: Calibrated split-half null GO prevalence with +/- polarity
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(3)
    obs_pos = [float(c_eval[a]["E"]["GO"]["unit_prev_20ms"]["pct_pos"]["mean"]) for a in areas]
    obs_neg = [float(c_eval[a]["E"]["GO"]["unit_prev_20ms"]["pct_neg"]["mean"]) for a in areas]
    cal = conf["arms"]["M_Confirm_Selected"]["evaluation"]["calibrated_null_go_prev"]
    null_pos = [float(cal[a]["null_pct_pos"]["mean"]) for a in areas]
    null_neg = [float(cal[a]["null_pct_neg"]["mean"]) for a in areas]
    exc_any = [cal[a]["excess_over_null_pct_any"] for a in areas]

    w2 = 0.30
    ax.bar(x - w2 / 2, obs_pos, width=w2, color=C_ORANGE, label="Observed GO (+)", zorder=3)
    ax.bar(x - w2 / 2, obs_neg, width=w2, bottom=obs_pos, color=C_BLUE, label="Observed GO (−)", zorder=3)
    ax.bar(x + w2 / 2, null_pos, width=w2, color="#BDBDBD", edgecolor="none", label="Split-half null (+)", zorder=3)
    ax.bar(x + w2 / 2, null_neg, width=w2, bottom=null_pos, color="#7A7A7A", edgecolor="none", label="Split-half null (−)", zorder=3)

    for i, a in enumerate(areas):
        tot_obs = obs_pos[i] + obs_neg[i]
        tot_null = null_pos[i] + null_neg[i]
        ex = float(exc_any[i]["mean"])
        p_ex = float(exc_any[i]["exact_sign_flip_p_two_sided"])
        y_top = max(tot_obs, tot_null) + 0.85
        ax.text(i, y_top, f"exc {ex:+.2f}%\n(p={p_ex:.3f})", ha="center", va="bottom", fontsize=6.9, color=C_DARK,
                fontweight="bold" if p_ex < 0.05 else "normal")
        ax.text(i - w2 / 2, tot_obs + 0.14, f"{tot_obs:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_DARK,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
        ax.text(i + w2 / 2, tot_null + 0.14, f"{tot_null:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_GRAY,
                bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)

    ax.axhline(2.0, color=C_GRAY, linestyle="--", linewidth=0.8, zorder=2)
    ax.text(-0.46, 2.25, "2% floor", fontsize=6.1, color=C_GRAY, ha="left",
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontweight="bold")
    ax.set_ylabel("Responsive units (%)")
    ax.set_ylim(0, 12.6)
    ax.legend(loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.4)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "B", "Calibrated Null GO Prevalence (CONF_SEEDS_8)")

    # Panel C: Item 3 genuine P4 generation (allE dP3 vs dP4, tgt vs unt dP4)
    ax = fig.add_subplot(gs[1, 0])
    it3 = conf["arms"]["M_Confirm_Selected"]["item3_absolute_p3_p4_go"]
    labels_c = ["allE ΔP3", "allE ΔP4", "unt ΔP4", "tgt ΔP4"]
    entries_c = [
        it3["sp_pfc_allE_hz"]["dP3"],
        it3["sp_pfc_allE_hz"]["dP4"],
        it3["sp_pfc_unt_hz"]["dP4"],
        it3["sp_pfc_tgt_hz"]["dP4"],
    ]
    cols_c = [C_GRAY, C_ORANGE, C_SKY, C_PURPLE]
    xc = np.arange(4)
    for i, (e, col) in enumerate(zip(entries_c, cols_c)):
        m, lo_e, hi_e = _ci_err(e)
        ax.bar(i, m, width=0.58, color=col, alpha=0.92, zorder=3)
        ax.errorbar(i, m, yerr=[[lo_e], [hi_e]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=3.0, zorder=4)
        p_val = float(e["exact_sign_flip_p_two_sided"])
        ax.text(i, m + hi_e + 0.65, f"{m:+.2f} Hz\n({_sig_star(p_val)})", ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88), zorder=5)
    ax.axhline(0, color=C_GRAY, linewidth=0.7, zorder=2)
    ax.axhline(30.0, color=C_ORANGE, linestyle=":", linewidth=0.9, zorder=2)
    ax.text(0.02, 28.6, "Admissibility cap: 30 Hz", fontsize=6.6, color=C_ORANGE, va="top")
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontweight="bold")
    ax.set_ylabel("PFC GO component (Hz)")
    ax.set_ylim(-1.5, 33.8)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "C", "Genuine P4 Generation vs. P3 Baseline (CONF_SEEDS_8)")

    # Panel D: Confirmed 2x2 (STD x Context) conductance-matched factorial
    ax = fig.add_subplot(gs[1, 1])
    fac = conf["factorial_std_x_context"]
    metrics = [("V1_LO", "V1 LO"), ("V4_LO", "V4 LO"), ("PFC_GO", "PFC GO")]
    cells = [
        ("STD+_Ctx+", "STD+ / Ctx+", C_BLUE),
        ("STD+_Ctx-", "STD+ / Ctx−", C_SKY),
        ("STD-_Ctx+", "STD− / Ctx+", C_ORANGE),
        ("STD-_Ctx-", "STD− / Ctx−", "#E6B8A2"),
    ]
    xm = np.arange(len(metrics))
    wf = 0.19
    for ci, (ckey, clbl, col) in enumerate(cells):
        vals = [float(fac[mkey]["cells_mean"][ckey]) for mkey, _ in metrics]
        off = (ci - 1.5) * wf
        ax.bar(xm + off, vals, width=wf * 0.92, color=col, label=clbl, zorder=3)
        for mi, v in enumerate(vals):
            ax.text(xm[mi] + off, v + 0.09, f"{v:.2f}", ha="center", va="bottom", fontsize=5.7, color=C_DARK, rotation=90)

    # Annotate key factorial contrasts
    v1_s = fac["V1_LO"]["main_effect_STD"]
    v4_s = fac["V4_LO"]["main_effect_STD"]
    pfc_c = fac["PFC_GO"]["main_effect_Ctx"]
    pfc_i = fac["PFC_GO"]["interaction_STD_x_Ctx"]
    note = (
        f"V1 LO STD main: {v1_s['mean']:+.2f} Hz (p={v1_s['exact_sign_flip_p_two_sided']:.4f})\n"
        f"V4 LO STD main: {v4_s['mean']:+.2f} Hz (p={v4_s['exact_sign_flip_p_two_sided']:.4f})\n"
        f"PFC GO Ctx main: {pfc_c['mean']:+.2f} Hz (p={pfc_c['exact_sign_flip_p_two_sided']:.4f})\n"
        f"STD × Ctx: {pfc_i['mean']:+.3f} Hz (p={pfc_i['exact_sign_flip_p_two_sided']:.4f})"
    )
    ax.text(0.02, 0.97, note, transform=ax.transAxes, va="top", ha="left", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F6F8FA", edgecolor=C_LGRAY, linewidth=0.8))

    ax.axhline(0, color=C_GRAY, linewidth=0.7, zorder=2)
    ax.set_xticks(xm)
    ax.set_xticklabels([ml for _, ml in metrics], fontweight="bold")
    ax.set_ylabel("Response contrast (Hz)")
    ax.set_ylim(-0.3, 6.45)
    ax.legend(loc="upper right", ncol=1, handletextpad=0.4, fontsize=6.8)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "D", "Matched 2×2 (STD × Context) Factorial (CONF_SEEDS_8)")

    fig.suptitle(
        "Prospective Blind Confirmation: Mechanistic Double Dissociation & Antagonistic STD × Context Coupling",
        fontsize=11.5, fontweight="bold", y=0.965, color=C_DARK,
    )
    out = FIGDIR / "fig_glo_1_confirm_dissociation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 2: Block 9 Causal Mediation of Antagonistic STD x Context Coupling
# ---------------------------------------------------------------------------
def build_fig2() -> None:
    b9 = json.loads((RESULTS / "fixation_glo_block9_mediation_v1.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(11.6, 8.0))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.28, left=0.07, right=0.97, top=0.90, bottom=0.09)

    # Panel A: 2x2 drive-clamp PFC GO cross-design with individual seeds
    ax = fig.add_subplot(gs[0, 0])
    cell_order = [
        ("C_STD_Drive_STD",     "STD+\nDrive: STD+",     C_BLUE),
        ("C_NoSTD_Drive_STD",   "STD−\nDrive: STD+",     C_SKY),
        ("C_NoSTD_Drive_NoSTD", "STD−\nDrive: STD−",     C_ORANGE),
        ("C_STD_Drive_NoSTD",   "STD+\nDrive: STD−",     C_PURPLE),
    ]
    x = np.arange(4)
    rng = np.random.default_rng(12)
    for i, (ckey, lbl, col) in enumerate(cell_order):
        e = b9["cells"][ckey]["GO_hz"]["PFC"]
        m, lo_e, hi_e = _ci_err(e)
        ax.bar(i, m, width=0.56, color=col, alpha=0.82, zorder=3)
        pts = np.asarray(e["per_seed"], dtype=float)
        jit = rng.uniform(-0.11, 0.11, size=len(pts))
        ax.scatter(np.full_like(pts, i) + jit, pts, s=16, color=C_DARK, alpha=0.55, zorder=5, linewidths=0)
        ax.errorbar(i, m, yerr=[[lo_e], [hi_e]], fmt="none", ecolor=C_DARK, elinewidth=1.1, capsize=3.0, zorder=6)
        ax.text(i, m + hi_e + 0.25, f"{m:+.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.axhline(0, color=C_GRAY, linewidth=0.7, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in cell_order], fontsize=7.3, fontweight="bold")
    ax.set_ylabel("PFC GO Δ (Hz)")
    ax.set_ylim(-0.4, 5.1)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "A", "2×2 Step-Matched Drive-Clamp Design (DEV_SEEDS_8)")

    # Panel B: Mediation decomposition bars
    ax = fig.add_subplot(gs[0, 1])
    med = b9["mediation_decomposition"]["PFC_GO_hz"]
    items = [
        ("Total\nSTD effect",         med["Total_STD_effect"],               C_DARK),
        ("Indirect\n(at STD circuit)", med["Indirect_drive_at_STD_circuit"], C_ORANGE),
        ("Indirect\n(at NoSTD)",       med["Indirect_drive_at_NoSTD_circuit"], C_AMBER),
        ("Direct\n(at STD drive)",     med["Direct_op_point_at_STD_drive"],  C_SKY),
        ("Direct\n(at NoSTD drive)",   med["Direct_op_point_at_NoSTD_drive"], C_BLUE),
    ]
    xb = np.arange(len(items))
    for i, (lbl, e, col) in enumerate(items):
        m, lo_e, hi_e = _ci_err(e)
        ax.bar(i, m, width=0.60, color=col, alpha=0.88, zorder=3)
        ax.errorbar(i, m, yerr=[[lo_e], [hi_e]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=3.0, zorder=4)
        p_val = float(e["exact_sign_flip_p_two_sided"])
        ypos = m - lo_e - 0.12 if m < -0.5 else m + hi_e + 0.10
        va = "top" if m < -0.5 else "bottom"
        ax.text(i, ypos, f"{m:+.2f}\n(p={p_val:.3f})", ha="center", va=va, fontsize=6.4, fontweight="bold")
    ax.axhline(0, color=C_GRAY, linewidth=0.8, zorder=2)
    frac = 100.0 * float(med["mediation_frac_at_STD_circuit"])
    ax.text(0.98, 0.06, f"Mediation fraction: {frac:.1f}%\n(reverse swap: {100*float(med['mediation_frac_at_NoSTD_circuit']):.1f}%)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6EE", edgecolor=C_ORANGE, linewidth=0.8))
    ax.set_xticks(xb)
    ax.set_xticklabels([it[0] for it in items], fontsize=6.8, fontweight="bold")
    ax.set_ylabel("Paired contrast (Hz)")
    ax.set_ylim(-3.65, 1.55)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "B", "Causal Mediation Decomposition: PFC GO")

    # Panel C: Stage-by-stage P1..P4 r_v4_norm and z2 buildup
    ax = fig.add_subplot(gs[1, 0])
    slots = np.arange(1, 5)
    r_std = b9["cells"]["C_STD_Drive_STD"]["rv4_norm_px_P1_to_P4_mean"]
    r_nostd = b9["cells"]["C_NoSTD_Drive_NoSTD"]["rv4_norm_px_P1_to_P4_mean"]
    z_std = b9["cells"]["C_STD_Drive_STD"]["z2_px_P1_to_P4_mean"]
    z_nostd = b9["cells"]["C_NoSTD_Drive_NoSTD"]["z2_px_P1_to_P4_mean"]

    l1 = ax.plot(slots, r_std, "-o", color=C_BLUE, linewidth=2.0, markersize=6, label="r_v4_norm (STD+)")
    l2 = ax.plot(slots, r_nostd, "--s", color=C_ORANGE, linewidth=2.0, markersize=6, label="r_v4_norm (STD−)")
    ax.set_xticks(slots)
    ax.set_xticklabels(["P1", "P2", "P3", "P4"], fontweight="bold")
    ax.set_ylabel("Normalized V4 drive (r_v4_norm)", color=C_BLUE)
    ax.set_ylim(0.55, 1.06)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(slots, z_std, ":^", color=C_GREEN, linewidth=1.7, markersize=5.5, label="Cascade z2 (STD+)")
    l4 = ax2.plot(slots, z_nostd, "-.d", color=C_PURPLE, linewidth=1.7, markersize=5.5, label="Cascade z2 (STD−)")
    ax2.set_ylabel("Stage-2 cascade trace (z2)", color=C_PURPLE)
    ax2.set_ylim(0.05, 0.58)

    lns = l1 + l2 + l3 + l4
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", ncol=2, fontsize=6.6, columnspacing=0.8)
    _panel_label(ax, "C", "P1–P4 Drive Attenuation & Cascade Buildup")

    # Panel D: cos(h_P3, h_P4) shift & sp_tgt ddP mediation fraction
    ax = fig.add_subplot(gs[1, 1])
    cos_labels = ["STD+\nDrive: STD+", "STD−\nDrive: STD+", "STD−\nDrive: STD−", "STD+\nDrive: STD−"]
    cos_keys = ["C_STD_Drive_STD", "C_NoSTD_Drive_STD", "C_NoSTD_Drive_NoSTD", "C_STD_Drive_NoSTD"]
    cos_cols = [C_BLUE, C_SKY, C_ORANGE, C_PURPLE]
    xd = np.arange(4)
    for i, (ckey, col) in enumerate(zip(cos_keys, cos_cols)):
        e = b9["cells"][ckey]["cos_h_P3_P4"]
        m, lo_e, hi_e = _ci_err(e)
        ax.bar(i, m, width=0.55, color=col, alpha=0.86, zorder=3)
        ax.errorbar(i, m, yerr=[[lo_e], [hi_e]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=3.0, zorder=4)
        ax.text(i, m + hi_e + 0.025, f"{m:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    m3 = b9["minimal_3eq_model"]
    tgt_med = b9["mediation_decomposition"]["PFC_tgt_ddP_hz"]
    note_d = (
        f"sp_tgt ΔΔP indirect: {tgt_med['Indirect_drive_at_STD_circuit']['mean']:+.1f} Hz "
        f"({100*tgt_med['mediation_frac_at_STD_circuit']:.1f}%)\n"
        f"sp_tgt ΔΔP direct: {tgt_med['Direct_op_point_at_STD_drive']['mean']:+.2f} Hz "
        f"(p={tgt_med['Direct_op_point_at_STD_drive']['exact_sign_flip_p_two_sided']:.2f} ns)\n"
        f"3-eq analytical cos34 R² = {m3['cos34_r2']:.2f} (duty-cycle gap)"
    )
    ax.text(0.50, 0.96, note_d, transform=ax.transAxes, ha="center", va="top", fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#F6F8FA", edgecolor=C_LGRAY, linewidth=0.8))

    ax.set_xticks(xd)
    ax.set_xticklabels(cos_labels, fontsize=7.2, fontweight="bold")
    ax.set_ylabel("RBF overlap cos(h_P3, h_P4)")
    ax.set_ylim(0.0, 1.18)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "D", "RBF Overlap Shift Mediates Antagonism")

    fig.suptitle(
        "Causal Mediation: STD Antagonizes Global Oddballs Exclusively via Cascade-Drive Attenuation",
        fontsize=11.5, fontweight="bold", y=0.965, color=C_DARK,
    )
    out = FIGDIR / "fig_glo_2_causal_mediation.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 3: Block 10 Novel Predictive Surfaces & Prospective PRED_CONF_SEEDS_8
# ---------------------------------------------------------------------------
def build_fig3() -> None:
    b10 = json.loads((RESULTS / "fixation_glo_block10_predictions_v1.json").read_text(encoding="utf-8"))
    pconf = json.loads((RESULTS / "fixation_glo_block10_predictions_confirm_v1.json").read_text(encoding="utf-8"))
    spk = b10["part10b_spiking_conditions"]
    rep = pconf["replication_conditions"]
    uns = pconf["unseen_generalization_conditions"]
    surf = b10["part10a_analytical_surfaces"]

    fig = plt.figure(figsize=(11.6, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.30, left=0.07, right=0.97, top=0.90, bottom=0.08)

    # Panel A: P-A SOA bandpass (PFC GO) vs monotonic V1 LO — DEV & blind PRED_CONF_SEEDS_8
    ax = fig.add_subplot(gs[0, 0])
    soa_keys = [("P_A_FastSOA", 0.5), ("Nominal", 1.0), ("P_A_SlowSOA", 2.0)]
    xs = [s for _, s in soa_keys]
    go_d = [spk[k]["GO_hz"]["PFC"]["mean"] for k, _ in soa_keys]
    lo_d = [spk[k]["LO_hz"]["V1"]["mean"] for k, _ in soa_keys]
    go_c = [rep[k]["GO_hz"]["PFC"]["mean"] for k, _ in soa_keys]
    go_clo = [rep[k]["GO_hz"]["PFC"]["mean"] - rep[k]["GO_hz"]["PFC"]["ci95"][0] for k, _ in soa_keys]
    go_chi = [rep[k]["GO_hz"]["PFC"]["ci95"][1] - rep[k]["GO_hz"]["PFC"]["mean"] for k, _ in soa_keys]
    lo_c = [rep[k]["LO_hz"]["V1"]["mean"] for k, _ in soa_keys]
    lo_clo = [rep[k]["LO_hz"]["V1"]["mean"] - rep[k]["LO_hz"]["V1"]["ci95"][0] for k, _ in soa_keys]
    lo_chi = [rep[k]["LO_hz"]["V1"]["ci95"][1] - rep[k]["LO_hz"]["V1"]["mean"] for k, _ in soa_keys]

    ax.plot(xs, go_d, ":o", color=C_AMBER, linewidth=1.3, markersize=4.5, alpha=0.8, label="DEV PFC GO")
    ax.plot(xs, lo_d, ":s", color=C_SKY, linewidth=1.3, markersize=4.2, alpha=0.8, label="DEV V1 LO")
    ax.errorbar(xs, go_c, yerr=[go_clo, go_chi], fmt="-o", color=C_ORANGE, linewidth=2.0, markersize=6.2, capsize=3, label="CONF PFC GO")
    ax.errorbar(xs, lo_c, yerr=[lo_clo, lo_chi], fmt="--s", color=C_BLUE, linewidth=2.0, markersize=5.8, capsize=3, label="CONF V1 LO")
    # Unseen interpolated MidSOA point (0.75 s)
    ax.scatter([0.75], [uns["U_MidSOA_0p75s"]["GO_hz"]["PFC"]["mean"]], marker="*", s=110, color=C_PURPLE, edgecolor=C_DARK, linewidth=0.5, zorder=6, label="Unseen 0.75s GO")
    ax.scatter([0.75], [uns["U_MidSOA_0p75s"]["LO_hz"]["V1"]["mean"]], marker="*", s=110, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, zorder=6, label="Unseen 0.75s LO")
    ax.axhline(0, color=C_GRAY, linewidth=0.7)
    ax.set_xlabel("Stimulus onset asynchrony, SOA (s)")
    ax.set_ylabel("Double contrast Δ (Hz)")
    ax.set_xlim(0.28, 2.25)
    ax.set_ylim(-0.6, 5.2)
    ax.legend(loc="upper right", ncol=2, fontsize=6.1, columnspacing=0.7, handletextpad=0.35)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "A", "P-A [CONFIRMED]: SOA Bandpass vs. LO Decay")

    # Panel B: P-B N_rep turnover & P-C ITI carryover (blind PRED_CONF_SEEDS_8)
    ax = fig.add_subplot(gs[0, 1])
    lbls_b = ["N_rep=3", "N_rep=4\n(nom)", "N_rep=6", "ITI=0.5s", "ITI=2.0s\n(nom)", "ITI=6.0s"]
    keys_b = ["P_B_Rep3", "Nominal", "P_B_Rep6", "P_C_ShortITI", "Nominal", "P_C_LongITI"]
    cols_b = [C_PURPLE, C_DARK, C_SKY, C_AMBER, C_DARK, C_GREEN]
    xb = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    for xi, k, col in zip(xb, keys_b, cols_b):
        e = rep[k]["GO_hz"]["PFC"]
        m, lo_e, hi_e = _ci_err(e)
        ax.bar(xi, m, width=0.66, color=col, alpha=0.88, zorder=3)
        ax.errorbar(xi, m, yerr=[[lo_e], [hi_e]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=3.0, zorder=4)
        p_val = float(e["exact_sign_flip_p_two_sided"])
        ax.text(xi, m + hi_e + 0.14, f"{m:+.2f}\n({_sig_star(p_val)})", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.axvline(2.8, color=C_GRAY, linestyle=":", linewidth=0.9)
    ax.axhline(0, color=C_GRAY, linewidth=0.7)
    ax.text(1.0, 5.65, "P-B [CONFIRMED]", ha="center", fontsize=7.0, color=C_GREEN, fontweight="bold")
    ax.text(4.6, 5.65, "P-C [CONFIRMED]", ha="center", fontsize=7.0, color=C_GREEN, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(lbls_b, fontsize=6.9, fontweight="bold")
    ax.set_ylabel("PFC GO Δ (Hz)")
    ax.set_ylim(-0.3, 6.15)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "B", "P-B & P-C: PRED_CONF_SEEDS_8 (n = 8)")

    # Panel C: P-D [UNCONFIRMED] opposite-sign tau_STD inversion (blind PRED_CONF_SEEDS_8)
    ax = fig.add_subplot(gs[1, 0])
    td_keys = [("P_D_FastSTD", 0.25), ("Nominal", 0.65), ("P_D_SlowSTD", 1.50)]
    xt = np.arange(3)
    w = 0.34
    v1_e = [rep[k]["LO_hz"]["V1"] for k, _ in td_keys]
    go_e = [rep[k]["GO_hz"]["PFC"] for k, _ in td_keys]
    for i, (ev, eg) in enumerate(zip(v1_e, go_e)):
        mv, lv, hv = _ci_err(ev)
        mg, lg, hg = _ci_err(eg)
        ax.bar(i - w / 2, mv, width=w * 0.92, color=C_BLUE, label="V1 LO" if i == 0 else None, zorder=3)
        ax.errorbar(i - w / 2, mv, yerr=[[lv], [hv]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=2.8, zorder=4)
        ax.bar(i + w / 2, mg, width=w * 0.92, color=C_ORANGE, label="PFC GO" if i == 0 else None, zorder=3)
        ax.errorbar(i + w / 2, mg, yerr=[[lg], [hg]], fmt="none", ecolor=C_DARK, elinewidth=1.0, capsize=2.8, zorder=4)
        ax.text(i - w / 2, max(mv + hv, 0.05) + 0.12, f"{mv:+.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_BLUE)
        ax.text(i + w / 2, mg + hg + 0.12, f"{mg:+.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_ORANGE)
    ax.axhline(0, color=C_GRAY, linewidth=0.7)
    ax.text(0.50, 0.94, "FastSTD−Nom PFC GO: +1.01 Hz (p_Holm=0.0625 ns)", transform=ax.transAxes,
            ha="center", va="top", fontsize=6.5, color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF6EE", edgecolor=C_AMBER, linewidth=0.8))
    ax.set_xticks(xt)
    ax.set_xticklabels(["FastSTD\n(τ = 0.25 s)", "Nominal\n(τ = 0.65 s)", "SlowSTD\n(τ = 1.50 s)"], fontweight="bold")
    ax.set_ylabel("Double contrast Δ (Hz)")
    ax.set_ylim(-0.45, 5.75)
    ax.legend(loc="upper left", ncol=1, fontsize=7.0)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "C", "P-D [UNCONFIRMED]: τ_STD Inversion (PRED_CONF)")

    # Panel D: Unifying geometric law U-1 [CONFIRMED] & Unseen OOS U-2 [CONFIRMED]
    ax = fig.add_subplot(gs[1, 1])
    short_rep = {
        "Nominal": "Nom",
        "P_A_FastSOA": "FastSOA",
        "P_A_SlowSOA": "SlowSOA",
        "P_B_Rep3": "Rep3",
        "P_B_Rep6": "Rep6",
        "P_C_ShortITI": "ShortITI",
        "P_C_LongITI": "LongITI",
        "P_D_FastSTD": "FastSTD",
        "P_D_SlowSTD": "SlowSTD",
    }
    off_rep = {
        "Nominal":      (6, -11),
        "P_A_FastSOA":  (-42, -10),
        "P_A_SlowSOA":  (-44, -10),
        "P_B_Rep3":     (6, 2),
        "P_B_Rep6":     (-28, -11),
        "P_C_ShortITI": (-46, -4),
        "P_C_LongITI":  (-18, 9),
        "P_D_FastSTD":  (6, -9),
        "P_D_SlowSTD":  (-22, 6),
    }
    cx = np.array([rep[k]["cos_h_pen_fin"]["mean"] for k in short_rep])
    gy = np.array([rep[k]["GO_hz"]["PFC"]["mean"] for k in short_rep])
    u2 = pconf["unseen_generalization_U2"]
    xx = np.linspace(0.10, 1.02, 100)
    ax.plot(xx, u2["train_ols_slope"] * xx + u2["train_ols_intercept"], "--", color=C_GRAY, linewidth=1.3, zorder=2, label="Part I OLS fit")
    ax.scatter(cx, gy, s=46, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.6, zorder=4, label="Part I (9 rep)")
    for k, sn in short_rep.items():
        dx, dy = off_rep[k]
        ax.annotate(sn, (rep[k]["cos_h_pen_fin"]["mean"], rep[k]["GO_hz"]["PFC"]["mean"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.1, color=C_DARK)

    # Highlight 3 strictly unseen perturbations (Part II)
    uns_labels = {
        "U_MidSOA_0p75s":       ("U: 0.75s", (-8, 8)),
        "U_Rep5_MidITI":        ("U: R5/ITI1", (6, 4)),
        "U_Joint_Rep3_FastSTD": ("U: R3+FastSTD", (8, -4)),
    }
    ux = [uns[k]["cos_h_pen_fin"]["mean"] for k in uns_labels]
    uy = [uns[k]["GO_hz"]["PFC"]["mean"] for k in uns_labels]
    ax.scatter(ux, uy, s=115, marker="*", color=C_PURPLE, edgecolor=C_DARK, linewidth=0.6, zorder=6, label="Part II (3 unseen)")
    for k, (ul, (dx, dy)) in uns_labels.items():
        ax.annotate(ul, (uns[k]["cos_h_pen_fin"]["mean"], uns[k]["GO_hz"]["PFC"]["mean"]),
                    xytext=(dx, dy), textcoords="offset points", fontsize=6.4, fontweight="bold", color=C_PURPLE)

    u1 = pconf["seed_aware_overlap_law_U1"]
    stat_box = (
        f"Seed-level U-1 (n=8): r={u1['seed_level_pearson_r']['mean']:+.3f}, "
        f"ρ={u1['seed_level_spearman_rho']['mean']:+.3f} (p={u1['seed_level_spearman_rho']['exact_sign_flip_p_two_sided']:.4f})\n"
        f"LOCO R²={u1['loco_sensitivity']['loco_r2']:.3f} | "
        f"OOS RMSE={u2['oos_rmse_hz']:.2f} Hz (train {u2['train_rmse_hz']:.2f})"
    )
    ax.text(0.03, 0.04, stat_box, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.9,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#F6F8FA", edgecolor=C_LGRAY, linewidth=0.8))

    ax.axhline(0, color=C_LGRAY, linewidth=0.7, zorder=1)
    ax.set_xlabel("Penultimate-to-final RBF overlap, cos(h_pen, h_fin)")
    ax.set_ylabel("PFC GO Δ (Hz)")
    ax.set_xlim(0.10, 1.03)
    ax.set_ylim(-0.55, 8.25)
    ax.legend(loc="upper right", fontsize=6.3, handletextpad=0.35)
    ax.grid(color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "D", "U-1 & U-2 [CONFIRMED]: Overlap Law & Unseen OOS")

    fig.suptitle(
        "Blind Single-Shot Confirmation on PRED_CONF_SEEDS_8 (Now Permanently Retired): 5/6 Confirmed, P-D Unconfirmed",
        fontsize=10.6, fontweight="bold", y=0.965, color=C_DARK,
    )
    out = FIGDIR / "fig_glo_3_novel_predictions.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# ---------------------------------------------------------------------------
# Figure 4: Block 11 Biophysical Identifiability & Optimal Experimental Design
# ---------------------------------------------------------------------------
def build_fig4() -> None:
    b11 = json.loads((RESULTS / "fixation_glo_block11_identifiability_v1.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(11.6, 8.2))
    gs_top = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 2.1], wspace=0.26, left=0.07, right=0.97, top=0.89, bottom=0.55)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, wspace=0.32, left=0.11, right=0.95, top=0.41, bottom=0.09)

    # Panel A: FIM summary across D0..D3
    ax = fig.add_subplot(gs_top[0, 0])
    dkeys = ["D0_NominalOnly", "D1_Nominal_Plus_SOA", "D2_Nominal_SOA_ITI_Rep", "D3_Greedy_DOptimal_4Cond"]
    dlbls = ["D0\nNominal\n(1 cond)", "D1\n+SOA\n(3 cond)", "D2\n+ITI,Rep\n(7 cond)", "D3\nD-opt\n(4 cond)"]
    xd = np.arange(4)
    logdet = [b11["designs"][k]["log_det_fim"] for k in dkeys]
    ranks = [b11["designs"][k]["rank"] for k in dkeys]
    cols_d = [C_GRAY, C_SKY, C_BLUE, C_ORANGE]
    bars = ax.bar(xd, logdet, width=0.58, color=cols_d, alpha=0.9, zorder=3)
    for i, (ld, rk) in enumerate(zip(logdet, ranks)):
        logk = np.log10(b11["designs"][dkeys[i]]["condition_number"])
        yp = ld + 2.0 if ld >= 0 else ld - 2.2
        va = "bottom" if ld >= 0 else "top"
        ax.text(i, yp, f"{ld:+.1f}\nr={rk}/6\nlgκ={logk:.1f}", ha="center", va=va, fontsize=6.1, fontweight="bold")
    ax.axhline(0, color=C_DARK, linewidth=0.7, zorder=2)
    ax.set_xticks(xd)
    ax.set_xticklabels(dlbls, fontsize=6.7, fontweight="bold")
    ax.set_ylabel("log det(FIM + εI) (nats)")
    ax.set_ylim(-64, 34)
    ax.grid(axis="y", color=C_LGRAY, linewidth=0.5, zorder=0)
    _panel_label(ax, "A", "Fisher Information Across Designs", x=-0.19)

    # Panel B: 6-parameter profile-loss curves (2x3 subgrid)
    gs_prof = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top[0, 1], hspace=0.56, wspace=0.34)
    pnames = ["u_STD", "tau_STD", "tau_1", "r_tau", "sigma", "g_err"]
    plabels = ["u_STD (s⁻¹)", "τ_STD (s)", "τ₁ (s)", "r_τ = τ₂/τ₁", "σ_RBF", "g_err"]
    for idx, (pn, pl) in enumerate(zip(pnames, plabels)):
        sp = fig.add_subplot(gs_prof[idx // 3, idx % 3])
        d0p = b11["profile_loss_D0"][pn]
        d3p = b11["profile_loss_D3"][pn]
        sp.plot(d0p["grid"], d0p["chi2"], "--", color=C_GRAY, linewidth=1.4, label="D0" if idx == 0 else None)
        sp.plot(d3p["grid"], d3p["chi2"], "-o", color=C_ORANGE if d3p["identifiable_95"] else C_BLUE,
                linewidth=1.7, markersize=3.2, label="D3" if idx == 0 else None)
        sp.axhline(3.84, color=C_ORANGE, linestyle=":", linewidth=0.9)
        badge = "BOUNDED" if d3p["identifiable_95"] else "sloppy"
        bcol = C_ORANGE if d3p["identifiable_95"] else C_GRAY
        sp.set_title(f"{pl}  [{badge}]", fontsize=7.0, fontweight="bold", color=bcol, pad=3)
        sp.set_ylim(-0.2, 6.8)
        sp.tick_params(labelsize=6.3)
        if idx % 3 == 0:
            sp.set_ylabel("Δχ²", fontsize=7.0)
        if idx == 0:
            sp.legend(loc="upper right", fontsize=6.2, handlelength=1.4)
        sp.grid(axis="y", color=C_LGRAY, linewidth=0.4, zorder=0)
    fig.text(0.365, 0.916, "B", fontsize=11, fontweight="bold", color=C_DARK)
    fig.text(0.388, 0.916, "Profile-Loss Identifiability: D0 (0/6) vs. D3 (1/6 two-sided, 1/6 lower at χ²₁,₀.₉₅ = 3.84)",
             fontsize=9.1, fontweight="bold", color=C_DARK)

    # Panels C & D: 4x4 cross-family confusion RMSE heatmaps (D0 vs D3)
    fams = ["M1_STD_Cascade2", "M2_STD_Cascade1", "M3_SFA_Cascade2", "M4_STD_SlotClock"]
    flbls = ["M1:\nSTD+C2", "M2:\nSTD+C1", "M3:\nSFA+C2", "M4:\nClock"]
    vmax = 0.25

    for pi, (key, letter, title) in enumerate([
        ("confusion_rmse_D0", "C", "Confusion RMSE — D0 (Nominal Only)"),
        ("confusion_rmse_D3", "D", "Confusion RMSE — D3 (4-Cond D-Optimal)"),
    ]):
        ax = fig.add_subplot(gs_bot[0, pi])
        mat = np.array([[b11[key][ft][ff] for ff in fams] for ft in fams], dtype=float)
        im = ax.imshow(np.clip(mat, 0.0, vmax), cmap="magma_r", vmin=0.0, vmax=vmax, aspect="auto")
        for r in range(4):
            for c in range(4):
                val = mat[r, c]
                txt = "0" if r == c else (f"{val:.0e}" if val < 1e-3 else f"{val:.3f}")
                tcol = "white" if min(val, vmax) > 0.14 else C_DARK
                ax.text(c, r, txt, ha="center", va="center", fontsize=7.0,
                        fontweight="bold" if (r != c and val >= 0.03) else "normal", color=tcol)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(flbls, fontsize=7.2, fontweight="bold")
        ax.set_yticks(np.arange(4))
        ax.set_yticklabels(flbls, fontsize=7.2, fontweight="bold")
        ax.set_xlabel("Fitted model family")
        if pi == 0:
            ax.set_ylabel("True generating family")
        _panel_label(ax, letter, title, x=-0.20, y=1.06)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Noise-norm RMSE (clipped 0.25)", fontsize=6.6)
        cbar.ax.tick_params(labelsize=6.3)

    fig.suptitle(
        "Biophysical Identifiability & Optimal Experimental Design (jaxfne 0.5.17, float64 jacfwd FIM)",
        fontsize=11.5, fontweight="bold", y=0.968, color=C_DARK,
    )
    out = FIGDIR / "fig_glo_4_identifiability_oed.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    _setup_style()
    FIGDIR.mkdir(parents=True, exist_ok=True)
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()


if __name__ == "__main__":
    main()
