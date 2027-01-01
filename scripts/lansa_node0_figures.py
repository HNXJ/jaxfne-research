#!/usr/bin/env python3
"""Render 4 publication-grade Node 0 figures from results/lansa_nulls/node0_replay/summary.json.

Zero re-simulation; enforces text_overlaps() == 0 on every figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import e2_motif_figure as mf  # noqa: E402
import e2_scorer as sc  # noqa: E402

VIS_SCRIPTS = Path("/home/hamm/.gemini/config/skills/match-visual-style/scripts")
if VIS_SCRIPTS.is_dir():
    sys.path.insert(0, str(VIS_SCRIPTS))
    from text_overlaps import text_overlaps  # noqa: E402
else:
    text_overlaps = None

SUMMARY_JSON = ROOT / "results" / "lansa_nulls" / "node0_replay" / "summary.json"
FIG_DIR = ROOT / "results" / "lansa_nulls" / "node0_replay" / "figures"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save_and_check(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    if text_overlaps is not None:
        hits = text_overlaps(fig, pad_pct=0.5)
        if hits:
            raise RuntimeError(f"Text overlap detected in {out_path.name}: {hits}")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1(data: dict) -> Path:
    """Fig 1: Primary Hagen 2016 vs Empirical spectrolaminar depth profiles."""
    b_ab = (sc.F >= 10.0) & (sc.F <= 30.0)
    b_gm = (sc.F >= 50.0) & (sc.F <= 150.0)
    emp_ab = sc.PROTO[:, b_ab].mean(axis=1)
    emp_gm = sc.PROTO[:, b_gm].mean(axis=1)
    z = mf.CHANNELS

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.2), sharey=True, constrained_layout=True)
    panels = [
        ("Empirical (Mendoza-Halliday)", emp_ab, emp_gm, None),
        ("Stage2:Ref (n=10)", "Stage2:Ref", "primary", "rws"),
        ("Stage2:A2 (n=10)", "Stage2:A2_tau3p0_rm", "primary", "rws"),
        ("T8B:drev (n=3)", "T8B:drev", "primary", "rws"),
    ]
    for ax, item in zip(axes, panels):
        title = item[0]
        if item[3] is None:
            ax.plot(item[1], z, color="#1f77b4", lw=2.2, label="Alpha-Beta (10-30 Hz)")
            ax.plot(item[2], z, color="#d62728", lw=2.2, label="Gamma (50-150 Hz)")
        else:
            grp = data["primary_groups"][item[1]]
            pk = grp["kernels"]["primary"]
            ax.plot(pk["mean_prof_ab"], z, color="#1f77b4", lw=2.2, label="Node0 Primary AB")
            ax.plot(pk["mean_prof_gm"], z, color="#d62728", lw=2.2, label="Node0 Primary GM")
            ax.text(
                0.04,
                0.04,
                f"r_ab={pk['r_ab']['mean']:.2f}\nr_gm={pk['r_gm']['mean']:.2f}",
                transform=ax.transAxes,
                fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9),
            )
        ax.axhline(0.0, color="#888888", ls="--", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("Normalized power")
        ax.set_xlim(0.0, 1.05)

    axes[0].set_ylabel("Depth rel. L4 (0 = L4, -0.6 = pia)")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", frameon=True, framealpha=0.9)
    out = FIG_DIR / "fig1_node0_spectrolaminar_profiles.png"
    _save_and_check(fig, out)
    return out


def make_fig2(data: dict) -> Path:
    """Fig 2: Primary reconstruction across arms & 11 anatomical/biophysical brackets."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2))
    fig.subplots_adjust(left=0.06, right=0.95, top=0.90, bottom=0.18, wspace=0.56)

    arms = ["Stage2:Ref", "Stage2:W1_tau8_matchA1", "Stage2:A1_tau4p5_Q40", "Stage2:A2_tau3p0_rm", "T8B:ref", "T8B:drev", "T8B:rrev"]
    labels = ["S2:Ref", "S2:W1", "S2:A1", "S2:A2", "T8B:ref", "T8B:drev", "T8B:rrev"]
    x = np.arange(len(arms))
    w = 0.25
    n0_ab = [data["primary_groups"][a]["kernels"]["primary"]["r_ab"]["mean"] for a in arms]
    n0_gm = [data["primary_groups"][a]["kernels"]["primary"]["r_gm"]["mean"] for a in arms]
    lm_ab = [data["primary_groups"][a]["rws"]["Lminus_s015"]["r_ab"]["mean"] for a in arms]
    lm_gm = [data["primary_groups"][a]["rws"]["Lminus_s015"]["r_gm"]["mean"] for a in arms]
    ra_ab = [data["primary_groups"][a]["route_a_canon"]["r_ab"]["mean"] for a in arms]

    ax1.bar(x - w, lm_ab, width=w, color="#aec7e8", label="L- s015 r_ab")
    ax1.bar(x, ra_ab, width=w, color="#6baed6", label="Route A r_ab")
    ax1.bar(x + w, n0_ab, width=w, color="#08519c", label="Node0 Primary r_ab")
    ax1.plot(x + w, n0_gm, "o-", color="#d62728", lw=1.6, ms=4.5, label="Node0 Primary r_gm")
    ax1.plot(x - w, lm_gm, "s--", color="#ff9896", lw=1.2, ms=3.5, label="L- s015 r_gm")
    ax1.axhline(0.6, color="#2ca02c", ls="--", lw=1.0, label="r = 0.60 gate")
    ax1.axhline(0.0, color="#444444", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax1.set_ylabel("Motif Pearson r", labelpad=14)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_title("A. Primary vs Route A & L- s015")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.8, frameon=True, framealpha=0.92)

    brackets = [
        "primary", "morph_l4_pyr", "morph_l4_stellate", "morph_deep_l5l6",
        "bounds_eph1", "rm_shunted_3400", "ampa_70_30", "ampa_30_70",
        "disk_r400", "soma_scatter_75", "pia_csf_wm_images",
    ]
    ref_k = data["primary_groups"]["Stage2:Ref"]["kernels"]
    y = np.arange(len(brackets))
    ab_b = [ref_k[b]["r_ab"]["mean"] for b in brackets]
    gm_b = [ref_k[b]["r_gm"]["mean"] for b in brackets]
    ax2.barh(y - 0.18, ab_b, height=0.35, color="#1f77b4", label="Stage2:Ref r_ab")
    ax2.barh(y + 0.18, gm_b, height=0.35, color="#d62728", label="Stage2:Ref r_gm")
    ax2.axvline(0.6, color="#2ca02c", ls="--", lw=1.0)
    ax2.axvline(0.0, color="#444444", lw=0.7)
    ax2.set_yticks(y)
    ax2.set_yticklabels(brackets)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.90, 0.90)
    ax2.set_xlabel("Stage2:Ref Pearson r", labelpad=8)
    ax2.set_title("B. Stage2:Ref Across 11 Biophysical Brackets")
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig2_node0_mechanism_ordering_and_brackets.png"
    _save_and_check(fig, out)
    return out


def make_fig3(data: dict) -> Path:
    """Fig 3: OCMA burst excision (k=6 SD) & recording-reference sensitivity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4), constrained_layout=True)

    b_arms = ["Ref", "W1_tau8_matchA1", "A1_tau4p5_Q40", "A2_tau3p0_rm"]
    b_labels = ["Ref", "W1", "A1", "A2"]
    k6 = data["stage2_burst_stratification"]["by_threshold"]["k6_SD"]["arms"]
    x = np.arange(len(b_arms))
    full_m = [k6[a]["full"]["r_ab"]["mean"] for a in b_arms]
    ib_m = [k6[a]["interburst"]["r_ab"]["mean"] for a in b_arms]
    br_m = [k6[a]["burst_only"]["r_ab"]["mean"] if k6[a]["burst_only"]["r_ab"] else np.nan for a in b_arms]

    ax1.bar(x - 0.25, full_m, width=0.25, color="#1f77b4", label="Full 6 s")
    ax1.bar(x, ib_m, width=0.25, color="#2ca02c", label="Interburst (excised)")
    ax1.bar(x + 0.25, br_m, width=0.25, color="#ff7f0e", label="Burst-only")
    ax1.axhline(0.6, color="#2ca02c", ls="--", lw=1.0)
    ax1.axhline(0.0, color="#444444", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(b_labels)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel("Node0 Primary r_ab")
    ax1.set_title("A. Stage 2 Burst Stratification (k=6 SD)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    modes = ["primary", "ref_car", "ref_bipolar", "ref_csd_1d"]
    mlabs = ["Unipolar", "CAR", "Bipolar", "1D CSD"]
    xm = np.arange(len(modes))
    ref_k = data["primary_groups"]["Stage2:Ref"]["kernels"]
    a2_k = data["primary_groups"]["Stage2:A2_tau3p0_rm"]["kernels"]
    ax2.plot(xm, [ref_k[m]["r_ab"]["mean"] for m in modes], "o-", color="#1f77b4", lw=2.0, label="Ref r_ab")
    ax2.plot(xm, [ref_k[m]["r_gm"]["mean"] for m in modes], "s-", color="#d62728", lw=2.0, label="Ref r_gm")
    ax2.plot(xm, [a2_k[m]["r_ab"]["mean"] for m in modes], "o--", color="#6baed6", lw=1.6, label="A2 r_ab")
    ax2.plot(xm, [a2_k[m]["r_gm"]["mean"] for m in modes], "s--", color="#fc9272", lw=1.6, label="A2 r_gm")
    ax2.axhline(0.6, color="#2ca02c", ls="--", lw=1.0)
    ax2.axhline(0.0, color="#444444", lw=0.7)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(mlabs)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_ylabel("Motif Pearson r")
    ax2.set_title("B. Recording-Reference Sensitivity")
    ax2.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.9)

    out = FIG_DIR / "fig3_node0_burst_and_reference.png"
    _save_and_check(fig, out)
    return out


def make_fig4(data: dict) -> Path:
    """Fig 4: Separately reported O38S secondary cohort (45 distinct trajectories, 9 arms)."""
    arms = ["pc_ref", "pc_flat", "pc_rev", "v1", "mt", "mst", "teo", "chc", "shape"]
    o38 = data["secondary_o38s"]["arms"]
    x = np.arange(len(arms))
    w = 0.28

    n0_ab = [o38[a]["kernels"]["primary"]["r_ab"]["mean"] for a in arms]
    n0_gm = [o38[a]["kernels"]["primary"]["r_gm"]["mean"] for a in arms]
    lm_ab = [o38[a]["rws"]["Lminus_s015"]["r_ab"]["mean"] for a in arms]
    lm_gm = [o38[a]["rws"]["Lminus_s015"]["r_gm"]["mean"] for a in arms]

    fig, ax = plt.subplots(figsize=(10.5, 4.3), constrained_layout=True)
    ax.bar(x - w, lm_ab, width=w, color="#aec7e8", label="L- s015 r_ab")
    ax.bar(x, n0_ab, width=w, color="#08519c", label="Node0 Primary r_ab")
    ax.bar(x + w, n0_gm, width=w, color="#d62728", label="Node0 Primary r_gm")
    ax.plot(x - w, lm_gm, "s--", color="#ff9896", lw=1.2, ms=4.0, label="L- s015 r_gm")
    ax.axhline(0.6, color="#2ca02c", ls="--", lw=1.0, label="r = 0.60 gate")
    ax.axhline(0.0, color="#444444", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Motif Pearson r")
    ax.set_title("Secondary O38S Cohort (45 Distinct Trajectories, n=5/arm): Node 0 Primary vs L- s015")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig4_node0_o38s_secondary_cohort.png"
    _save_and_check(fig, out)
    return out


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    outs = [make_fig1(data), make_fig2(data), make_fig3(data), make_fig4(data)]
    print("WROTE_FIGURES=" + ",".join(str(p) for p in outs))


if __name__ == "__main__":
    main()
