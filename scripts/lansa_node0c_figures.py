#!/usr/bin/env python3
"""Render 3 publication-grade Node 0c figures from results/lansa_nulls/node0c_factorial/summary.json.

Zero re-simulation; enforces text_overlaps(fig, pad_pct=0.5) == 0 before savefig.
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
VIS_SCRIPTS = Path("/home/hamm/.gemini/config/skills/match-visual-style/scripts")
if VIS_SCRIPTS.is_dir():
    sys.path.insert(0, str(VIS_SCRIPTS))
    from text_overlaps import text_overlaps  # noqa: E402
else:
    text_overlaps = None

SUMMARY_JSON = ROOT / "results" / "lansa_nulls" / "node0c_factorial" / "summary.json"
FIG_DIR = ROOT / "results" / "lansa_nulls" / "node0c_factorial" / "figures"

plt.rcParams.update({
    "font.size": 8.2,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_NAME = {
    "T_targeting": "T (Target)",
    "K_kinetics": "K (Kinetics)",
    "G_axial": "G (Axial Ra)",
    "M_morphology": "M (Morph)",
    "R_reference": "R (Ref)",
}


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
    """Fig 1: Balanced 5-way ANOVA eta^2 (5 main + top 2-way + higher-order residual)."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    fig.subplots_adjust(left=0.14, right=0.98, top=0.88, bottom=0.14, wspace=0.35)

    for ax, grp, title in (
        (axes[0], data["primary_groups"]["Stage2:Ref"], "A. Stage2:Ref (n=10): 5-Way ANOVA eta^2"),
        (axes[1], data["secondary_o38s"]["pc_ref"], "B. Secondary O38S:pc_ref (n=5): 5-Way ANOVA eta^2"),
    ):
        a_ab = grp["anova_r_ab"]
        a_gm = grp["anova_r_gm"]

        # Select 5 main + top 4 two-way by r_ab + higher_order
        two_sorted = sorted(a_ab["two_way_eta2"].items(), key=lambda kv: kv[1], reverse=True)[:4]
        keys = list(a_ab["main_eta2"].keys()) + [k for k, _ in two_sorted] + ["higher_order_eta2"]
        labels = []
        vals_ab = []
        vals_gm = []
        for k in keys:
            if k in a_ab["main_eta2"]:
                labels.append(SHORT_NAME[k])
                vals_ab.append(a_ab["main_eta2"][k])
                vals_gm.append(a_gm["main_eta2"][k])
            elif k == "higher_order_eta2":
                labels.append("Higher-order (unnorm.)")
                vals_ab.append(a_ab["higher_order_eta2"])
                vals_gm.append(a_gm["higher_order_eta2"])
            else:
                p1, p2 = next((a, b) for a in SHORT_NAME for b in SHORT_NAME if f"{a}x{b}" == k)
                labels.append(f"{SHORT_NAME[p1].split()[0]}x{SHORT_NAME[p2].split()[0]}")
                vals_ab.append(a_ab["two_way_eta2"][k])
                vals_gm.append(a_gm["two_way_eta2"][k])

        y = np.arange(len(labels))[::-1]
        h = 0.36
        ax.barh(y + h / 2, vals_ab, height=h, color="#1f77b4", label="r_ab (10-30 Hz)")
        ax.barh(y - h / 2, vals_gm, height=h, color="#d62728", label="r_gm (50-150 Hz)")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlim(0.0, max(0.75, max(vals_ab + vals_gm) * 1.15))
        ax.set_xlabel("Variance Share (eta^2, SS / SS_total)")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig1_node0c_anova_variance_decomposition.png"
    _save_and_check(fig, out)
    return out


def make_fig2(data: dict) -> Path:
    """Fig 2: Stage2:Ref r_ab heatmaps (T x M at G=150,K=15 and T x G at M=L5E_mean,K=15) across R."""
    s2 = np.asarray(data["primary_groups"]["Stage2:Ref"]["r_ab_mean_5d"])  # (4,3,3,4,3)
    t_labs = ["distal", "prox", "somatic(ctrl)", "basal"]
    m_labs = ["L5_mean", "L5_j4a", "L5_oi15", "L6_51-2a"]
    g_labs = ["Ra=75", "Ra=150", "Ra=300"]
    r_labs = ["unipolar_inf", "guide_tube_200um", "pia_0um"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
    fig.subplots_adjust(left=0.09, right=0.91, top=0.90, bottom=0.10, wspace=0.25, hspace=0.35)

    im_ref = None
    for ri, r_lab in enumerate(r_labs):
        # Row 0: T x M at K=15 (idx 1), G=150 (idx 1)
        ax = axes[0, ri]
        mat = s2[:, 1, 1, :, ri]
        im_ref = ax.imshow(mat, vmin=-0.85, vmax=0.85, cmap="RdBu_r", aspect="auto")
        ax.set_xticks(range(4))
        ax.set_xticklabels(m_labs, rotation=20, ha="right")
        ax.set_yticks(range(4))
        ax.set_yticklabels(t_labs if ri == 0 else [])
        ax.set_title(f"{r_lab}: T x M (G=150, K=15)")
        for i in range(4):
            for j in range(4):
                col = "white" if abs(mat[i, j]) > 0.45 else "black"
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", color=col, fontsize=7.0)

        # Row 1: T x G at K=15 (idx 1), M=L5E_mean (idx 0)
        ax2 = axes[1, ri]
        mat2 = s2[:, 1, :, 0, ri]
        ax2.imshow(mat2, vmin=-0.85, vmax=0.85, cmap="RdBu_r", aspect="auto")
        ax2.set_xticks(range(3))
        ax2.set_xticklabels(g_labs)
        ax2.set_yticks(range(4))
        ax2.set_yticklabels(t_labs if ri == 0 else [])
        ax2.set_title(f"{r_lab}: T x G (M=L5E_mean, K=15)")
        for i in range(4):
            for j in range(3):
                col = "white" if abs(mat2[i, j]) > 0.45 else "black"
                ax2.text(j, i, f"{mat2[i, j]:+.2f}", ha="center", va="center", color=col, fontsize=7.0)

    cbar_ax = fig.add_axes([0.93, 0.15, 0.016, 0.70])
    fig.colorbar(im_ref, cax=cbar_ax, label="Stage2:Ref r_ab (10-30 Hz)")
    out = FIG_DIR / "fig2_node0c_targeting_axial_morphology_heatmaps.png"
    _save_and_check(fig, out)
    return out


def make_fig3(data: dict) -> Path:
    """Fig 3: Joint (r_ab, r_gm) scatter for 324 admissible vs 108 somatic control + 36 companion grid."""
    s2_ab = np.asarray(data["primary_groups"]["Stage2:Ref"]["r_ab_mean_5d"])
    s2_gm = np.asarray(data["primary_groups"]["Stage2:Ref"]["r_gm_mean_5d"])
    t_levels = data["design"]["T_LEVELS"]
    r_levels = data["design"]["R_LEVELS"]
    som_ti = t_levels.index("somatic")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.14, wspace=0.26)

    ax = axes[0]
    r_cols = {"unipolar_inf": "#1f77b4", "ref_guide_tube_200um": "#ff7f0e", "ref_pia_0um": "#2ca02c"}
    for ri, r_name in enumerate(r_levels):
        ab_r = s2_ab[:, :, :, :, ri]
        gm_r = s2_gm[:, :, :, :, ri]
        adm_mask = np.ones(ab_r.shape, dtype=bool)
        adm_mask[som_ti, :, :, :] = False
        ax.scatter(
            ab_r[adm_mask], gm_r[adm_mask], s=22, alpha=0.78, color=r_cols[r_name],
            marker="o", label=f"{r_name} (adm.)",
        )
        ax.scatter(
            ab_r[~adm_mask], gm_r[~adm_mask], s=32, alpha=0.85, facecolors="none",
            edgecolors=r_cols[r_name], marker="^", linewidths=1.1, label=f"{r_name} (som. ctrl)",
        )

    ax.axvline(0.60, color="#2ca02c", ls="--", lw=1.1, label="r_ab = 0.60")
    ax.axhline(0.30, color="#7f7f7f", ls=":", lw=1.0, label="r_gm = 0.30 / 0.60")
    ax.axhline(0.60, color="#7f7f7f", ls=":", lw=1.0)
    ax.set_xlim(-0.85, 1.00)
    ax.set_ylim(0.05, 0.72)
    ax.set_xlabel("Stage2:Ref r_ab (10-30 Hz)")
    ax.set_ylabel("Stage2:Ref r_gm (50-150 Hz)")
    ax.set_title("A. All 432 Cells: Admissible (324) vs Somatic Ctrl (108)")
    ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=6.4)

    # Panel B: Companion 36-cell all-layer SST grid
    ax2 = axes[1]
    c_ab = np.asarray(data["primary_groups"]["Stage2:Ref"]["companion_r_ab_mean_3d"])  # (4, 3, 3)
    x = np.arange(len(t_levels))
    w = 0.25
    for ri, r_name in enumerate(r_levels):
        # Plot K=15 ms (middle) as bars and min..max across K as error range
        y_mid = c_ab[:, 1, ri]
        y_min = np.min(c_ab[:, :, ri], axis=1)
        y_max = np.max(c_ab[:, :, ri], axis=1)
        ax2.bar(x + (ri - 1) * w, y_mid, width=w, color=r_cols[r_name], alpha=0.85, label=r_name)
        ax2.vlines(x + (ri - 1) * w, y_min, y_max, color="#222222", lw=1.3)

    ax2.axhline(0.60, color="#2ca02c", ls="--", lw=1.1)
    ax2.axhline(0.0, color="#444444", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["distal", "proximal", "somatic (ctrl)", "basal"])
    ax2.set_ylabel("Stage2:Ref r_ab (bars: K=15ms, ticks: 8-30ms)")
    ax2.set_title("B. Companion All-Layer SST Grid (36 Cells)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    out = FIG_DIR / "fig3_node0c_falsifier_and_companion_summary.png"
    _save_and_check(fig, out)
    return out


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    outs = [make_fig1(data), make_fig2(data), make_fig3(data)]
    print("WROTE_NODE0C_FIGURES=" + ",".join(str(p) for p in outs))


if __name__ == "__main__":
    main()
