#!/usr/bin/env python3
"""Generate Fixation v3 figures from sealed Stage 1 temporal representation & objective JSON."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IN_JSON = ROOT / "results" / "fixation_boat" / "stage1_temporal_representation_and_objectives_2025.json"
OUT_FIG1 = ROOT / "paper" / "_archive" / "jomission_fixation_v3" / "figures" / "fig_fixation_v3_temporal_representation_and_objectives.png"
OUT_FIG2 = ROOT / "paper" / "_archive" / "jomission_fixation_v3" / "figures" / "fig_fixation_v3_bio_readout_learning.png"

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def main() -> None:
    d = json.loads(IN_JSON.read_text(encoding="utf-8"))
    p1 = d["part1_temporal_representations"]
    p2 = d["part2_valley_free_objectives"]
    p3 = d["part3_discriminating_bio_readout_arms"]

    # --- Figure 1: Temporal Representations T0..T3 & Valley-Free Objectives (1x3) ---
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=220)
    fig.subplots_adjust(wspace=0.35, left=0.06, right=0.95, top=0.86, bottom=0.18)

    # Panel A: R^2_v and R^2_p from position-only 4-ch u_p(t)
    ax = axes[0]
    dec = p1["decoding_from_position_only"]
    t_keys = ["T0_memoryless_LIF", "T1_fast_slow_syn_filters", "T2_adaptive_LIF_relay", "T3_heterog_recurrent_LIF"]
    t_lbls = ["T0\nLIF", "T1\nFast-Slow", "T2\nAdapt.", "T3\nRecur."]
    r2v = [max(-0.8, dec[k]["R2_v_test"]) for k in t_keys]
    r2p = [dec[k]["R2_p_test"] for k in t_keys]
    xt = np.arange(len(t_keys))
    ax.bar(xt - 0.18, r2v, 0.34, color="#1f4e78", label=r"Velocity $R^2_v$")
    ax.bar(xt + 0.18, r2p, 0.34, color="#d95f02", label=r"Position $R^2_p$")
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(xt)
    ax.set_xticklabels(t_lbls)
    ax.set_ylim(-0.90, 1.05)
    ax.set_ylabel(r"Held-out decoding $R^2$")
    ax.set_title(r"A. Position-only temporal decoding ($T_0$--$T_3$)")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Spearman alignment with sustained fixation (O1 vs O2 vs O3)
    ax = axes[1]
    o_lbls = [r"$O_1$ Norm. $J$", r"$O_2$ Shaped", r"$O_3$ Lyap+Dwell"]
    # Plot |rho| with sign noted or signed rho_s
    rhos = [p2["spearman_O1_J_vs_sust"], p2["spearman_O2_shaped_vs_sust"], p2["spearman_O3_lyap_dwell_vs_sust"]]
    xo = np.arange(3)
    ax.bar(xo, rhos, 0.50, color=["#b2182b", "#31a354", "#1f4e78"])
    ax.axhline(0.0, color="#333333", lw=0.8)
    ax.set_xticks(xo)
    ax.set_xticklabels(o_lbls)
    ax.set_ylim(-0.60, 1.10)
    ax.set_ylabel(r"Spearman $\rho_s(\mathrm{Obj}, \mathrm{sust})$")
    ax.set_title("B. Objective alignment with sustained fixation")

    # Panel C: Shaped O2 landscape on 5x5 (w_p, w_d)
    ax = axes[2]
    wp_g = p2["wp_grid"]
    wd_g = p2["wd_grid"]
    o2_mat = np.zeros((len(wd_g), len(wp_g)))
    for c in p2["grid_cells"]:
        o2_mat[wd_g.index(c["w_d"]), wp_g.index(c["w_p"])] = c["shaped_O2_mean"]
    im = ax.imshow(o2_mat, origin="lower", aspect="auto", cmap="YlGnBu")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"Shaped reward $O_2$")
    ax.set_xticks(np.arange(len(wp_g)))
    ax.set_xticklabels([f"{v:.2f}" for v in wp_g])
    ax.set_yticks(np.arange(len(wd_g)))
    ax.set_yticklabels([f"{v:.2f}" for v in wd_g])
    ax.set_xlabel(r"Restoring weight $w_p$")
    ax.set_ylabel(r"Damping weight $w_d$")
    ax.set_title(r"C. Valley-free $O_2$ landscape ($T_1$ filters)")

    OUT_FIG1.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG1, dpi=220)
    plt.close(fig)

    # --- Figure 2: Discriminating Biological Readout Learning B0..B2 vs Constructive T1 (1x2) ---
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=220)
    fig.subplots_adjust(wspace=0.30, left=0.07, right=0.97, top=0.86, bottom=0.18)

    ax = axes[0]
    b_keys = ["B0_legacy_obj_fast_slow", "B1_shaped_obj_fast_slow", "B2_shaped_obj_local_node_pert"]
    b_lbls = ["B0\nLegacy Obj", "B1\nShaped O2", "B2\nNode-Pert", "Constructive\nT1 Ctrl"]
    acq_v = [p3[k]["ep60_eval"]["acquisition_rate"] for k in b_keys] + [p1["constructive_T1_fast_slow_control_kv0"]["acquisition_rate"]]
    sust_v = [p3[k]["ep60_eval"]["sustained_fixation_rate"] for k in b_keys] + [p1["constructive_T1_fast_slow_control_kv0"]["sustained_fixation_rate"]]
    xb = np.arange(4)
    ax.bar(xb - 0.18, acq_v, 0.34, color="#6baed6", label="Acquisition")
    ax.bar(xb + 0.18, sust_v, 0.34, color="#1f4e78", label="Sustained")
    ax.axvline(2.5, color="#888888", ls=":", lw=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Fraction of starts ($n=20$)")
    ax.set_title(r"A. Biological readout ($B_0$--$B_2$) vs. constructive $T_1$")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    j_v = [p3[k]["ep60_eval"]["normative_J_mean"] for k in b_keys] + [p1["constructive_T1_fast_slow_control_kv0"]["normative_J_mean"]]
    ax.bar(xb, j_v, 0.48, color=["#756bb1", "#31a354", "#d95f02", "#1f4e78"])
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls)
    ax.set_ylabel(r"Normative cost $J$ (ep 60)")
    ax.set_title(r"B. Normative cost on $T_1$ fast--slow basis ($k_v=0$)")

    OUT_FIG2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG2, dpi=220)
    plt.close(fig)
    print(f"Wrote {OUT_FIG1} and {OUT_FIG2}")


if __name__ == "__main__":
    main()
