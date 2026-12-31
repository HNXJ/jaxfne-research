"""Tier 3 Large (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) Rung 1: Autonomous Closed-Loop Fixation.

Additive module preserving Lite R1-R8 and Mid R1-R8 verbatim. Reuses frozen ``LiteR1Params``,
``build_adexeph_network("large")``, and tier-safe ``run_mid_closed_loop_trial`` under ``jaxfne==0.5.20``
with persistent XLA compilation caching (``enable_xla_cache()``), explicit authorization guard,
``eph_cross_area_edges == 0`` check, receipt-before-plot persistence with relative figure paths,
and 7-area V0-V3 Okabe-Ito figures.

Author: HN
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from jomission.fixation_boat.env import (
    Case2PDController,
    ShuffledCase2Controller,
    ZeroActionController,
)
from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _exact_sign_flip_p,
    _summary_stats,
    run_analytic_control_trial,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.mid_r1_fixation import run_mid_closed_loop_trial

LARGE_R1_DEV_SEEDS_10: list[int] = list(range(16101, 16111))


def generate_large_r1_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    receipt: dict[str, Any],
    fig_dir: Path,
) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    n_areas = len(net.areas)
    boundaries = [45 * i for i in range(1, n_areas)]
    yticks = [45 * i + 22 for i in range(n_areas)]
    seed0 = int(receipt["seeds"][0])

    # V0: 7-area Schematic & Ephaptic Kernel Isolation
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.0), dpi=250)
    plt.subplots_adjust(wspace=0.22, left=0.03, right=0.97, top=0.83, bottom=0.17)
    ax = axes[0]
    area_x = [1.32 * i for i in range(n_areas)]
    layer_y = {"S": 2.0, "M": 1.0, "D": 0.0}
    for xi, area in zip(area_x, net.areas):
        for lname, ly in layer_y.items():
            rect = plt.Rectangle((xi - 0.36, ly - 0.27), 0.72, 0.54, facecolor="#E8F1F8", edgecolor=OI_BLUE, lw=1.0)
            ax.add_patch(rect)
            ax.text(xi, ly, f"{area}({lname})\n12E+3PV", ha="center", va="center", fontsize=5.9, fontweight="bold")
        ax.annotate("", xy=(xi, 1.73), xytext=(xi, 1.27), arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.2})
        ax.annotate(
            "",
            xy=(xi, 0.27),
            xytext=(xi, 1.73),
            arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 0.85, "connectionstyle": "arc3,rad=0.24"},
        )
    for xi in area_x[:-1]:
        ax.annotate("", xy=(xi + 0.96, 1.0), xytext=(xi + 0.36, 2.0), arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.35})
        ax.annotate("", xy=(xi + 0.36, 0.0), xytext=(xi + 0.96, 0.0), arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.2, "ls": "--"})
    ax.set_xlim(-0.55, area_x[-1] + 0.55)
    ax.set_ylim(-0.55, 2.55)
    ax.axis("off")
    ax.set_title(f"A. Large R1 7-area laminar AdexEph (N={net.n_neurons})", fontsize=10, fontweight="bold")

    ax = axes[1]
    pos = net.positions_um
    ax.scatter(
        pos[net.is_exc, 0] / 1000.0, pos[net.is_exc, 2],
        color=OI_BLUE, s=18, alpha=0.85, label=f"E ({int(np.sum(net.is_exc))})",
    )
    ax.scatter(
        pos[~net.is_exc, 0] / 1000.0, pos[~net.is_exc, 2],
        color=OI_VERMILION, s=18, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})",
    )
    ax.invert_yaxis()
    ax.set_xlabel("Cortical axis x (mm, 5 mm inter-area spacing)", fontsize=9)
    ax.set_ylabel("Laminar depth z (µm)", fontsize=9)
    ax.set_title(f"B. Ephaptic kernel (0 cross-area / {len(net.eph_kernel['src'])} pairs)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p0 = fig_dir / "large_r1_v0_schematic.png"
    fig.savefig(p0, dpi=250)
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: Initial 1 s spontaneous raster
    fig, ax = plt.subplots(figsize=(10.2, 4.9), dpi=250)
    sp = spont_v1["spikes"]
    t_idx, n_idx = np.nonzero(sp)
    ax.scatter(t_idx * 0.1, n_idx, s=1.2, c=np.where(net.is_exc[n_idx], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.7, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(list(net.areas), fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Time (ms, dt=0.1 ms)", fontsize=9)
    ax.set_ylabel("Neuron index (blue=E, vermilion=PV)", fontsize=9)
    ax.set_title(f"Large R1 V1. Spontaneous 1.0 s AdexEph TFNE raster (α=0.02, seed={seed0})", fontsize=10.5, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = fig_dir / "large_r1_v1_spont_raster.png"
    fig.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Closed-loop trial raster + 2D trajectory + radial convergence
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.84, bottom=0.16)
    ax = axes[0]
    t_ms, n_id = np.nonzero(tr["spikes_1ms"])
    ax.scatter(t_ms, n_id, s=1.0, c=np.where(net.is_exc[n_id], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.65, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(list(net.areas), fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_title(f"A. Large R1 closed-loop raster (seed={seed0})", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tp = tr["traj_p"]
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, edgecolor=OI_GREEN, lw=1.4, ls="--", label="Target r=1"))
    ax.plot(tp[:, 0], tp[:, 1], color=OI_BLUE, lw=1.8, label="Large AdexEph")
    ax.scatter([tp[0, 0]], [tp[0, 1]], color=OI_ORANGE, s=45, zorder=5, label="Start")
    ax.scatter([tp[-1, 0]], [tp[-1, 1]], color=OI_GREEN, s=45, zorder=5, label="End")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9)
    ax.set_title("B. 2D FixationBoat trajectory", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    tt = np.arange(len(tr["traj_r"])) * 20.0
    ax.plot(tt, tr["traj_r"], color=OI_BLUE, lw=1.8, label="Radius |p|")
    ax.axhline(1.0, color=OI_GREEN, lw=1.1, ls="--", label="Acq radius")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_ylabel("Distance from origin", fontsize=9)
    ax.set_title("C. Radial convergence & hold", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = fig_dir / "large_r1_v2_closed_loop.png"
    fig.savefig(p2, dpi=250)
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 10-seed summary atlas
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.07, right=0.97, top=0.83, bottom=0.19)
    ax = axes[0]
    labels_arm = ["Large\nα=0.02", "Large\nα=0.0", "Case2PD\nref", "Zero\nAction", "Shuffled\nCase2"]
    arm_keys = ["adexeph_alpha002", "adexeph_alpha000", "case2_pd_ref", "zero_action", "shuffled_case2"]
    cols = [OI_GREEN, OI_SKY, OI_BLUE, OI_ORANGE, OI_VERMILION]
    means = [receipt["arms"][k]["active_err"]["mean"] for k in arm_keys]
    lo = [m - receipt["arms"][k]["active_err"]["ci95_low"] for k, m in zip(arm_keys, means)]
    hi = [receipt["arms"][k]["active_err"]["ci95_high"] - m for k, m in zip(arm_keys, means)]
    ax.bar(np.arange(len(arm_keys)), means, yerr=[lo, hi], capsize=2.5, color=cols, edgecolor="white")
    ax.axhline(0.50, color="#333333", lw=0.9, ls="--", label="Gate LR1-G3 (<0.50)")
    ax.set_xticks(np.arange(len(arm_keys)))
    ax.set_xticklabels(labels_arm, fontsize=7.8)
    ax.set_ylabel("Mean active error (95% t₉ CI)", fontsize=9)
    ax.set_title("A. Large R1 10-seed closed-loop error", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    areas = list(net.areas)
    x = np.arange(len(areas))
    e_m = [receipt["area_rates_alpha002"][a]["E"]["mean"] for a in areas]
    pv_m = [receipt["area_rates_alpha002"][a]["PV"]["mean"] for a in areas]
    ax.bar(x - 0.18, e_m, width=0.34, color=OI_BLUE, label="E (gate 1-25 Hz)")
    ax.bar(x + 0.18, pv_m, width=0.34, color=OI_VERMILION, label="PV (gate 2-50 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Mean firing rate (Hz, n=10)", fontsize=9)
    ax.set_title("B. Large R1 laminar rates (α=0.02)", fontsize=10, fontweight="bold")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p3 = fig_dir / "large_r1_v3_atlas.png"
    fig.savefig(p3, dpi=250)
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)

    return paths


def run_large_r1_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR1Params = LiteR1Params(),
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_large_r1: bool = False,
    parent_commit: str = "b8c85713",
) -> dict[str, Any]:
    import jax
    import jaxfne

    if not owner_authorized_large_r1:
        raise PermissionError("Large R1 qualification requires owner_authorized_large_r1=True")

    cache_info = enable_xla_cache()
    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(LARGE_R1_DEV_SEEDS_10), tier="large"
    )
    net = build_adexeph_network("large")

    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=params.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=params.alpha_eph, params=params)

    rows_a02: list[dict[str, Any]] = []
    rows_a00: list[dict[str, Any]] = []
    rows_pd: list[dict[str, Any]] = []
    rows_zero: list[dict[str, Any]] = []
    rows_shuf: list[dict[str, Any]] = []
    trial_v2: dict[str, Any] | None = None

    for i, sv in enumerate(valid_seeds):
        r02 = run_mid_closed_loop_trial(
            net, seed=sv, alpha=params.alpha_eph, params=params, record_trace=(i == 0)
        )
        if i == 0:
            trial_v2 = r02
        rows_a02.append({k: v for k, v in r02.items() if k != "_trace"})
        rows_a00.append(run_mid_closed_loop_trial(net, seed=sv, alpha=0.0, params=params))
        rows_pd.append(run_analytic_control_trial(Case2PDController(), sv, params))
        rows_zero.append(run_analytic_control_trial(ZeroActionController(), sv, params))
        rows_shuf.append(run_analytic_control_trial(ShuffledCase2Controller(), sv, params))

    def _pack(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_completed": int(sum(1 for r in rows if r["completed"])),
            "success_rate": float(sum(1 for r in rows if r["completed"]) / len(rows)),
            "active_err": _summary_stats([r["mean_active_error"] for r in rows]),
            "final_radius": _summary_stats([r["final_radius"] for r in rows]),
        }

    area_rates_02 = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_a02]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_a02]),
        }
        for a in net.areas
    }
    max_cell_rate = float(max(r["max_cell_rate_hz"] for r in rows_a02))
    all_finite = bool(
        spont_v1["all_finite"]
        and all(r["all_finite"] for r in rows_a02)
        and all(r["all_finite"] for r in rows_a00)
    )
    g2_ok = bool(
        all_finite
        and max_cell_rate < 80.0
        and all(1.0 <= area_rates_02[a]["E"]["mean"] <= 25.0 for a in net.areas)
        and all(2.0 <= area_rates_02[a]["PV"]["mean"] <= 50.0 for a in net.areas)
    )

    err_02 = np.array([r["mean_active_error"] for r in rows_a02], dtype=np.float64)
    err_00 = np.array([r["mean_active_error"] for r in rows_a00], dtype=np.float64)
    err_z = np.array([r["mean_active_error"] for r in rows_zero], dtype=np.float64)
    err_s = np.array([r["mean_active_error"] for r in rows_shuf], dtype=np.float64)
    n_beat_zero = int(np.sum(err_02 < err_z))
    n_beat_shuf = int(np.sum(err_02 < err_s))
    p_vs_zero = _exact_sign_flip_p(err_z - err_02)
    p_vs_shuf = _exact_sign_flip_p(err_s - err_02)
    succ_02 = float(sum(1 for r in rows_a02 if r["completed"]) / len(rows_a02))
    g3_ok = bool(
        succ_02 >= 0.90
        and float(np.mean(err_02)) < 0.50
        and n_beat_zero == len(valid_seeds)
        and n_beat_shuf == len(valid_seeds)
    )

    r_e_diff = np.array([a["mean_e_rate_hz"] - b["mean_e_rate_hz"] for a, b in zip(rows_a02, rows_a00)], dtype=np.float64)
    vcorr_diff = np.array([a["v_pairwise_corr"] - b["v_pairwise_corr"] for a, b in zip(rows_a02, rows_a00)], dtype=np.float64)
    err_diff = err_02 - err_00
    g4_diag = {
        "active_err_diff_mean": float(np.mean(err_diff)),
        "active_err_diff": _summary_stats(err_diff),
        "active_err_p_sf": _exact_sign_flip_p(err_diff),
        "mean_e_rate_diff_hz": _summary_stats(r_e_diff),
        "mean_e_rate_p_sf": _exact_sign_flip_p(r_e_diff),
        "v_pairwise_corr_diff": _summary_stats(vcorr_diff),
        "v_pairwise_corr_p_sf": _exact_sign_flip_p(vcorr_diff),
    }

    dt005 = run_mid_closed_loop_trial(
        net, seed=valid_seeds[0], alpha=params.alpha_eph, params=params, dt_ms_override=0.05
    )
    rep2 = run_mid_closed_loop_trial(net, seed=valid_seeds[0], alpha=params.alpha_eph, params=params)
    rep1 = rows_a02[0]
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr")
    }
    max_rel_diff = max(rel_diffs.values())
    g5_ok = bool(
        dt005["all_finite"]
        and dt005["completed"]
        and dt005["max_cell_rate_hz"] < 80.0
        and max_rel_diff <= 0.01
    )

    receipt: dict[str, Any] = {
        "schema": "techtree_large_r1_fixation_v1",
        "tier": "large",
        "rung": "R1_fixation",
        "author": "HN",
        "parent_commit": parent_commit,
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(len(net.eph_kernel["src"])),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": bool(cache_info.get("enabled", False)),
        "empirical_omission_data_accessed": False,
        "seeds": valid_seeds,
        "params": params.__dict__,
        "alpha0_parity_g1": g1_parity,
        "spontaneous_1s_seed0": {
            "seed": int(valid_seeds[0]),
            "area_rates_hz": spont_v1["area_rates_hz"],
            "max_cell_rate_hz": spont_v1["max_cell_rate_hz"],
            "v_pairwise_corr": spont_v1["V_mV_corr"],
            "all_finite": spont_v1["all_finite"],
        },
        "arms": {
            "adexeph_alpha002": _pack(rows_a02),
            "adexeph_alpha000": _pack(rows_a00),
            "case2_pd_ref": _pack(rows_pd),
            "zero_action": _pack(rows_zero),
            "shuffled_case2": _pack(rows_shuf),
        },
        "area_rates_alpha002": area_rates_02,
        "max_cell_rate_hz_alpha002": max_cell_rate,
        "comparisons_g3": {
            "n_beat_zero_action": n_beat_zero,
            "p_sf_vs_zero_action": p_vs_zero,
            "n_beat_shuffled_case2": n_beat_shuf,
            "p_sf_vs_shuffled_case2": p_vs_shuf,
        },
        "ephaptic_ablation_g4": g4_diag,
        "dt_005_check": dt005,
        "repeat_run_check": {
            "seed": int(valid_seeds[0]),
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= 0.01),
        },
        "per_seed_alpha002": rows_a02,
        "per_seed_alpha000": rows_a00,
        "all_finite": all_finite,
        "gates": {
            "LR1-G1_alpha0_bitwise_parity": bool(g1_parity["passed"] and net.eph_cross_area_edges == 0),
            "LR1-G2_physiological_admissibility": g2_ok,
            "LR1-G3_autonomous_fixation": g3_ok,
            "LR1-G4_ephaptic_diagnostic_recorded": True,
            "LR1-G5_dt_robustness_and_determinism": g5_ok,
            "LR1-G6_visualizations_generated": False,
        },
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t0),
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None and trial_v2 is not None:
        fig_paths = generate_large_r1_v0_to_v3_figures(net, spont_v1, trial_v2, receipt, fig_dir)
        receipt["visualization"] = fig_paths
        receipt["gates"]["LR1-G6_visualizations_generated"] = True

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
