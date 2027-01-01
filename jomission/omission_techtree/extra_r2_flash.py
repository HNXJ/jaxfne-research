"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 2: Fixation + Laminar Flash.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1 v1/v2 verbatim.
Carries forward ``EXTRA_R1_V2_PARAMS`` (``kp_sens_pA=320.0``) + ``flash_duration_steps=3`` (60 ms)
and tier-safe ``run_mid_flash_trial`` under ``jaxfne==0.5.20`` with persistent XLA caching,
exact unchanged ``ER2-G1..ER2-G6`` gates matching ``MR2-G1..MR2-G6`` / ``LR2-G1..LR2-G6``
(+ ``eph_cross_area_edges == 0`` and exact ``{"V0","V1","V2","V3"}`` PNG ``> 1000 B`` check),
receipt-before-plot persistence with relative figure paths, and 10-area V0-V3 Okabe-Ito figures
with above-axes legends clearing ``PFC``.

Author: HN
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.extra_r1_fixation import EXTRA_R1_V2_PARAMS
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    _exact_sign_flip_p,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r2_flash import LiteR2Params
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.mid_r2_flash import (
    _paired_mid_flash_metrics,
    run_mid_flash_trial,
)

EXTRA_R2_DEV_SEEDS_10: list[int] = list(range(17111, 17121))
EXTRA_R2_PARAMS: LiteR2Params = LiteR2Params(r1=EXTRA_R1_V2_PARAMS, flash_duration_steps=3)

# Colorblind-safe 10-area palette (Okabe-Ito + Tol muted distinct shades)
EXTRA_AREA_COLORS: dict[str, str] = {
    "V1": OI_BLUE,
    "V2": "#332288",
    "V4": OI_SKY,
    "MT": "#117733",
    "TEO": OI_GREEN,
    "TE": "#88CCEE",
    "LIP": "#999999",
    "7A": "#CC79A7",
    "FEF": OI_ORANGE,
    "PFC": OI_VERMILION,
}


def generate_extra_r2_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    high_metrics: dict[str, Any],
    low_metrics: dict[str, Any],
    receipt: dict[str, Any],
    fig_dir: Path,
    *,
    flash_dur_ms: int = 60,
    fig_prefix: str = "extra_r2",
    label_prefix: str = "Extra R2",
) -> dict[str, str]:
    """Generate 10-area Extra R2 V0-V3 Okabe-Ito figures with non-overlapping above-axes legends."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    boundaries = [45 * i for i in range(1, n_areas)]
    yticks = [45 * i + 22 for i in range(n_areas)]
    seed0 = int(receipt["seeds"][0])
    n_exc = int(np.sum(net.is_exc))
    n_pv = int(np.sum(~net.is_exc))

    # V0: 10-area schematic highlighting V1(M) flash + ephaptic kernel
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 4.2), dpi=250)
    plt.subplots_adjust(wspace=0.18, left=0.02, right=0.98, top=0.79, bottom=0.17)
    ax = axes[0]
    area_x = [1.18 * i for i in range(n_areas)]
    layer_y = {"S": 2.0, "M": 1.0, "D": 0.0}
    for xi, area in zip(area_x, areas):
        for lname, ly in layer_y.items():
            fc = "#FDEBD0" if (area == "V1" and lname == "M") else "#E8F1F8"
            ec = OI_VERMILION if (area == "V1" and lname == "M") else OI_BLUE
            rect = plt.Rectangle((xi - 0.34, ly - 0.27), 0.68, 0.54, facecolor=fc, edgecolor=ec, lw=1.0)
            ax.add_patch(rect)
            ax.text(xi, ly, f"{area}({lname})\n12E+3PV", ha="center", va="center", fontsize=5.0, fontweight="bold")
        ax.annotate("", xy=(xi, 1.73), xytext=(xi, 1.27), arrowprops={"arrowstyle": "->", "color": OI_GREEN, "lw": 1.1})
        ax.annotate(
            "", xy=(xi, 0.27), xytext=(xi, 1.73),
            arrowprops={"arrowstyle": "->", "color": OI_SKY, "lw": 0.8, "connectionstyle": "arc3,rad=0.22"},
        )
    for xi in area_x[:-1]:
        ax.annotate("", xy=(xi + 0.84, 1.0), xytext=(xi + 0.34, 2.0), arrowprops={"arrowstyle": "->", "color": OI_BLUE, "lw": 1.2})
        ax.annotate("", xy=(xi + 0.34, 0.0), xytext=(xi + 0.84, 0.0), arrowprops={"arrowstyle": "->", "color": OI_VERMILION, "lw": 1.05, "ls": "--"})
    ax.set_xlim(-0.52, area_x[-1] + 0.52)
    ax.set_ylim(-0.55, 2.55)
    ax.axis("off")
    ax.set_title(f"A. {label_prefix} flash ({flash_dur_ms} ms V1(M,E), N={net.n_neurons})", fontsize=9.8, fontweight="bold", pad=22)

    ax = axes[1]
    pos = net.positions_um
    ax.scatter(pos[net.is_exc, 0] / 1000.0, pos[net.is_exc, 2], color=OI_BLUE, s=16, alpha=0.85, label=f"E ({n_exc})")
    ax.scatter(pos[~net.is_exc, 0] / 1000.0, pos[~net.is_exc, 2], color=OI_VERMILION, s=16, alpha=0.85, label=f"PV ({n_pv})")
    ax.invert_yaxis()
    ax.set_xlabel("Cortical axis x (mm, 5 mm spacing)", fontsize=9)
    ax.set_ylabel("Laminar depth z (µm)", fontsize=9)
    ax.set_title(f"B. Ephaptic kernel (0 cross-area / {len(net.eph_kernel['src'])} pairs)", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1 s spontaneous raster with above-axes legend
    fig, ax = plt.subplots(figsize=(10.6, 5.4), dpi=250)
    sp = spont_v1["spikes"]
    t_idx, n_idx = np.nonzero(sp)
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_idx[exc_pts] * 0.1, n_idx[exc_pts], s=1.2, color=OI_BLUE, alpha=0.75, linewidths=0, label=f"E ({n_exc})")
    ax.scatter(t_idx[~exc_pts] * 0.1, n_idx[~exc_pts], s=1.6, color=OI_VERMILION, alpha=0.82, linewidths=0, label=f"PV ({n_pv})")
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.65, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Time (ms, dt=0.1 ms)", fontsize=9)
    ax.set_ylabel("Area (neuron index)", fontsize=9)
    ax.set_title(
        f"{label_prefix} V1. Spontaneous 1.0 s AdexEph TFNE raster (α=0.02, seed={seed0})",
        fontsize=10.0,
        fontweight="bold",
        pad=26,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8.0, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Closed-loop raster + 2D trajectory + radial convergence
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.06, right=0.98, top=0.80, bottom=0.16)
    ax = axes[0]
    t_ms, n_id = np.nonzero(tr["spikes_1ms"])
    ax.scatter(t_ms, n_id, s=0.9, c=np.where(net.is_exc[n_id], OI_BLUE, OI_VERMILION), alpha=0.75, linewidths=0)
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.6, ls="--")
    fl_on = np.nonzero(np.asarray(tr["traj_flash_on"], dtype=bool))[0]
    if fl_on.size:
        ax.axvspan(fl_on[0] * 20.0, (fl_on[-1] + 1) * 20.0, color=OI_ORANGE, alpha=0.18, label=f"Flash ({flash_dur_ms} ms)")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=1, fontsize=7.2, frameon=True)
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=7.6, fontweight="bold")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_title(f"A. {label_prefix} high-flash raster (seed={seed0})", fontsize=9.8, fontweight="bold", pad=20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tp = tr["traj_p"]
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, edgecolor=OI_GREEN, lw=1.4, ls="--", label="Target r=1"))
    ax.plot(tp[:, 0], tp[:, 1], color=OI_BLUE, lw=1.8, label="High flash")
    ax.scatter([tp[0, 0]], [tp[0, 1]], color=OI_ORANGE, s=45, zorder=5, label="Start")
    ax.scatter([tp[-1, 0]], [tp[-1, 1]], color=OI_GREEN, s=45, zorder=5, label="End")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(-4.5, 4.5)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9)
    ax.set_title("B. 2D FixationBoat trajectory", fontsize=9.8, fontweight="bold", pad=20)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    tt = np.arange(len(tr["traj_r"])) * 20.0
    ax.plot(tt, tr["traj_r"], color=OI_BLUE, lw=1.8, label="Radius |p|")
    ax.axhline(1.0, color=OI_GREEN, lw=1.1, ls="--", label="Acq radius")
    if fl_on.size:
        ax.axvspan(fl_on[0] * 20.0, (fl_on[-1] + 1) * 20.0, color=OI_ORANGE, alpha=0.18, label="Flash")
    ax.set_xlabel("Trial time (ms)", fontsize=9)
    ax.set_ylabel("Distance from origin", fontsize=9)
    ax.set_title("C. Radial convergence & hold", fontsize=9.8, fontweight="bold", pad=20)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 3-panel 10-area causal PSTHs, contrast monotonicity with 95% t9 CI, cumulative t20 latency
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.4), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.05, right=0.98, top=0.78, bottom=0.19)
    ax = axes[0]
    first_curve = high_metrics["_grand_causal_hz"][areas[0]]
    t_rel = np.arange(len(first_curve), dtype=np.float64) - 100.0
    ax.axvspan(0.0, float(flash_dur_ms), color=OI_ORANGE, alpha=0.16, label=f"Flash [0,{flash_dur_ms}) ms")
    for a in areas:
        ax.plot(t_rel, high_metrics["_grand_causal_hz"][a], color=EXTRA_AREA_COLORS[a], lw=1.45, label=a)
    ax.axhline(0.0, color="#555555", lw=0.7, ls="--")
    ax.set_xlim(-60, 260)
    ax.set_xlabel("Time from flash onset (ms)", fontsize=9)
    ax.set_ylabel("Excess E rate Δr (Hz, 5 ms causal)", fontsize=9)
    ax.set_title("A. 10-area causal PSTHs (HighFlash)", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=6.2, loc="upper right", ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    x = np.arange(n_areas)
    lo_ev = [low_metrics["areas"][a]["evoked_e_hz"]["mean"] for a in areas]
    hi_ev = [high_metrics["areas"][a]["evoked_e_hz"]["mean"] for a in areas]
    lo_err = [
        [m - low_metrics["areas"][a]["evoked_e_hz"]["ci95_low"] for a, m in zip(areas, lo_ev)],
        [low_metrics["areas"][a]["evoked_e_hz"]["ci95_high"] - m for a, m in zip(areas, lo_ev)],
    ]
    hi_err = [
        [m - high_metrics["areas"][a]["evoked_e_hz"]["ci95_low"] for a, m in zip(areas, hi_ev)],
        [high_metrics["areas"][a]["evoked_e_hz"]["ci95_high"] - m for a, m in zip(areas, hi_ev)],
    ]
    ax.bar(x - 0.18, lo_ev, width=0.34, yerr=lo_err, capsize=1.8, color=OI_SKY, label="Low (+80 pA)")
    ax.bar(x + 0.18, hi_ev, width=0.34, yerr=hi_err, capsize=1.8, color=OI_BLUE, label="High (+180 pA)")
    ax.axhline(2.0, color="#333333", lw=0.85, ls="--", label="Gate (>2 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=7.0, fontweight="bold", rotation=20)
    ax.set_ylabel("Evoked Δr [0, 120) ms (Hz, 95% t₉ CI)", fontsize=9)
    ax.set_title("B. Contrast monotonicity (n=10)", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, fontsize=6.4, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    if all(high_metrics["areas"][a]["t20_all_finite"] for a in areas):
        t_m = [high_metrics["areas"][a]["t20_ms"]["mean"] for a in areas]
        t_lo = [m - high_metrics["areas"][a]["t20_ms"]["ci95_low"] for a, m in zip(areas, t_m)]
        t_hi = [high_metrics["areas"][a]["t20_ms"]["ci95_high"] - m for a, m in zip(areas, t_m)]
        ax.bar(x, t_m, width=0.58, yerr=[t_lo, t_hi], capsize=2.0, color=[EXTRA_AREA_COLORS[a] for a in areas], edgecolor="white")
        top_max = max(m + hi for m, hi in zip(t_m, t_hi))
        ax.set_ylim(0.0, top_max * 1.16)
        for xi, m, hi in zip(x, t_m, t_hi):
            ax.text(xi, m + hi + top_max * 0.02, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(areas, fontsize=7.0, fontweight="bold", rotation=20)
    ax.set_ylabel("Cumulative t₂₀ latency (ms, 95% t₉ CI)", fontsize=9)
    ax.set_title("C. Ascending latency V1→…→PFC", fontsize=9.8, fontweight="bold", pad=22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)

    return paths


def run_extra_r2_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR2Params = EXTRA_R2_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_extra_r2: bool = False,
    parent_commit: str = "7f4cb6d5",
    fig_prefix: str = "extra_r2",
    schema: str = "techtree_extra_r2_flash_v1",
    label_prefix: str = "Extra R2",
) -> dict[str, Any]:
    """Execute frozen Tier 4 Extra R2 10-seed qualification against exact ER2-G1..ER2-G6."""
    if not owner_authorized_extra_r2:
        raise PermissionError("Extra R2 qualification requires owner_authorized_extra_r2=True")

    cache_info = enable_xla_cache()
    import jax
    import jaxfne

    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(EXTRA_R2_DEV_SEEDS_10), tier="extra"
    )
    net = build_adexeph_network("extra")
    r1 = params.r1

    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=r1.alpha_eph, params=r1)

    rows_nf: list[dict[str, Any]] = []
    rows_lf: list[dict[str, Any]] = []
    rows_hf: list[dict[str, Any]] = []
    rows_nf0: list[dict[str, Any]] = []
    rows_hf0: list[dict[str, Any]] = []
    trial_v2: dict[str, Any] | None = None

    for i, sv in enumerate(valid_seeds):
        rows_nf.append(run_mid_flash_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, params=params))
        rows_lf.append(run_mid_flash_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.low_flash_pA, params=params))
        hf = run_mid_flash_trial(
            net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params, record_trace=(i == 0)
        )
        if i == 0:
            trial_v2 = hf
        rows_hf.append(hf)
        rows_nf0.append(run_mid_flash_trial(net, seed=sv, alpha=0.0, flash_pA=0.0, params=params))
        rows_hf0.append(run_mid_flash_trial(net, seed=sv, alpha=0.0, flash_pA=params.high_flash_pA, params=params))

    def _pack_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_completed": int(sum(1 for r in rows if r["completed"])),
            "success_rate": float(sum(1 for r in rows if r["completed"]) / len(rows)),
            "n_psth_complete": int(sum(1 for r in rows if r["psth_complete"])),
            "active_err": _summary_stats([r["mean_active_error"] for r in rows]),
            "final_radius": _summary_stats([r["final_radius"] for r in rows]),
            "all_finite": bool(all(r["all_finite"] for r in rows)),
        }

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def _clean_metrics(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    high_m = _paired_mid_flash_metrics(net, rows_hf, rows_nf, params)
    low_m = _paired_mid_flash_metrics(net, rows_lf, rows_nf, params)
    a000_m = _paired_mid_flash_metrics(net, rows_hf0, rows_nf0, params)

    areas = list(net.areas)
    all_psth_ok = all(r["psth_complete"] for grp in (rows_nf, rows_lf, rows_hf, rows_nf0, rows_hf0) for r in grp)
    max_pre_hf = max(high_m["areas"][a]["preflash_max_abs_hz"] for a in areas)
    max_pre_lf = max(low_m["areas"][a]["preflash_max_abs_hz"] for a in areas)
    g1_ok = bool(
        g1_parity["passed"]
        and net.eph_cross_area_edges == 0
        and all_psth_ok
        and max_pre_hf == 0.0
        and max_pre_lf == 0.0
    )

    area_rates_hf = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_hf]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_hf]),
        }
        for a in areas
    }
    max_cell_hf = float(max(r["max_cell_rate_hz"] for r in rows_hf))
    all_finite_all = bool(
        spont_v1["all_finite"]
        and all(r["all_finite"] for grp in (rows_nf, rows_lf, rows_hf, rows_nf0, rows_hf0) for r in grp)
    )
    tail_ok = all(abs(high_m["areas"][a]["tail_e_hz"]["mean"]) < 5.0 for a in areas)
    g2_ok = bool(
        all_finite_all
        and max_cell_hf < 80.0
        and all(1.0 <= area_rates_hf[a]["E"]["mean"] <= 25.0 for a in areas)
        and all(2.0 <= area_rates_hf[a]["PV"]["mean"] <= 50.0 for a in areas)
        and tail_ok
    )

    err_hf = np.array([r["mean_active_error"] for r in rows_hf], dtype=np.float64)
    err_nf = np.array([r["mean_active_error"] for r in rows_nf], dtype=np.float64)
    succ_hf = float(sum(1 for r in rows_hf if r["completed"]) / len(rows_hf))
    g3_ok = bool(succ_hf >= 0.90 and float(np.mean(err_hf)) < 0.55)

    n_seeds = len(valid_seeds)
    g4a_ok = all(
        high_m["areas"][a]["evoked_e_hz"]["mean"] > 2.0
        and high_m["areas"][a]["evoked_e_n_pos"] == n_seeds
        for a in areas
    )
    t20_all_ok = all(high_m["areas"][a]["t20_all_finite"] for a in areas)
    if t20_all_ok:
        t_means = [high_m["areas"][a]["t20_ms"]["mean"] for a in areas]
        strict_order = all(t_means[i] < t_means[i + 1] for i in range(len(t_means) - 1))
        hops_ok = all(
            high_m["paired_latency_tests"][f"{a2}_minus_{a1}"]["diff_ms"]["mean"] > 0.0
            and high_m["paired_latency_tests"][f"{a2}_minus_{a1}"]["p_sf"] < 0.05
            for a1, a2 in zip(areas[:-1], areas[1:])
        )
        g4b_ok = bool(strict_order and hops_ok)
    else:
        g4b_ok = False
    g4c_ok = all(
        0.0 < low_m["areas"][a]["evoked_e_hz"]["mean"] < high_m["areas"][a]["evoked_e_hz"]["mean"]
        for a in areas
    )
    g4_ok = bool(g4a_ok and g4b_ok and g4c_ok)

    eph_ev_diff: dict[str, Any] = {}
    for a in areas:
        d = high_m["_per_area_ev_arr"][a] - a000_m["_per_area_ev_arr"][a]
        eph_ev_diff[a] = {"diff_hz": _summary_stats(d), "p_sf": _exact_sign_flip_p(d)}

    dt005_hf = run_mid_flash_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params, dt_ms_override=0.05
    )
    dt005_nf = run_mid_flash_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=0.0, params=params, dt_ms_override=0.05
    )
    dt005_m = _paired_mid_flash_metrics(net, [dt005_hf], [dt005_nf], params)
    dt005_ev = {a: float(dt005_m["areas"][a]["evoked_e_hz"]["mean"]) for a in areas}

    rep2 = run_mid_flash_trial(net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.high_flash_pA, params=params)
    rep1 = rows_hf[0]
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr")
    }
    max_rel_diff = max(rel_diffs.values())
    g5_ok = bool(
        dt005_hf["all_finite"]
        and dt005_nf["all_finite"]
        and dt005_hf["completed"]
        and dt005_hf["max_cell_rate_hz"] < 80.0
        and all(dt005_ev[a] > 0.0 for a in areas)
        and max_rel_diff <= 0.01
    )

    receipt: dict[str, Any] = {
        "schema": schema,
        "tier": "extra",
        "rung": "R2_flash",
        "author": "HN",
        "parent_commit": parent_commit,
        "areas": areas,
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(len(net.eph_kernel["src"])),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(getattr(jaxfne, "__version__", "unknown")),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": bool(cache_info.get("enabled", False)),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "seeds": valid_seeds,
        "params": {
            "r1": r1.__dict__,
            "flash_start_active_step": params.flash_start_active_step,
            "flash_duration_steps": params.flash_duration_steps,
            "low_flash_pA": params.low_flash_pA,
            "high_flash_pA": params.high_flash_pA,
            "psth_pre_steps": params.psth_pre_steps,
            "psth_post_steps": params.psth_post_steps,
            "evoked_window_ms": params.evoked_window_ms,
            "tail_start_ms": params.tail_start_ms,
        },
        "alpha0_parity_g1": g1_parity,
        "preflash_leakage_g1": {
            "all_psth_complete": bool(all_psth_ok),
            "high_minus_no_max_abs_hz": float(max_pre_hf),
            "low_minus_no_max_abs_hz": float(max_pre_lf),
        },
        "spontaneous_1s_seed0": {
            "seed": int(valid_seeds[0]),
            "area_rates_hz": spont_v1["area_rates_hz"],
            "max_cell_rate_hz": spont_v1["max_cell_rate_hz"],
            "v_pairwise_corr": spont_v1["V_mV_corr"],
            "all_finite": spont_v1["all_finite"],
        },
        "arms": {
            "no_flash": _pack_arm(rows_nf),
            "low_flash": _pack_arm(rows_lf),
            "high_flash": _pack_arm(rows_hf),
            "high_flash_alpha000": _pack_arm(rows_hf0),
            "no_flash_alpha000": _pack_arm(rows_nf0),
        },
        "fixation_delta_high_minus_no": {
            "diff": _summary_stats(err_hf - err_nf),
            "p_sf": _exact_sign_flip_p(err_hf - err_nf),
        },
        "area_rates_high_flash": area_rates_hf,
        "max_cell_rate_hz_high_flash": max_cell_hf,
        "high_flash_metrics": _clean_metrics(high_m),
        "low_flash_metrics": _clean_metrics(low_m),
        "high_flash_alpha000_metrics": _clean_metrics(a000_m),
        "ephaptic_ablation_evoked_g5": eph_ev_diff,
        "dt_005_check": {
            "high_flash": _strip(dt005_hf),
            "no_flash": _strip(dt005_nf),
            "evoked_e_hz": dt005_ev,
        },
        "repeat_run_check": {
            "seed": int(valid_seeds[0]),
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= 0.01),
        },
        "per_seed_high_flash": [_strip(r) for r in rows_hf],
        "all_finite": all_finite_all,
        "gates": {
            "ER2-G1_frozen_parity_and_preflash_zero": g1_ok,
            "ER2-G2_physiological_admissibility_and_recovery": g2_ok,
            "ER2-G3_fixation_preservation": g3_ok,
            "ER2-G4_propagation_latency_monotonicity": g4_ok,
            "ER2-G4a_evoked_propagation": bool(g4a_ok),
            "ER2-G4b_ascending_latency": bool(g4b_ok),
            "ER2-G4c_contrast_monotonicity": bool(g4c_ok),
            "ER2-G5_ephaptic_dt_and_determinism": g5_ok,
            "ER2-G6_visualizations_generated": False,
        },
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t0),
    }

    # Receipt-before-plot persistence
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None and trial_v2 is not None:
        fig_dir = Path(fig_dir)
        fig_paths = generate_extra_r2_v0_to_v3_figures(
            net,
            spont_v1,
            trial_v2,
            high_m,
            low_m,
            receipt,
            fig_dir,
            flash_dur_ms=int(params.flash_duration_steps * 20),
            fig_prefix=fig_prefix,
            label_prefix=label_prefix,
        )
        all_exist = (
            set(fig_paths.keys()) == {"V0", "V1", "V2", "V3"}
            and all(
                (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 1000
                for rel in fig_paths.values()
            )
        )
        if not all_exist:
            raise RuntimeError(f"Extra R2 visualization contract failed: {fig_paths}")
        receipt["visualization"] = fig_paths
        receipt["gates"]["ER2-G6_visualizations_generated"] = True

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
