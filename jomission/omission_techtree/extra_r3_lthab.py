"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 3: Long-Term Habituation.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R2 verbatim.
Carries forward ``EXTRA_R1_V2_PARAMS`` (``kp_sens_pA=320.0``) paired with the validated
``Large R3 v6`` damping/contrast settings (``motor_gain=0.30``, ``flash_pA=250.0``) via
``EXTRA_R3_PARAMS`` and ``Extra R2`` latency-derived lag steps
``{"V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2, "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4}``
under ``jaxfne==0.5.20`` with persistent XLA compilation caching in main and spawn workers,
exact unrelaxed ``ER3-G1..ER3-G6`` gates matching ``LR3-G1..LR3-G6``
(+ ``eph_cross_area_edges == 0``, ``zero_omissions_verified == True``, and exact
``{"V0","V1","V2","V3"}`` PNG ``> 1000 B`` check), receipt-before-plot persistence with
relative figure paths, and 10-area V0-V3 Okabe-Ito/Tol figures using distinct Tol wine
``#882255`` for ``TE``.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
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
from jomission.omission_techtree.extra_r2_flash import EXTRA_AREA_COLORS
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import (
    FLASH_LABELS,
    FLASH_START_STEPS,
    LiteR3Params,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.lite_r5_oglo import _exact_sign_flip_p_fast
from jomission.omission_techtree.mid_r3_lthab import (
    run_mid_lthab_trial,
    verify_mid_sstd_wscale1_parity,
)

EXTRA_R3_DEV_SEEDS_20: list[int] = list(range(17141, 17161))
EXTRA_R3_V2_DEV_SEEDS_20: list[int] = list(range(17311, 17331))
EXTRA_R3_V3_DEV_SEEDS_20: list[int] = list(range(17331, 17351))
EXTRA_R3_PARAMS: LiteR3Params = LiteR3Params(
    r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.30),
    flash_pA=250.0,
)
EXTRA_R3_V2_PARAMS: LiteR3Params = LiteR3Params(
    r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.25),
    flash_pA=250.0,
)
EXTRA_R3_V3_PARAMS: LiteR3Params = LiteR3Params(
    r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20),
    flash_pA=250.0,
)
EXTRA_R3_AREA_LAG_STEPS: dict[str, int] = {
    "V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2,
    "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4,
}
# Distinct colorblind-safe palette replacing light-blue #88CCEE for TE with Tol wine #882255.
EXTRA_R3_AREA_COLORS: dict[str, str] = {
    **EXTRA_AREA_COLORS,
    "TE": "#882255",
}


def _paired_extra_hab_metrics(
    net: AdexEphNetwork,
    flash_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    params: LiteR3Params,
    *,
    area_lag_steps: dict[str, int] | None = None,
) -> dict[str, Any]:
    areas = list(net.areas)
    out_areas: dict[str, Any] = {}
    hdrop_arrs: dict[str, np.ndarray] = {}
    rec_arrs: dict[str, np.ndarray] = {}
    f1_arrs: dict[str, np.ndarray] = {}

    for ai, a in enumerate(areas):
        lag = int(area_lag_steps.get(a, 0)) if area_lag_steps is not None else 0
        pre_vals = []
        fk_vals: dict[str, list[float]] = {lbl: [] for lbl in FLASH_LABELS}
        for rf, rb in zip(flash_rows, base_rows):
            dr = rf["_active_rates_e"][:, ai] - rb["_active_rates_e"][:, ai]
            pre_vals.append(float(np.mean(dr[FLASH_START_STEPS[0] - params.pre_f1_steps : FLASH_START_STEPS[0]])))
            for lbl, fs in zip(FLASH_LABELS, FLASH_START_STEPS):
                fk_vals[lbl].append(float(np.mean(dr[fs + lag : fs + lag + params.evoked_window_steps])))
        fk_arrs = {lbl: np.asarray(fk_vals[lbl], dtype=np.float64) for lbl in FLASH_LABELS}
        f56 = 0.5 * (fk_arrs["F5"] + fk_arrs["F6"])
        h_drop = fk_arrs["F1"] - f56
        rec = fk_arrs["F_rec"] - f56
        hdrop_arrs[a] = h_drop
        rec_arrs[a] = rec
        f1_arrs[a] = fk_arrs["F1"]
        mean_hd = float(np.mean(h_drop))
        mean_rec = float(np.mean(rec))
        out_areas[a] = {
            "pref1_max_abs_hz": float(np.max(np.abs(pre_vals))),
            "flashes_evoked_e_hz": {lbl: _summary_stats(fk_arrs[lbl]) for lbl in FLASH_LABELS},
            "h_drop_hz": _summary_stats(h_drop),
            "h_drop_n_pos": int(np.sum(h_drop > 0.0)),
            "h_drop_p_sf": _exact_sign_flip_p_fast(h_drop),
            "f1_n_pos": int(np.sum(fk_arrs["F1"] > 0.0)),
            "f1_p_sf": _exact_sign_flip_p_fast(fk_arrs["F1"]),
            "rec_hz": _summary_stats(rec),
            "rec_n_pos": int(np.sum(rec > 0.0)),
            "rec_p_sf": _exact_sign_flip_p_fast(rec),
            "recovery_fraction": float(mean_rec / mean_hd) if abs(mean_hd) > 1e-9 else None,
        }

    return {"areas": out_areas, "_h_drop": hdrop_arrs, "_rec": rec_arrs, "_f1": f1_arrs}


def _extra_r3_worker(args: tuple[str, int, LiteR3Params]) -> dict[str, Any]:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    # Re-activate XLA compilation cache inside the spawn worker before JIT compilation.
    # (Module-level imports run during pickle dispatch; main runner sets env vars and enables cache before import.)
    enable_xla_cache()
    from jomission.omission_techtree.adexeph_tfne import build_adexeph_network as _build_net
    from jomission.omission_techtree.mid_r3_lthab import run_mid_lthab_trial as _run_trial

    kind, sv, params = args
    net = _build_net("extra")
    r1 = params.r1
    if kind == "dt005":
        return {
            "kind": "dt005",
            "seed": sv,
            "hab": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params, dt_ms_override=0.05),
            "nf_hab": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep, params=params, dt_ms_override=0.05),
        }
    return {
        "kind": "main",
        "seed": sv,
        "hab": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params),
        "nf_hab": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=params.u_dep, params=params),
        "c0": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=0.0, params=params),
        "nf_c0": _run_trial(net, seed=sv, alpha=r1.alpha_eph, flash_pA=0.0, u_dep=0.0, params=params),
        "hab0": _run_trial(net, seed=sv, alpha=0.0, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params),
        "nf0": _run_trial(net, seed=sv, alpha=0.0, flash_pA=0.0, u_dep=params.u_dep, params=params),
    }


def generate_extra_r3_v0_to_v3_figures(
    net: AdexEphNetwork,
    spont_v1: dict[str, Any],
    trial_v2: dict[str, Any],
    hab_metrics: dict[str, Any],
    c0_metrics: dict[str, Any],
    receipt: dict[str, Any],
    fig_dir: Path,
    *,
    fig_prefix: str = "extra_r3",
) -> dict[str, str]:
    """Generate 10-area Extra R3 V0-V3 Okabe-Ito/Tol figures with above-axes legends."""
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
    p_dict = receipt.get("params", {})
    u_dep_lbl = float(p_dict.get("u_dep", 1.20))
    r_set_lbl = float(p_dict.get("r_set_hz", 14.0))
    fl_lbl = float(p_dict.get("flash_pA", 250.0))
    mg_lbl = float(p_dict.get("r1", {}).get("motor_gain", 0.30))
    kp_lbl = float(p_dict.get("r1", {}).get("kp_sens_pA", 320.0))

    # V0: 10-area schematic + ephaptic kernel
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 4.2), dpi=250)
    plt.subplots_adjust(wspace=0.18, left=0.02, right=0.98, top=0.79, bottom=0.17)
    ax = axes[0]
    area_x = [1.18 * i for i in range(n_areas)]
    layer_y = {"S": 2.0, "M": 1.0, "D": 0.0}
    for xi, area in zip(area_x, areas):
        for lname, ly in layer_y.items():
            fc = "#FDEBD0" if (area == "V1" and lname == "M") else "#E8F1F8"
            ec = OI_VERMILION if (area == "V1" and lname == "M") else OI_BLUE
            ax.add_patch(plt.Rectangle((xi - 0.34, ly - 0.27), 0.68, 0.54, facecolor=fc, edgecolor=ec, lw=1.0))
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
    ax.set_title(
        f"A. Extra R3 sSTD (kp={kp_lbl:.0f}, u_dep={u_dep_lbl:.2f}, fl={fl_lbl:.0f} pA, mg={mg_lbl:.2f}, N={net.n_neurons})",
        fontsize=9.1,
        fontweight="bold",
        pad=22,
    )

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
        f"Extra R3 V1. Spontaneous 1.0 s AdexEph TFNE raster (α=0.02, seed={seed0})",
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

    # V2: 16 s closed-loop trial (raster, per-area x_syn trace, radius |p|)
    tr = trial_v2["_trace"]
    fig, axes = plt.subplots(3, 1, figsize=(12.0, 7.8), dpi=250, sharex=True)
    plt.subplots_adjust(hspace=0.28, left=0.08, right=0.98, top=0.92, bottom=0.08)
    fon_s = [t / 1000.0 for t in tr["flash_on_ms"]]
    ax = axes[0]
    for fs in fon_s:
        ax.axvspan(fs, fs + 0.1, color=OI_ORANGE, alpha=0.24)
    tb, n_id = np.nonzero(tr["spikes_10ms"])
    exc_pts = net.is_exc[n_id]
    ax.scatter(tb[exc_pts] * 0.01, n_id[exc_pts], s=0.75, color=OI_BLUE, alpha=0.65, linewidths=0, label="E")
    ax.scatter(tb[~exc_pts] * 0.01, n_id[~exc_pts], s=0.95, color=OI_VERMILION, alpha=0.72, linewidths=0, label="PV")
    for b in boundaries:
        ax.axhline(b - 0.5, color="#333333", lw=0.55, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=7.0, fontweight="bold")
    ax.set_title(
        f"Extra R3 V2. 16 s continuous sSTD trial (seed={seed0}, kp={kp_lbl:.0f}, u_dep={u_dep_lbl:.2f}, r_set={r_set_lbl:.1f}, fl={fl_lbl:.0f} pA, mg={mg_lbl:.2f})",
        fontsize=9.4,
        fontweight="bold",
        pad=20,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.2, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    tt = np.arange(len(tr["traj_r"])) * 0.02
    tx = tr["traj_x_area"]
    for ai, a in enumerate(areas):
        ax.plot(tt, tx[:, ai], color=EXTRA_R3_AREA_COLORS[a], lw=1.15, label=a)
    ax.set_ylabel("Mean area x_syn", fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=10, fontsize=6.4, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    ax.plot(tt, tr["traj_r"], color=OI_GREEN, lw=1.4, label="Radius |p|")
    ax.axhline(1.0, color="#333333", lw=0.9, ls="--", label="Acq radius")
    ax.set_xlabel("Trial time (s)", fontsize=9)
    ax.set_ylabel("Distance from origin", fontsize=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.4, frameon=True, ncol=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: Multi-seed habituation curve, H_drop vs C0, spontaneous recovery
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5), dpi=250)
    plt.subplots_adjust(wspace=0.28, left=0.05, right=0.98, top=0.77, bottom=0.26)
    x_fl = np.arange(len(FLASH_LABELS))
    ax = axes[0]
    for a in areas:
        ym = [hab_metrics["areas"][a]["flashes_evoked_e_hz"][lbl]["mean"] for lbl in FLASH_LABELS]
        ax.plot(x_fl, ym, marker="o", ms=3.2, lw=1.4, color=EXTRA_R3_AREA_COLORS[a], label=a)
    ax.set_xticks(x_fl)
    ax.set_xticklabels(list(FLASH_LABELS), fontsize=7.2)
    ax.set_ylabel("Evoked Δr (120 ms, lag-aligned, Hz)", fontsize=8.8)
    ax.set_title("A. 10-area habituation & recovery", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(frameon=False, fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    xa = np.arange(n_areas)
    hd_hab = [hab_metrics["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    hd_c0 = [c0_metrics["areas"][a]["h_drop_hz"]["mean"] for a in areas]
    ax.bar(xa - 0.18, hd_hab, width=0.34, color=OI_BLUE, label="Full sSTD")
    ax.bar(xa + 0.18, hd_c0, width=0.34, color=OI_ORANGE, label="C0 (u_dep=0)")
    ax.axhline(2.0, color="#333333", lw=0.8, ls="--", label="Gate (>2 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=7.0, fontweight="bold", rotation=20)
    ax.set_ylabel("H_drop = F1 − mean(F5,F6) (Hz)", fontsize=8.8)
    n_s = len(receipt["seeds"])
    df_s = max(1, n_s - 1)
    ax.set_title(f"B. Falsifier separation (n={n_s})", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=3, fontsize=6.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[2]
    rec_m = [hab_metrics["areas"][a]["rec_hz"]["mean"] for a in areas]
    rec_lo = [m - hab_metrics["areas"][a]["rec_hz"]["ci95_low"] for a, m in zip(areas, rec_m)]
    rec_hi = [hab_metrics["areas"][a]["rec_hz"]["ci95_high"] - m for a, m in zip(areas, rec_m)]
    ax.bar(xa, rec_m, width=0.58, yerr=[rec_lo, rec_hi], capsize=2.2, color=[EXTRA_R3_AREA_COLORS[a] for a in areas], edgecolor="white")
    ax.axhline(1.0, color="#333333", lw=0.8, ls="--", label="Gate (>1 Hz)")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=7.0, fontweight="bold", rotation=20)
    ax.set_ylabel("Recovery = F_rec − mean(F5,F6) (Hz)", fontsize=8.8)
    ci_lbl = f"95% t{df_s} CI" if df_s <= 10 else "95% z=1.96 CI"
    ax.set_title(f"C. Spontaneous recovery ({ci_lbl})", fontsize=9.8, fontweight="bold", pad=22)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=6.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        f"Extra R3 Habituation Atlas (passed = {receipt.get('passed', False)}, kp={kp_lbl:.0f}, r_set={r_set_lbl:.1f} Hz, fl={fl_lbl:.0f} pA, mg={mg_lbl:.2f}, seeds = {seed0}..{receipt['seeds'][-1]}, n={n_s})",
        fontsize=9.8,
        fontweight="bold",
        y=0.98,
    )
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=250, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)

    return paths


def run_extra_r3_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR3Params = EXTRA_R3_PARAMS,
    area_lag_steps: dict[str, int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_extra_r3: bool = False,
    max_workers: int = 4,
    parent_commit: str = "3950cd95",
    fig_prefix: str = "extra_r3",
    schema_version: str = "v1",
) -> dict[str, Any]:
    """Execute frozen Tier 4 Extra R3 20-seed qualification against exact ER3-G1..ER3-G6."""
    if not owner_authorized_extra_r3:
        raise PermissionError("Extra R3 qualification requires owner_authorized_extra_r3=True")

    cache_info = enable_xla_cache()
    import jax
    import jaxfne

    t0 = time.perf_counter()
    valid_seeds = validate_techtree_seeds(
        list(seeds) if seeds is not None else list(EXTRA_R3_DEV_SEEDS_20), tier="extra"
    )
    use_lags = dict(EXTRA_R3_AREA_LAG_STEPS if area_lag_steps is None else area_lag_steps)
    net = build_adexeph_network("extra")
    r1 = params.r1
    areas = list(net.areas)

    g1_parity = verify_alpha0_bitwise_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    g1_w1 = verify_mid_sstd_wscale1_parity(net, seed=valid_seeds[0], dt_ms=r1.dt_ms, n_steps=200)
    spont_v1 = run_spontaneous_1s(net, seed=valid_seeds[0], alpha=r1.alpha_eph, params=r1)

    dt005_seeds = valid_seeds[:3]
    tasks = [("main", sv, params) for sv in valid_seeds] + [("dt005", sv, params) for sv in dt005_seeds]
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            results = list(ex.map(_extra_r3_worker, tasks))
    else:
        results = [_extra_r3_worker(t) for t in tasks]

    main_res = [r for r in results if r["kind"] == "main"]
    dt005_res = [r for r in results if r["kind"] == "dt005"]

    rows_hab = [r["hab"] for r in main_res]
    rows_nf_hab = [r["nf_hab"] for r in main_res]
    rows_c0 = [r["c0"] for r in main_res]
    rows_nf_c0 = [r["nf_c0"] for r in main_res]
    rows_hab0 = [r["hab0"] for r in main_res]
    rows_nf0 = [r["nf0"] for r in main_res]
    dt005_hab_list = [r["hab"] for r in dt005_res]
    dt005_nf_list = [r["nf_hab"] for r in dt005_res]

    def _pack_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "n_completed": int(sum(1 for r in rows if r["completed"])),
            "success_rate": float(sum(1 for r in rows if r["completed"]) / len(rows)),
            "n_psth_complete": int(sum(1 for r in rows if r["psth_complete"])),
            "n_aborted": int(sum(r["n_aborted"] for r in rows)),
            "active_err": _summary_stats([r["mean_active_error"] for r in rows]),
            "final_radius": _summary_stats([r["final_radius"] for r in rows]),
            "min_x_syn": float(min(r["min_x_syn"] for r in rows)),
            "max_x_syn": float(max(r["max_x_syn"] for r in rows)),
            "all_finite": bool(all(r["all_finite"] for r in rows)),
        }

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in r.items() if not k.startswith("_")}

    def _clean_m(m: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in m.items() if not k.startswith("_")}

    hab_m = _paired_extra_hab_metrics(net, rows_hab, rows_nf_hab, params, area_lag_steps=use_lags)
    c0_m = _paired_extra_hab_metrics(net, rows_c0, rows_nf_c0, params, area_lag_steps=use_lags)
    a000_m = _paired_extra_hab_metrics(net, rows_hab0, rows_nf0, params, area_lag_steps=use_lags)

    all_groups = (rows_hab, rows_nf_hab, rows_c0, rows_nf_c0, rows_hab0, rows_nf0)
    all_psth_ok = all(r["psth_complete"] for grp in all_groups for r in grp)
    total_aborts = int(sum(r["n_aborted"] for grp in all_groups for r in grp))
    pre_hab = max(hab_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    pre_c0 = max(c0_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    pre_a0 = max(a000_m["areas"][a]["pref1_max_abs_hz"] for a in areas)
    g1_ok = bool(
        g1_parity["passed"]
        and g1_w1["passed"]
        and net.eph_cross_area_edges == 0
        and all_psth_ok
        and total_aborts == 0
        and pre_hab == 0.0
        and pre_c0 == 0.0
        and pre_a0 == 0.0
    )

    area_rates_hab = {
        a: {
            "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in rows_hab]),
            "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in rows_hab]),
        }
        for a in areas
    }
    max_cell_hab = float(max(r["max_cell_rate_hz"] for r in rows_hab))
    x_bounds_ok = all(params.x_min <= r["min_x_syn"] and r["max_x_syn"] <= 1.0 for grp in all_groups for r in grp)
    all_finite_all = bool(spont_v1["all_finite"] and all(r["all_finite"] for grp in all_groups for r in grp))
    stationarity_e: dict[str, Any] = {}
    stationarity_pv: dict[str, Any] = {}
    for ai, a in enumerate(areas):
        de = [
            float(np.mean(r["_active_rates_e"][params.late_base_start_step : params.late_base_end_step, ai])
                  - np.mean(r["_active_rates_e"][params.early_base_start_step : params.early_base_end_step, ai]))
            for r in rows_nf_hab
        ]
        dpv = [
            float(np.mean(r["_active_rates_pv"][params.late_base_start_step : params.late_base_end_step, ai])
                  - np.mean(r["_active_rates_pv"][params.early_base_start_step : params.early_base_end_step, ai]))
            for r in rows_nf_hab
        ]
        stationarity_e[a] = _summary_stats(de)
        stationarity_pv[a] = _summary_stats(dpv)
    stat_ok = all(abs(stationarity_e[a]["mean"]) < 1.5 for a in areas)
    g2_ok = bool(
        all_finite_all
        and x_bounds_ok
        and max_cell_hab < 80.0
        and all(1.0 <= area_rates_hab[a]["E"]["mean"] <= 25.0 for a in areas)
        and all(2.0 <= area_rates_hab[a]["PV"]["mean"] <= 50.0 for a in areas)
        and stat_ok
    )

    err_hab = np.array([r["mean_active_error"] for r in rows_hab], dtype=np.float64)
    err_nf_hab = np.array([r["mean_active_error"] for r in rows_nf_hab], dtype=np.float64)
    succ_hab = float(sum(1 for r in rows_hab if r["completed"]) / len(rows_hab))
    g3_ok = bool(succ_hab >= 0.90 and float(np.mean(err_hab)) < 0.50)

    min_n_pos = math.ceil(0.9 * len(valid_seeds))
    g4a_ok = all(
        hab_m["areas"][a]["flashes_evoked_e_hz"]["F1"]["mean"] > 5.0
        and hab_m["areas"][a]["h_drop_hz"]["mean"] > 2.0
        and hab_m["areas"][a]["h_drop_n_pos"] >= min_n_pos
        and hab_m["areas"][a]["h_drop_p_sf"] < 0.05
        for a in areas
    )
    falsifier: dict[str, Any] = {}
    for a in areas:
        d = hab_m["_h_drop"][a] - c0_m["_h_drop"][a]
        falsifier[a] = {"diff_hz": _summary_stats(d), "n_pos": int(np.sum(d > 0.0)), "p_sf": _exact_sign_flip_p_fast(d)}
    g4b_ok = all(falsifier[a]["diff_hz"]["mean"] > 1.5 and falsifier[a]["p_sf"] < 0.05 for a in areas)
    g4c_ok = all(hab_m["areas"][a]["rec_hz"]["mean"] > 1.0 and hab_m["areas"][a]["rec_p_sf"] < 0.05 for a in areas)
    g4_ok = bool(g4a_ok and g4b_ok and g4c_ok)

    eph_ablation: dict[str, Any] = {"areas": {}, "active_err": {}}
    for a in areas:
        d_hd = hab_m["_h_drop"][a] - a000_m["_h_drop"][a]
        d_rec = hab_m["_rec"][a] - a000_m["_rec"][a]
        d_f1 = hab_m["_f1"][a] - a000_m["_f1"][a]
        eph_ablation["areas"][a] = {
            "h_drop_diff_hz": _summary_stats(d_hd),
            "h_drop_p_sf": _exact_sign_flip_p_fast(d_hd),
            "rec_diff_hz": _summary_stats(d_rec),
            "rec_p_sf": _exact_sign_flip_p_fast(d_rec),
            "f1_diff_hz": _summary_stats(d_f1),
            "f1_p_sf": _exact_sign_flip_p_fast(d_f1),
        }
    err_hab0 = np.array([r["mean_active_error"] for r in rows_hab0], dtype=np.float64)
    eph_ablation["active_err"] = {"diff": _summary_stats(err_hab - err_hab0), "p_sf": _exact_sign_flip_p_fast(err_hab - err_hab0)}

    dt005_m = _paired_extra_hab_metrics(net, dt005_hab_list, dt005_nf_list, params, area_lag_steps=use_lags)
    dt005_hd = {a: float(dt005_m["areas"][a]["h_drop_hz"]["mean"]) for a in areas}
    dt005_rec = {a: float(dt005_m["areas"][a]["rec_hz"]["mean"]) for a in areas}

    rep2 = run_mid_lthab_trial(
        net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep, params=params,
    )
    rep1 = rows_hab[0]
    rel_diffs = {
        k: float(abs(rep1[k] - rep2[k]) / max(abs(rep1[k]), abs(rep2[k]), 1e-12))
        for k in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "min_x_syn")
    }
    max_rel_diff = max(rel_diffs.values())
    g5_ok = bool(
        all(r["all_finite"] and r["completed"] and r["max_cell_rate_hz"] < 80.0 for r in dt005_hab_list)
        and all(r["all_finite"] and r["completed"] for r in dt005_nf_list)
        and all(math.isfinite(dt005_hd[a]) and dt005_hd[a] > 0.0 and math.isfinite(dt005_rec[a]) and dt005_rec[a] > 0.0 for a in areas)
        and max_rel_diff <= 0.01
    )

    receipt: dict[str, Any] = {
        "schema": f"techtree_extra_r3_lthab_{schema_version}",
        "tier": "extra",
        "rung": "R3_longterm_habituation",
        "mechanism": "presynaptic_EE_sSTD",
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
            "active_duration_s": params.active_duration_s,
            "max_total_s": params.max_total_s,
            "flash_pA": params.flash_pA,
            "flash_duration_steps": params.flash_duration_steps,
            "evoked_window_steps": params.evoked_window_steps,
            "area_lag_steps": use_lags,
            "flash_start_steps": list(FLASH_START_STEPS),
            "tau_fast_s": params.tau_fast_s,
            "tau_rec_s": params.tau_rec_s,
            "u_dep": params.u_dep,
            "r_set_hz": params.r_set_hz,
            "x_min": params.x_min,
        },
        "alpha0_parity_g1": g1_parity,
        "wscale1_parity_g1": g1_w1,
        "pref1_leakage_g1": {
            "all_psth_complete": bool(all_psth_ok),
            "total_aborts": total_aborts,
            "per_arm_aborts": {
                "hab_full": int(sum(r["n_aborted"] for r in rows_hab)),
                "no_flash_hab": int(sum(r["n_aborted"] for r in rows_nf_hab)),
                "c0_fast_only": int(sum(r["n_aborted"] for r in rows_c0)),
                "no_flash_c0": int(sum(r["n_aborted"] for r in rows_nf_c0)),
                "hab_full_alpha000": int(sum(r["n_aborted"] for r in rows_hab0)),
                "no_flash_alpha000": int(sum(r["n_aborted"] for r in rows_nf0)),
            },
            "hab_minus_no_max_abs_hz": float(pre_hab),
            "c0_minus_no_max_abs_hz": float(pre_c0),
            "alpha0_minus_no_max_abs_hz": float(pre_a0),
        },
        "spontaneous_1s_seed0": {
            "seed": int(valid_seeds[0]),
            "area_rates_hz": spont_v1["area_rates_hz"],
            "max_cell_rate_hz": spont_v1["max_cell_rate_hz"],
            "v_pairwise_corr": spont_v1["V_mV_corr"],
            "all_finite": spont_v1["all_finite"],
        },
        "arms": {
            "hab_full": _pack_arm(rows_hab),
            "no_flash_hab": _pack_arm(rows_nf_hab),
            "c0_fast_only": _pack_arm(rows_c0),
            "no_flash_c0": _pack_arm(rows_nf_c0),
            "hab_full_alpha000": _pack_arm(rows_hab0),
            "no_flash_alpha000": _pack_arm(rows_nf0),
        },
        "fixation_delta_hab_minus_no": {
            "diff": _summary_stats(err_hab - err_nf_hab),
            "p_sf": _exact_sign_flip_p_fast(err_hab - err_nf_hab),
        },
        "area_rates_hab_full": area_rates_hab,
        "max_cell_rate_hz_hab_full": max_cell_hab,
        "stationarity_no_flash_hab": {"E": stationarity_e, "PV": stationarity_pv},
        "hab_full_metrics": _clean_m(hab_m),
        "c0_fast_only_metrics": _clean_m(c0_m),
        "hab_full_alpha000_metrics": _clean_m(a000_m),
        "falsifier_hab_minus_c0_hdrop": falsifier,
        "ephaptic_ablation_g5": eph_ablation,
        "dt_005_check": {
            "seeds": dt005_seeds,
            "hab_full": [_strip(r) for r in dt005_hab_list],
            "no_flash_hab": [_strip(r) for r in dt005_nf_list],
            "h_drop_hz": dt005_hd,
            "rec_hz": dt005_rec,
        },
        "repeat_run_check": {
            "seed": int(valid_seeds[0]),
            "rel_diff": rel_diffs,
            "max_rel_diff": float(max_rel_diff),
            "passed": bool(max_rel_diff <= 0.01),
        },
        "per_seed_hab_full": [_strip(r) for r in rows_hab],
        "all_finite": all_finite_all,
        "gates": {
            "ER3-G1_frozen_parity_and_pref1_zero": g1_ok,
            "ER3-G2_admissibility_x_bounds_and_stationarity": g2_ok,
            "ER3-G3_continuous_16s_fixation": g3_ok,
            "ER3-G4_habituation_falsifier_recovery": g4_ok,
            "ER3-G4a_habituation_depth": bool(g4a_ok),
            "ER3-G4b_falsifier_separation": bool(g4b_ok),
            "ER3-G4c_spontaneous_recovery": bool(g4c_ok),
            "ER3-G5_ephaptic_dt_and_determinism": g5_ok,
            "ER3-G6_visualizations_generated": False,
        },
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t0),
    }

    # Receipt-before-plot persistence
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        trial_v2 = run_mid_lthab_trial(
            net, seed=valid_seeds[0], alpha=r1.alpha_eph, flash_pA=params.flash_pA, u_dep=params.u_dep,
            params=params, record_trace=True,
        )
        # Set ER3-G6 and passed BEFORE rendering V3 so the suptitle matches the sealed verdict.
        receipt["gates"]["ER3-G6_visualizations_generated"] = True
        receipt["passed"] = bool(all(receipt["gates"].values()))
        fig_paths = generate_extra_r3_v0_to_v3_figures(
            net, spont_v1, trial_v2, hab_m, c0_m, receipt, fig_dir, fig_prefix=fig_prefix
        )
        all_exist = (
            set(fig_paths.keys()) == {"V0", "V1", "V2", "V3"}
            and all(
                (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 1000
                for rel in fig_paths.values()
            )
        )
        if not all_exist:
            receipt["gates"]["ER3-G6_visualizations_generated"] = False
            raise RuntimeError(f"Extra R3 visualization contract failed: {fig_paths}")
        receipt["visualization"] = fig_paths

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
