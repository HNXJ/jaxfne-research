"""Tier 3 Large (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) Rung 5: Continuous Non-Reset Omission GLO.

Additive module preserving Lite R1-R8, Mid R1-R8, and Large R1-R4 verbatim. Inherits the qualified
Large R3 v6 / R4 v2 delayed-loop damping (``r1.motor_gain=0.30`` inside ``LARGE_R4_PARAMS``) and the
single causal conduction-matched tempo lag ``om_lag_steps=1`` (``20 ms``, matching the extra hop
latency from Mid to Large so present-tone ``AAAA_std`` ``e_om_mean`` drops from ``0.0771`` to
``0.0474`` on unused diagnostic seeds ``[16135..16138]``), while keeping all other ``LiteR5Params``
values identical (``g_om_pA=600.0``, ``veto_gain=4.0``, ``e_om_thr=0.05``, ``w_conc_thr=0.05``,
``w_conc_width=0.05``).

Reuses tier-safe ``run_adexeph_oglo_trial`` and exact ``R5-G1..R5-G6`` gates under
``LR5-G1..LR5-G6`` with ``jaxfne==0.5.20`` persistent XLA caching in main and spawn workers,
balanced per-(seed, cond_chunk) spawn dispatch, explicit authorization guard, receipt-before-plot
persistence, ``passed``-before-``V3`` rendering, and 7-area V0-V3 Okabe-Ito figures.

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
)
from jomission.omission_techtree.large_r2_flash import LARGE_AREA_COLORS
from jomission.omission_techtree.large_r4_glo import LARGE_R4_PARAMS
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    _summary_stats,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.lite_r5_oglo import (
    DT005_COND_NAMES,
    OGLO_COND_NAMES,
    OGLO_CONDITIONS,
    LiteR5Params,
    _paired_contrast,
    _verify_r4_cross_path_parity,
    run_adexeph_oglo_trial,
)

LARGE_R5_DEV_SEEDS_20: list[int] = list(range(16201, 16221))
LARGE_R5_OM_LAG_STEPS: int = 1
LARGE_R5_PARAMS: LiteR5Params = LiteR5Params(r4=LARGE_R4_PARAMS, om_lag_steps=LARGE_R5_OM_LAG_STEPS)
_AREA_BOUNDARIES: tuple[int, ...] = (45, 90, 135, 180, 225, 270)
_AREA_YTICKS: list[int] = [45 * i + 22 for i in range(7)]


def _run_large_r5_task(
    task: tuple[str, int, tuple[str, ...], LiteR5Params],
) -> tuple[str, int, dict[str, Any]]:
    """Balanced spawn worker executing a chunk of conditions for one seed at dt=0.1 or dt=0.05 ms."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, params = task
    net = build_adexeph_network("large")
    cond_map = {c[0]: c for c in OGLO_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, Any] = {}
    for cname in cnames:
        _, hab, prb, jit, stim_on, alpha, g_ctx, g_fb, _g_om = cond_map[cname]
        out[cname] = run_adexeph_oglo_trial(
            net,
            seed=seed,
            hab_pattern=hab,
            probe_pattern=prb,
            jitter=jit,
            alpha=alpha,
            stim_pA=params.r4.stim_pA if stim_on else 0.0,
            u_dep=params.r4.r3.u_dep,
            g_ctx_pA=g_ctx,
            g_fb=g_fb,
            g_om_pA=params.g_om_pA,
            params=params,
            dt_ms_override=dt_override,
        )
    return kind, int(seed), out


def generate_large_r5_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR5Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    tr_ao: dict[str, Any],
    tr_bo: dict[str, Any],
    tr_jit: dict[str, Any],
    tr_ns: dict[str, Any],
    *,
    fig_prefix: str = "large_r5",
) -> dict[str, str]:
    """Generate 7-area Large R5 V0-V3 Okabe-Ito figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    rep_seed = int(receipt["seeds"][0])
    n_seeds = len(receipt["seeds"])
    r1 = params.r4.r3.r1

    # V0: 7-area architecture & damped resonator bank schematic + ephaptic kernel
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.8, 4.7), gridspec_kw={"width_ratios": [1.72, 1.0]})
    area_x = [0.35 + i * 1.15 for i in range(n_areas)]
    x_right = area_x[-1] + 1.45
    ax0.set_xlim(-0.85, x_right)
    ax0.set_ylim(-0.68, 3.68)
    ax0.axis("off")
    ax0.set_title(
        "V0: Large R5 AdexEph + sSTD + Hebbian T + Resonator Bank (N = 315, 7 areas)",
        fontsize=10.2,
        fontweight="bold",
    )
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(areas):
        col = LARGE_AREA_COLORS[aname]
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=9.8, fontweight="bold", color=col)
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.35, ly - 0.27), 0.70, 0.54, facecolor=fc, edgecolor=col, lw=1.15)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=6.4)
        ax0.annotate("", xy=(area_x[ai], layer_y["S"] - 0.27), xytext=(area_x[ai], layer_y["M"] + 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.05))
        ax0.annotate("", xy=(area_x[ai] + 0.13, layer_y["D"] + 0.27), xytext=(area_x[ai] + 0.13, layer_y["S"] - 0.27),
                     arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.05))
    for ai in range(n_areas - 1):
        ax0.annotate("", xy=(area_x[ai + 1] - 0.35, layer_y["M"]), xytext=(area_x[ai] + 0.35, layer_y["S"]),
                     arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.3))
        ax0.annotate("", xy=(area_x[ai] + 0.35, layer_y["D"]), xytext=(area_x[ai + 1] - 0.35, layer_y["D"]),
                     arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=1.0, ls="--"))
    ax0.annotate(
        f"A:(0,1) / B:(2,3)\n+{params.r4.stim_pA:.0f} pA",
        xy=(area_x[0] - 0.35, layer_y["M"]),
        xytext=(-0.82, layer_y["M"] + 0.08),
        fontsize=6.2,
        color=OI_VERMILION,
        fontweight="bold",
        va="center",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.15),
    )
    ax0.annotate(
        f"e_om\n(g_om={params.g_om_pA:.0f} pA,\nlag={params.om_lag_steps})",
        xy=(area_x[6] + 0.35, layer_y["S"]),
        xytext=(area_x[6] + 0.48, layer_y["S"] + 0.25),
        ha="left",
        va="bottom",
        fontsize=6.3,
        color=OI_VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.15),
    )
    ax0.text(
        0.5 * (area_x[0] + area_x[-1]),
        -0.25,
        f"mg={r1.motor_gain:.2f} · K=5 resonators (0.32–0.80 s) · "
        f"om_lag={params.om_lag_steps} ({params.om_lag_steps * int(round(r1.dt_ctrl_s * 1000))} ms) · "
        f"c_ent({params.w_conc_thr:.2f},{params.w_conc_width:.2f}) · s_veto({params.veto_gain:.1f}) · "
        f"e_om_thr={params.e_om_thr:.2f} · 0 oracle flags",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#333333",
    )

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=4, color=OI_BLUE, alpha=0.5, label=f"E targets ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=4, color=OI_VERMILION, alpha=0.5, label=f"PV targets ({int(np.sum(~net.is_exc))})")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in _AREA_BOUNDARIES:
        ax1.axvline(b, color="#999999", ls=":", lw=0.75)
        ax1.axhline(b, color="#999999", ls=":", lw=0.75)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
    fig.tight_layout()
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (7 areas)
    fig, ax = plt.subplots(figsize=(10.2, 4.9))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=2.2, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=3.2, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in _AREA_BOUNDARIES:
        ax.axhline(b, color="#777777", ls="--", lw=0.75)
    ax.set_yticks(_AREA_YTICKS)
    ax.set_yticklabels(areas)
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Large R5 Spontaneous 1.0 s Raster (alpha = 0.02, mg = {r1.motor_gain:.2f}, seed = {rep_seed}, "
        f"max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.6,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop OGLO trace (dynamic abort count)
    dt_c = r1.dt_ctrl_s
    t_ao = np.arange(len(tr_ao["trace"]["r"])) * dt_c
    t_bo = np.arange(len(tr_bo["trace"]["r"])) * dt_c
    t_jt = np.arange(len(tr_jit["trace"]["r"])) * dt_c
    t_ns = np.arange(len(tr_ns["trace"]["r"])) * dt_c
    v2_aborts = sum(int(tr["n_aborted"]) for tr in (tr_ao, tr_bo, tr_jit, tr_ns))

    fig, (ax_r, ax_p, ax_e) = plt.subplots(3, 1, figsize=(10.8, 7.0), sharex=False)
    ax_r.plot(t_ao, tr_ao["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_omit")
    ax_r.plot(t_bo, tr_bo["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_omit")
    ax_r.plot(t_jt, tr_jit["trace"]["r"], color=OI_ORANGE, lw=0.9, ls="--", alpha=0.8, label="Jitter_omit")
    ax_r.plot(t_ns, tr_ns["trace"]["r"], color=OI_GREEN, lw=0.9, ls=":", alpha=0.85, label="NoStim")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.8)
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(
        f"V2: Large R5 Continuous Non-Reset Closed-Loop OGLO (seed = {rep_seed}, {v2_aborts} aborts)",
        fontsize=10.4,
        fontweight="bold",
    )
    ax_r.legend(loc="upper right", fontsize=7.5, ncol=4, frameon=True)

    ax_p.plot(t_ao, tr_ao["trace"]["p_temp"], color=OI_BLUE, lw=1.1, label="AAAA_omit p_temp")
    ax_p.plot(t_bo, tr_bo["trace"]["p_temp"], color=OI_VERMILION, lw=1.0, alpha=0.8, label="AAAB_omit p_temp")
    ax_p.plot(t_jt, tr_jit["trace"]["p_temp"], color=OI_ORANGE, lw=1.0, ls="--", label="Jitter_omit p_temp")
    ax_p.plot(t_ns, tr_ns["trace"]["p_temp"], color=OI_GREEN, lw=0.9, ls=":", label="NoStim p_temp")
    ax_p.set_ylabel("Tempo p_temp")
    ax_p.set_ylim(-0.05, 1.18)
    ax_p.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    eo_ao = tr_ao["trace"]["e_om"]
    eo_bo = tr_bo["trace"]["e_om"]
    ax_e.plot(t_ao, eo_ao[:, 0], color=OI_BLUE, lw=1.1, label="AAAA_omit e_om[A]")
    ax_e.plot(t_ao, eo_ao[:, 1], color=OI_SKY, lw=0.9, ls="--", label="AAAA_omit e_om[B]")
    ax_e.plot(t_bo, eo_bo[:, 0], color=OI_ORANGE, lw=0.9, ls=":", label="AAAB_omit e_om[A]")
    ax_e.plot(t_bo, eo_bo[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB_omit e_om[B]")
    ax_e.set_ylabel("Omission PE e_om")
    ax_e.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_e.set_ylim(-0.05, 1.15)
    ax_e.legend(loc="upper left", fontsize=7.5, ncol=4, frameon=True)

    fig.tight_layout()
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: Multi-seed 7-area OGLO summary atlas (3 panels)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6))
    cond_s = receipt["conditions"]

    # Panel A: Temporal expectation p_temp across conditions
    ax = axes[0]
    p_keys = ["AAAA_std", "AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim"]
    p_lbls = ["AAAA\nstd", "AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter\nomit", "Co-\nomit", "No\nStim"]
    xp = np.arange(len(p_keys))
    p_cols = [OI_SKY, OI_BLUE, OI_VERMILION, OI_ORANGE, "#888888", "#bbbbbb", OI_GREEN]
    ax.bar(xp, [cond_s[k]["p_temp_om_mean"]["mean"] for k in p_keys], 0.68,
           yerr=[cond_s[k]["p_temp_om_mean"]["se"] for k in p_keys], capsize=3, color=p_cols)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_lbls, fontsize=7.3)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean p_temp ([40, 200) ms)")
    ax.set_title(f"A. Tempo Entrainment (n = {n_seeds})", fontsize=10, fontweight="bold")

    # Panel B: PFC & V1 rates across omission vs controls
    ax = axes[1]
    r_keys = ["AAAA_omit", "AAAB_omit", "AAA__std", "AAAA_jitter_omit", "AAAA_coomit", "NoStim", "C0_AAAA_omit", "AAAA_dev"]
    r_lbls = ["AAAA\nomit", "AAAB\nomit", "AAA_\nstd*", "Jitter", "Co-\nomit", "No\nStim", "C0\nomit", "AAAA\ndev"]
    xr = np.arange(len(r_keys))
    pfc_vals = [cond_s[k]["om_hz"]["PFC"]["mean"] for k in r_keys]
    pfc_errs = [cond_s[k]["om_hz"]["PFC"]["se"] for k in r_keys]
    v1_vals = [cond_s[k]["om_hz"]["V1"]["mean"] for k in r_keys]
    v1_errs = [cond_s[k]["om_hz"]["V1"]["se"] for k in r_keys]
    _finite_b = [v + e for v, e in zip(pfc_vals + v1_vals, pfc_errs + v1_errs) if math.isfinite(v + e)]
    ymax_b = max(_finite_b) if _finite_b else 1.0
    ax.bar(xr - 0.19, pfc_vals, 0.38, yerr=pfc_errs, capsize=2.5, color=OI_BLUE, label="PFC E")
    ax.bar(xr + 0.19, v1_vals, 0.38, yerr=v1_errs, capsize=2.5, color=OI_GREEN, label="V1 E")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=7.0)
    ax.set_ylim(0, ymax_b * 1.25 + 0.5)
    ax.set_ylabel("Mean E rate (Hz, [40, 200) ms)")
    ax.set_title("B. Omission & Control Rates", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2, frameon=True)

    # Panel C: Identity-selective PFC(S) bias (A - B)
    ax = axes[2]
    b_keys = ["AAAA_omit", "AAAB_omit", "C0_AAAA_omit", "C0_AAAB_omit", "Alpha0_AAAA_omit", "AAA__std", "AAAA_dev"]
    b_lbls = ["AAAA\nomit", "AAAB\nomit", "C0\nAAAA", "C0\nAAAB", "α=0\nAAAA", "AAA_\nstd*", "AAAA\ndev"]
    xb = np.arange(len(b_keys))
    b_vals = [cond_s[k]["id_bias_om_hz"]["mean"] for k in b_keys]
    b_errs = [cond_s[k]["id_bias_om_hz"]["se"] for k in b_keys]
    b_cols = [OI_BLUE if v >= 0 else OI_VERMILION for v in b_vals]
    ax.bar(xb, b_vals, 0.65, yerr=b_errs, capsize=3, color=b_cols)
    ax.axhline(0.0, color="#444444", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(b_lbls, fontsize=7.2)
    ax.set_ylabel("PFC(S) bias A − B (Hz)")
    ax.set_title("C. Identity-Selective Omission", fontsize=10, fontweight="bold")

    fig.suptitle(
        f"V3: Large R5 7-Area OGLO Atlas (passed = {receipt['passed']}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]})",
        fontsize=10.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_large_r5_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR5Params = LARGE_R5_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_large_r5: bool = False,
    max_workers: int = 8,
    n_dt005_seeds: int = 6,
    fig_prefix: str = "large_r5",
    parent_commit: str = "410923ee",
    schema_name: str = "techtree_large_r5_oglo_v1",
    parent_negative_receipt: str | None = None,
) -> dict[str, Any]:
    """Execute Tier 3 Large R5 continuous non-reset OGLO qualification and evaluate LR5-G1..LR5-G6."""
    if not owner_authorized_large_r5:
        raise PermissionError("Large R5 qualification requires owner_authorized_large_r5=True.")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else LARGE_R5_DEV_SEEDS_20, tier="large")
    if len(use_seeds) < 10:
        raise ValueError(f"Large R5 qualification requires >=10 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("large")
    parity = _verify_r4_cross_path_parity(net, seed=use_seeds[0], params=params)

    dt005_seeds = use_seeds[: int(n_dt005_seeds)]
    cond_chunks = [tuple(OGLO_COND_NAMES[i : i + 3]) for i in range(0, len(OGLO_COND_NAMES), 3)]
    # Dispatch dt=0.05 single-condition tasks first, then balanced 3-condition main chunks.
    tasks: list[tuple[str, int, tuple[str, ...], LiteR5Params]] = [
        ("dt005", s, (cname,), params) for s in dt005_seeds for cname in DT005_COND_NAMES
    ] + [
        ("main", s, chunk, params) for s in use_seeds for chunk in cond_chunks
    ]

    bundle_map: dict[int, dict[str, Any]] = {s: {"seed": int(s)} for s in use_seeds}
    dt005_map: dict[int, dict[str, Any]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, seed, payload in ex.map(_run_large_r5_task, tasks):
                if kind == "main":
                    bundle_map[seed].update(payload)
                else:
                    dt005_map[seed].update(payload)
    else:
        for task in tasks:
            kind, seed, payload = _run_large_r5_task(task)
            if kind == "main":
                bundle_map[seed].update(payload)
            else:
                dt005_map[seed].update(payload)

    bundles = [bundle_map[s] for s in use_seeds]
    dt005_raw = [dt005_map[s] for s in dt005_seeds]

    # Summarize all 12 conditions
    cond_stats: dict[str, Any] = {}
    for cname in OGLO_COND_NAMES:
        recs = [b[cname] for b in bundles]
        cond_stats[cname] = {
            "n_completed": int(sum(r["completed"] for r in recs)),
            "success_rate": float(sum(r["completed"] for r in recs) / len(recs)),
            "n_psth_complete": int(sum(r["psth_complete"] for r in recs)),
            "total_aborts": int(sum(r["n_aborted"] for r in recs)),
            "active_err": _summary_stats([r["mean_active_error"] for r in recs]),
            "final_radius": _summary_stats([r["final_radius"] for r in recs]),
            "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in recs)),
            "min_x_syn": float(min(r["min_x_syn"] for r in recs)),
            "max_x_syn": float(max(r["max_x_syn"] for r in recs)),
            "min_yhat": float(min(r["min_yhat"] for r in recs)),
            "max_yhat": float(max(r["max_yhat"] for r in recs)),
            "min_ptemp": float(min(r["min_ptemp"] for r in recs)),
            "max_ptemp": float(max(r["max_ptemp"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "area_rates_hz": {
                a: {
                    "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in recs]),
                    "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in recs]),
                }
                for a in net.areas
            },
            "om_hz": {a: _summary_stats([r["om_hz"][a] for r in recs]) for a in net.areas},
            "ev_r4_hz": {a: _summary_stats([r["ev_r4_hz"][a] for r in recs]) for a in net.areas},
            "pfcs_a_om_hz": _summary_stats([r["pfcs_a_om_hz"] for r in recs]),
            "pfcs_b_om_hz": _summary_stats([r["pfcs_b_om_hz"] for r in recs]),
            "id_bias_om_hz": _summary_stats([r["id_bias_om_hz"] for r in recs]),
            "p_temp_om_mean": _summary_stats([r["p_temp_om_mean"] for r in recs]),
            "e_om_mean": {
                "A": _summary_stats([r["e_om_mean"][0] for r in recs]),
                "B": _summary_stats([r["e_om_mean"][1] for r in recs]),
            },
            "e_om_peak": {
                "A": _summary_stats([r["e_om_peak"][0] for r in recs]),
                "B": _summary_stats([r["e_om_peak"][1] for r in recs]),
            },
            "i_om_realized_mean_pA": {
                "A": _summary_stats([r["i_om_realized_mean_pA"][0] for r in recs]),
                "B": _summary_stats([r["i_om_realized_mean_pA"][1] for r in recs]),
            },
            "i_om_realized_peak_pA": {
                "A": _summary_stats([r["i_om_realized_peak_pA"][0] for r in recs]),
                "B": _summary_stats([r["i_om_realized_peak_pA"][1] for r in recs]),
            },
        }

    ns_recs = [b["NoStim"] for b in bundles]
    ns_drift_e = {a: _summary_stats([r["stationarity_drift_e_hz"][a] for r in ns_recs]) for a in net.areas}

    leak_omit = max(
        abs(b["AAAA_omit"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in net.areas
    )
    leak_dev = max(
        abs(b["AAAA_dev"]["pre_p4_hz"][a] - b["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in net.areas
    )

    def _col(cname: str, fn) -> list[float]:
        return [float(fn(b[cname])) for b in bundles]

    contrasts = {
        "ptemp_aaaa_omit_minus_jitter": _paired_contrast(_col("AAAA_omit", lambda r: r["p_temp_om_mean"]), _col("AAAA_jitter_omit", lambda r: r["p_temp_om_mean"])),
        "ptemp_aaaa_omit_minus_coomit": _paired_contrast(_col("AAAA_omit", lambda r: r["p_temp_om_mean"]), _col("AAAA_coomit", lambda r: r["p_temp_om_mean"])),
        "pfc_aaaa_omit_minus_nostim": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("NoStim", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaab_omit_minus_nostim": _paired_contrast(_col("AAAB_omit", lambda r: r["om_hz"]["PFC"]), _col("NoStim", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_jitter": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAAA_jitter_omit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_coomit": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAAA_coomit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaaa_omit_minus_aaa__std": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("AAA__std", lambda r: r["om_hz"]["PFC"])),
        "v1_aaaa_dev_minus_aaaa_omit": _paired_contrast(_col("AAAA_dev", lambda r: r["om_hz"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz"]["V1"])),
        "v1_aaaa_std_minus_aaaa_omit": _paired_contrast(_col("AAAA_std", lambda r: r["om_hz"]["V1"]), _col("AAAA_omit", lambda r: r["om_hz"]["V1"])),
        "id_flip_aaaa_minus_aaab": _paired_contrast(_col("AAAA_omit", lambda r: r["id_bias_om_hz"]), _col("AAAB_omit", lambda r: r["id_bias_om_hz"])),
        "pfc_aaaa_omit_minus_c0": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("C0_AAAA_omit", lambda r: r["om_hz"]["PFC"])),
        "pfc_aaab_omit_minus_c0": _paired_contrast(_col("AAAB_omit", lambda r: r["om_hz"]["PFC"]), _col("C0_AAAB_omit", lambda r: r["om_hz"]["PFC"])),
        "id_flip_full_minus_c0": _paired_contrast(
            [b["AAAA_omit"]["id_bias_om_hz"] - b["AAAB_omit"]["id_bias_om_hz"] for b in bundles],
            [b["C0_AAAA_omit"]["id_bias_om_hz"] - b["C0_AAAB_omit"]["id_bias_om_hz"] for b in bundles],
        ),
        "r4_compat_v1_dev_minus_std": _paired_contrast(_col("AAAA_dev", lambda r: r["ev_r4_hz"]["V1"]), _col("AAAA_std", lambda r: r["ev_r4_hz"]["V1"])),
        "r4_compat_pfc_dev_minus_std": _paired_contrast(_col("AAAA_dev", lambda r: r["ev_r4_hz"]["PFC"]), _col("AAAA_std", lambda r: r["ev_r4_hz"]["PFC"])),
        "ephaptic_pfc_aaaa_omit_diff": _paired_contrast(_col("AAAA_omit", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAAA_omit", lambda r: r["om_hz"]["PFC"])),
        "ephaptic_pfc_aaa__std_diff": _paired_contrast(_col("AAA__std", lambda r: r["om_hz"]["PFC"]), _col("Alpha0_AAA__std", lambda r: r["om_hz"]["PFC"])),
    }

    dt_pfc_diff = [d["AAAA_omit"]["om_hz"]["PFC"] - d["NoStim"]["om_hz"]["PFC"] for d in dt005_raw]
    dt_id_flip = [d["AAAA_omit"]["id_bias_om_hz"] - d["AAAB_omit"]["id_bias_om_hz"] for d in dt005_raw]
    dt_all_done = all(d[c]["completed"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt_all_ab0 = sum(d[c]["n_aborted"] for d in dt005_raw for c in DT005_COND_NAMES) == 0
    dt_all_fin = all(d[c]["all_finite"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt_max_r = max(d[c]["max_cell_rate_hz"] for d in dt005_raw for c in DT005_COND_NAMES)
    dt005_summary = {
        "seeds": dt005_seeds,
        "conditions": list(DT005_COND_NAMES),
        "all_completed": bool(dt_all_done),
        "all_zero_aborts": bool(dt_all_ab0),
        "all_finite": bool(dt_all_fin),
        "max_cell_rate_hz": float(dt_max_r),
        "pfc_aaaa_omit_minus_nostim_hz": float(np.mean(dt_pfc_diff)),
        "id_flip_aaaa_minus_aaab_hz": float(np.mean(dt_id_flip)),
        "per_seed": dt005_raw,
    }

    rep_ref = bundles[0]["AAAA_omit"]
    rep_run = run_adexeph_oglo_trial(
        net,
        seed=use_seeds[0],
        hab_pattern="AAAA",
        probe_pattern="AAA_",
        jitter=False,
        alpha=0.02,
        stim_pA=params.r4.stim_pA,
        u_dep=params.r4.r3.u_dep,
        g_ctx_pA=params.r4.g_ctx_pA,
        g_fb=params.r4.g_fb,
        g_om_pA=params.g_om_pA,
        params=params,
    )
    rel_diffs: dict[str, float] = {}
    for key in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "p_temp_om_mean"):
        denom = max(1e-12, abs(float(rep_ref[key])))
        rel_diffs[key] = float(abs(float(rep_run[key]) - float(rep_ref[key])) / denom)
    max_rel = float(max(rel_diffs.values()))
    repeat_check = {
        "seed": int(use_seeds[0]),
        "condition": "AAAA_omit",
        "rel_diff": rel_diffs,
        "max_rel_diff": max_rel,
        "passed": bool(max_rel <= 0.01),
    }

    # Exact frozen Lite/Mid R5 gates under LR5-G1..LR5-G6 (zero threshold relaxation)
    per_cond_aborts = {c: int(cond_stats[c]["total_aborts"]) for c in OGLO_COND_NAMES}
    total_aborts = sum(per_cond_aborts.values())
    all_psth_ok = all(cond_stats[c]["n_psth_complete"] == len(use_seeds) for c in OGLO_COND_NAMES)
    max_pre_p4_leak = max(float(leak_omit), float(leak_dev))
    g1 = bool(parity["passed"] and net.eph_cross_area_edges == 0 and all_psth_ok and total_aborts == 0 and max_pre_p4_leak == 0.0)

    all_fin = all(cond_stats[c]["all_finite"] for c in OGLO_COND_NAMES)
    max_cell_all = max(cond_stats[c]["max_cell_rate_hz"] for c in OGLO_COND_NAMES)
    x_ok = all(cond_stats[c]["min_x_syn"] >= 0.45 and cond_stats[c]["max_x_syn"] <= 1.0 for c in OGLO_COND_NAMES)
    yh_ok = all(cond_stats[c]["min_yhat"] >= 0.0 and cond_stats[c]["max_yhat"] <= 1.0 for c in OGLO_COND_NAMES)
    pt_ok = all(cond_stats[c]["min_ptemp"] >= 0.0 and cond_stats[c]["max_ptemp"] <= 1.0 for c in OGLO_COND_NAMES)
    rates_ok = all(
        1.0 <= cond_stats["AAAA_omit"]["area_rates_hz"][a]["E"]["mean"] <= 25.0
        and 2.0 <= cond_stats["AAAA_omit"]["area_rates_hz"][a]["PV"]["mean"] <= 50.0
        for a in net.areas
    )
    ns_stat_ok = all(abs(ns_drift_e[a]["mean"]) < 1.5 for a in net.areas)
    ns_pt_ok = cond_stats["NoStim"]["p_temp_om_mean"]["mean"] < 0.05
    ns_eom_ok = max(cond_stats["NoStim"]["e_om_mean"]["A"]["mean"], cond_stats["NoStim"]["e_om_mean"]["B"]["mean"]) < 0.05
    g2 = bool(all_fin and max_cell_all < 80.0 and x_ok and yh_ok and pt_ok and rates_ok and ns_stat_ok and ns_pt_ok and ns_eom_ok)

    min_complete = int(math.ceil(0.9 * len(use_seeds)))
    min_id_pos = int(math.ceil(0.8 * len(use_seeds)))
    g3 = bool(all(cond_stats[c]["n_completed"] >= min_complete and cond_stats[c]["active_err"]["mean"] < 0.50 for c in OGLO_COND_NAMES))

    g4a = bool(
        cond_stats["AAAA_omit"]["p_temp_om_mean"]["mean"] > 0.30
        and cond_stats["AAAB_omit"]["p_temp_om_mean"]["mean"] > 0.30
        and contrasts["ptemp_aaaa_omit_minus_jitter"]["diff"]["mean"] > 0.20
        and contrasts["ptemp_aaaa_omit_minus_jitter"]["p_sf"] < 0.05
        and contrasts["ptemp_aaaa_omit_minus_coomit"]["diff"]["mean"] > 0.25
        and contrasts["ptemp_aaaa_omit_minus_coomit"]["p_sf"] < 0.05
        and cond_stats["NoStim"]["p_temp_om_mean"]["mean"] < 0.05
    )
    g4b = bool(
        contrasts["pfc_aaaa_omit_minus_nostim"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_nostim"]["p_sf"] < 0.05
        and contrasts["pfc_aaab_omit_minus_nostim"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaab_omit_minus_nostim"]["p_sf"] < 0.05
        and contrasts["pfc_aaaa_omit_minus_jitter"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_jitter"]["p_sf"] < 0.05
        and contrasts["pfc_aaaa_omit_minus_coomit"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_coomit"]["p_sf"] < 0.05
        and contrasts["v1_aaaa_dev_minus_aaaa_omit"]["diff"]["mean"] > 1.0
        and contrasts["v1_aaaa_dev_minus_aaaa_omit"]["p_sf"] < 0.05
        and contrasts["v1_aaaa_std_minus_aaaa_omit"]["diff"]["mean"] > 0.5
        and contrasts["v1_aaaa_std_minus_aaaa_omit"]["p_sf"] < 0.05
    )
    g4c = bool(
        contrasts["id_flip_aaaa_minus_aaab"]["diff"]["mean"] > 4.0
        and contrasts["id_flip_aaaa_minus_aaab"]["n_pos"] >= min_id_pos
        and contrasts["id_flip_aaaa_minus_aaab"]["p_sf"] < 0.05
        and cond_stats["AAAA_omit"]["id_bias_om_hz"]["mean"] > 0.0
        and cond_stats["AAAB_omit"]["id_bias_om_hz"]["mean"] < 0.0
        and contrasts["pfc_aaaa_omit_minus_c0"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaaa_omit_minus_c0"]["p_sf"] < 0.05
        and contrasts["pfc_aaab_omit_minus_c0"]["diff"]["mean"] > 1.0
        and contrasts["pfc_aaab_omit_minus_c0"]["p_sf"] < 0.05
        and contrasts["id_flip_full_minus_c0"]["diff"]["mean"] > 3.0
        and contrasts["id_flip_full_minus_c0"]["p_sf"] < 0.05
    )
    g4d = bool(
        contrasts["r4_compat_v1_dev_minus_std"]["diff"]["mean"] > 0.5
        and contrasts["r4_compat_v1_dev_minus_std"]["p_sf"] < 0.05
        and contrasts["r4_compat_pfc_dev_minus_std"]["diff"]["mean"] > 1.0
        and contrasts["r4_compat_pfc_dev_minus_std"]["p_sf"] < 0.05
    )
    g4 = bool(g4a and g4b and g4c and g4d)

    g5 = bool(
        dt_all_done
        and dt_all_ab0
        and dt_all_fin
        and dt_max_r < 80.0
        and dt005_summary["pfc_aaaa_omit_minus_nostim_hz"] > 0.0
        and dt005_summary["id_flip_aaaa_minus_aaab_hz"] > 0.0
        and repeat_check["passed"]
    )

    p4 = params.r4
    r1 = p4.r3.r1
    receipt: dict[str, Any] = {
        "schema": schema_name,
        "tier": "large",
        "rung": "R5_fixation_oglo",
        "mechanism": "large_r4_mg030_plus_frozen_r5_resonator_cent_sveto_omlag1",
        "parent_commit": parent_commit,
        **({"parent_negative_receipt": parent_negative_receipt} if parent_negative_receipt else {}),
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": xla_cache_enabled,
        "empirical_omission_data_accessed": False,
        "seeds": [int(s) for s in use_seeds],
        "params": {
            "r1_motor_gain": r1.motor_gain,
            "stim_pA": p4.stim_pA,
            "g_ctx_pA": p4.g_ctx_pA,
            "g_fb": p4.g_fb,
            "g_om_pA": params.g_om_pA,
            "e_om_thr": params.e_om_thr,
            "veto_gain": params.veto_gain,
            "om_lag_steps": params.om_lag_steps,
            "osc_periods_s": list(params.osc_periods_s),
            "damping_cycles": params.damping_cycles,
            "kappa_osc": params.kappa_osc,
            "eta_osc": params.eta_osc,
            "th_temp": params.th_temp,
            "th_temp_width": params.th_temp_width,
            "w_conc_thr": params.w_conc_thr,
            "w_conc_width": params.w_conc_width,
            "om_win_steps": [params.om_win_start, params.om_win_end],
            "r4_win_steps": [p4.probe_p4_step, p4.probe_p4_step + p4.evoked_window_steps],
            "pre_p4_win_steps": [p4.probe_p4_step - p4.pre_p4_steps, p4.probe_p4_step],
            "active_duration_s": p4.active_duration_s,
            "max_total_s": p4.max_total_s,
            "u_dep": p4.r3.u_dep,
            "x_min": p4.r3.x_min,
        },
        "current_proportionality": {
            "stim_pA": p4.stim_pA,
            "g_ctx_pA": p4.g_ctx_pA,
            "g_om_pA": params.g_om_pA,
            "AAAA_omit_I_om_A_mean_pA": cond_stats["AAAA_omit"]["i_om_realized_mean_pA"]["A"]["mean"],
            "AAAA_omit_I_om_A_peak_pA": cond_stats["AAAA_omit"]["i_om_realized_peak_pA"]["A"]["mean"],
            "AAAB_omit_I_om_B_mean_pA": cond_stats["AAAB_omit"]["i_om_realized_mean_pA"]["B"]["mean"],
            "AAAB_omit_I_om_B_peak_pA": cond_stats["AAAB_omit"]["i_om_realized_peak_pA"]["B"]["mean"],
        },
        "parity_g1": parity,
        "total_aborts": int(total_aborts),
        "per_cond_aborts": per_cond_aborts,
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "pre_p4_leak_omit_minus_std_hz": float(leak_omit),
        "pre_p4_leak_dev_minus_std_hz": float(leak_dev),
        "conditions": cond_stats,
        "no_stim_stationarity_drift_e_hz": ns_drift_e,
        "contrasts": contrasts,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "LR5-G1_parity_psth_aborts_and_zero_leak": g1,
            "LR5-G2_admissibility_bounds_and_stationarity": g2,
            "LR5-G3_continuous_16s_fixation": g3,
            "LR5-G4_oglo_dissociation_and_compat": g4,
            "LR5-G4a_tempo_entrainment_specificity": g4a,
            "LR5-G4b_omission_vs_controls_and_v1_silence": g4b,
            "LR5-G4c_identity_flip_and_c0_collapse": g4c,
            "LR5-G4d_r4_glo_backward_compat": g4d,
            "LR5-G5_dt005_and_determinism": g5,
            "LR5-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
    }

    # Receipt-before-plot persistence (initial snapshot before V0-V3 render), then final update.
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=r1)
        tr_ao = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_bo = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAB", probe_pattern="AAA_", jitter=False, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_jit = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="AAAA", probe_pattern="AAA_", jitter=True, alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        tr_ns = run_adexeph_oglo_trial(net, seed=use_seeds[0], hab_pattern="____", probe_pattern="____", jitter=False, alpha=0.02, stim_pA=0.0, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params, record_trace=True)
        receipt["passed"] = bool(all(k == "LR5-G6_visualizations_generated" or v for k, v in receipt["gates"].items()))
        vpaths = generate_large_r5_v0_to_v3_figures(
            net, params, fig_dir, receipt, spont, tr_ao, tr_bo, tr_jit, tr_ns, fig_prefix=fig_prefix
        )
        receipt["visualization"] = vpaths
        receipt["gates"]["LR5-G6_visualizations_generated"] = bool(len(vpaths) == 4)

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)

    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
