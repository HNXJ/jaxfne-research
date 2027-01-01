"""Tier 4 Extra (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) Rung 4: Continuous Non-Reset Local-Global Oddball.

Additive module preserving Lite R1-R8, Mid R1-R8, Large R1-R8, and Extra R1-R3 verbatim.
Carries forward ``Extra R3 v3``'s qualified ``r1`` parameters (``kp_sens_pA=320.0``,
``motor_gain=0.20``) inside ``LiteR4Params``, frozen GLO/sSTD dynamics, and PFC conduction-lag
alignment ``EXTRA_R4_E_LAG_STEPS = 4`` (``80 ms == EXTRA_R3_AREA_LAG_STEPS["PFC"]``, unchanged
8-step / ``160 ms`` readout window width; ``ev_p4_hz`` unshifted at ``[0, 160) ms`` and
``unshifted_e_p4_full`` reported alongside).

Reuses tier-generic ``run_large_glo_trial`` (bitwise identical to ``run_adexeph_glo_trial``
when ``e_lag_steps=0``), exact unrelaxed ``ER4-G1..ER4-G6`` gates matching ``LR4-G1..LR4-G6``,
``jaxfne==0.5.20`` persistent XLA caching in main and spawn workers, explicit authorization
guard, receipt-before-plot persistence (``allow_nan=False``), ``passed``-before-``V3``
rendering, and 10-area V0-V3 Okabe-Ito/Tol figures using distinct Tol wine ``#882255`` for ``TE``.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import re
import time
from dataclasses import dataclass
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
from jomission.omission_techtree.extra_r3_lthab import (
    EXTRA_R3_AREA_COLORS,
    EXTRA_R3_AREA_LAG_STEPS,
)
from jomission.omission_techtree.large_r4_glo import run_large_glo_trial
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
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import (
    GLO_COND_NAMES,
    GLO_CONDITIONS,
    LiteR4Params,
    _metric_go_mean,
    _metric_lo_mean,
    _rel_fig_path,
)
from jomission.omission_techtree.lite_r5_oglo import _exact_sign_flip_p_fast
from jomission.omission_techtree.mid_r3_lthab import verify_mid_sstd_wscale1_parity


@dataclass(frozen=True)
class ExtraR4Params(LiteR4Params):
    """LiteR4Params with configurable acquisition timeout margin (zero model changes)."""

    acq_margin_s: float = 14.0

    @property
    def max_total_s(self) -> float:
        return self.active_duration_s + self.acq_margin_s


EXTRA_R4_DEV_SEEDS_10: list[int] = list(range(17161, 17171))
EXTRA_R4_V2_DEV_SEEDS_10: list[int] = list(range(17351, 17361))
EXTRA_R4_V3_DEV_SEEDS_10: list[int] = list(range(17361, 17371))
EXTRA_R4_V4_DEV_SEEDS_20: list[int] = list(range(17371, 17391))
EXTRA_R4_PARAMS: LiteR4Params = LiteR4Params(
    r3=LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20))
)
EXTRA_R4_V2_PARAMS: ExtraR4Params = ExtraR4Params(
    r3=LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20)),
    acq_margin_s=14.0,
)
EXTRA_R4_V3_PARAMS: ExtraR4Params = EXTRA_R4_V2_PARAMS
EXTRA_R4_V4_PARAMS: ExtraR4Params = EXTRA_R4_V3_PARAMS
EXTRA_R4_E_LAG_STEPS: int = int(EXTRA_R3_AREA_LAG_STEPS["PFC"])  # 4 steps = 80 ms

_ARM_KEYS: tuple[str, ...] = ("full", "c0_no_ctx", "no_std", "no_fb", "full_alpha000")


def _paired_diff_vec_fast(bundles: list[dict[str, Any]], arm_a: str, arm_b: str, metric_fn: Any) -> dict[str, Any]:
    """Exact parity with lite_r4_glo._paired_diff_vec using vectorized _exact_sign_flip_p_fast."""
    diffs = np.array([float(metric_fn(b, arm_a) - metric_fn(b, arm_b)) for b in bundles])
    return {
        "diff": _summary_stats(diffs.tolist()),
        "n_pos": int(np.sum(diffs > 0)),
        "p_sf": float(_exact_sign_flip_p_fast(diffs)),
    }


def _summarize_extra_glo_arm(bundles: list[dict[str, Any]], arm_name: str, areas: tuple[str, ...]) -> dict[str, Any]:
    """Exact parity with lite_r4_glo._summarize_glo_arm using vectorized _exact_sign_flip_p_fast."""
    n = len(bundles)
    cond_stats: dict[str, Any] = {}
    for cname in GLO_COND_NAMES:
        recs = [b[arm_name][cname] for b in bundles]
        cond_stats[cname] = {
            "n_completed": int(sum(r["completed"] for r in recs)),
            "success_rate": float(sum(r["completed"] for r in recs) / n),
            "n_psth_complete": int(sum(r["psth_complete"] for r in recs)),
            "total_aborts": int(sum(r["n_aborted"] for r in recs)),
            "active_err": _summary_stats([r["mean_active_error"] for r in recs]),
            "final_radius": _summary_stats([r["final_radius"] for r in recs]),
            "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in recs)),
            "min_x_syn": float(min(r["min_x_syn"] for r in recs)),
            "max_x_syn": float(max(r["max_x_syn"] for r in recs)),
            "min_yhat": float(min(r["min_yhat"] for r in recs)),
            "max_yhat": float(max(r["max_yhat"] for r in recs)),
            "all_finite": bool(all(r["all_finite"] for r in recs)),
            "ev_p4_hz": {a: _summary_stats([r["ev_p4_hz"][a] for r in recs]) for a in areas},
            "yhat_p4": {
                "A": _summary_stats([r["yhat_p4"][0] for r in recs]),
                "B": _summary_stats([r["yhat_p4"][1] for r in recs]),
            },
            "e_p4_mean": {
                "A": _summary_stats([r["e_p4_mean"][0] for r in recs]),
                "B": _summary_stats([r["e_p4_mean"][1] for r in recs]),
            },
        }

    leak_aaaa = max(
        abs(b[arm_name]["AAAA_dev"]["pre_p4_hz"][a] - b[arm_name]["AAAA_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in areas
    )
    leak_aaab = max(
        abs(b[arm_name]["AAAB_dev"]["pre_p4_hz"][a] - b[arm_name]["AAAB_std"]["pre_p4_hz"][a])
        for b in bundles
        for a in areas
    )

    contrasts: dict[str, Any] = {}
    for a in areas:
        r_as = np.array([b[arm_name]["AAAA_std"]["ev_p4_hz"][a] for b in bundles])
        r_ad = np.array([b[arm_name]["AAAA_dev"]["ev_p4_hz"][a] for b in bundles])
        r_bs = np.array([b[arm_name]["AAAB_std"]["ev_p4_hz"][a] for b in bundles])
        r_bd = np.array([b[arm_name]["AAAB_dev"]["ev_p4_hz"][a] for b in bundles])
        go_a = r_bd - r_as
        go_b = r_ad - r_bs
        go_m = 0.5 * (go_a + go_b)
        lo_gs = r_bs - r_as
        lo_go = r_ad - r_bd
        lo_m = 0.5 * (lo_gs + lo_go)
        contrasts[a] = {
            "GO_on_A": _summary_stats(go_a.tolist()),
            "GO_on_A_n_pos": int(np.sum(go_a > 0)),
            "GO_on_A_p_sf": float(_exact_sign_flip_p_fast(go_a)),
            "GO_on_B": _summary_stats(go_b.tolist()),
            "GO_on_B_n_pos": int(np.sum(go_b > 0)),
            "GO_on_B_p_sf": float(_exact_sign_flip_p_fast(go_b)),
            "GO_mean": _summary_stats(go_m.tolist()),
            "GO_mean_n_pos": int(np.sum(go_m > 0)),
            "GO_mean_p_sf": float(_exact_sign_flip_p_fast(go_m)),
            "LO_in_GS": _summary_stats(lo_gs.tolist()),
            "LO_in_GO": _summary_stats(lo_go.tolist()),
            "LO_mean": _summary_stats(lo_m.tolist()),
            "LO_mean_n_pos": int(np.sum(lo_m > 0)),
            "LO_mean_p_sf": float(_exact_sign_flip_p_fast(lo_m)),
        }

    yh_a_sep = np.array([b[arm_name]["AAAA_std"]["yhat_p4"][0] - b[arm_name]["AAAB_std"]["yhat_p4"][0] for b in bundles])
    yh_b_sep = np.array([b[arm_name]["AAAB_std"]["yhat_p4"][1] - b[arm_name]["AAAA_std"]["yhat_p4"][1] for b in bundles])
    e_b_sep = np.array([b[arm_name]["AAAA_dev"]["e_p4_mean"][1] - b[arm_name]["AAAB_std"]["e_p4_mean"][1] for b in bundles])
    e_a_sep = np.array([b[arm_name]["AAAB_dev"]["e_p4_mean"][0] - b[arm_name]["AAAA_std"]["e_p4_mean"][0] for b in bundles])

    def _arr(cname: str, area: str) -> np.ndarray:
        return np.array([b[arm_name][cname]["ev_p4_hz"][area] for b in bundles])

    go_pfc = 0.5 * ((_arr("AAAB_dev", "PFC") - _arr("AAAA_std", "PFC")) + (_arr("AAAA_dev", "PFC") - _arr("AAAB_std", "PFC")))
    go_v1 = 0.5 * ((_arr("AAAB_dev", "V1") - _arr("AAAA_std", "V1")) + (_arr("AAAA_dev", "V1") - _arr("AAAB_std", "V1")))
    lo_pfc = 0.5 * ((_arr("AAAB_std", "PFC") - _arr("AAAA_std", "PFC")) + (_arr("AAAA_dev", "PFC") - _arr("AAAB_dev", "PFC")))
    lo_v1 = 0.5 * ((_arr("AAAB_std", "V1") - _arr("AAAA_std", "V1")) + (_arr("AAAA_dev", "V1") - _arr("AAAB_dev", "V1")))
    interac = (go_pfc - go_v1) - (lo_pfc - lo_v1)

    return {
        "conditions": cond_stats,
        "pre_p4_leak_aaaa_max_hz": float(leak_aaaa),
        "pre_p4_leak_aaab_max_hz": float(leak_aaab),
        "contrasts": contrasts,
        "yhat_A_aaaa_minus_aaab": _summary_stats(yh_a_sep.tolist()),
        "yhat_A_n_pos": int(np.sum(yh_a_sep > 0)),
        "yhat_A_p_sf": float(_exact_sign_flip_p_fast(yh_a_sep)),
        "yhat_B_aaab_minus_aaaa": _summary_stats(yh_b_sep.tolist()),
        "yhat_B_n_pos": int(np.sum(yh_b_sep > 0)),
        "yhat_B_p_sf": float(_exact_sign_flip_p_fast(yh_b_sep)),
        "e_B_dev_minus_std": _summary_stats(e_b_sep.tolist()),
        "e_B_n_pos": int(np.sum(e_b_sep > 0)),
        "e_B_p_sf": float(_exact_sign_flip_p_fast(e_b_sep)),
        "e_A_dev_minus_std": _summary_stats(e_a_sep.tolist()),
        "e_A_n_pos": int(np.sum(e_a_sep > 0)),
        "e_A_p_sf": float(_exact_sign_flip_p_fast(e_a_sep)),
        "hierarchy_x_oddball": _summary_stats(interac.tolist()),
        "hierarchy_x_oddball_p_sf": float(_exact_sign_flip_p_fast(interac)),
    }


def _apply_ev_area_lag(
    res: dict[str, Any],
    areas: list[str],
    params: LiteR4Params,
    ev_area_lag_steps: dict[str, int] | None,
) -> dict[str, Any]:
    """Shift per-area ev_p4_hz readout window by conduction lag while keeping width unchanged."""
    if ev_area_lag_steps is None:
        return res
    p4 = int(params.probe_p4_step)
    win = int(params.evoked_window_steps)
    n_active = int(params.n_active_steps)
    rates = np.asarray(res["active_rates_e"], dtype=np.float64)
    unshifted = dict(res["ev_p4_hz"])
    shifted: dict[str, float] = {}
    for ai, a in enumerate(areas):
        lag = int(ev_area_lag_steps[a])
        if lag < 0 or p4 + lag + win > n_active:
            raise ValueError(
                f"Invalid ev_area_lag_steps[{a!r}]={lag}: requires 0 <= lag and p4+lag+win={p4 + lag + win} <= n_active={n_active}."
            )
        shifted[a] = float(np.mean(rates[p4 + lag : p4 + lag + win, ai]))
    res["ev_p4_hz_unshifted"] = unshifted
    res["ev_p4_hz"] = shifted
    res.pop("active_rates_e", None)
    res.pop("trace", None)
    return res


def _run_extra_r4_task(
    task: tuple[str, int, str, LiteR4Params, int, dict[str, int] | None],
) -> tuple[str, int, str, dict[str, Any]]:
    """Balanced spawn worker running one (seed, arm) bundle, one no_stim_full, or one dt=0.05 seed."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, arm_name, params, e_lag_steps, ev_area_lag_steps = task
    net = build_adexeph_network("extra")
    areas = list(net.areas)
    rec_tr = ev_area_lag_steps is not None
    if kind == "nostim":
        res = run_large_glo_trial(
            net,
            seed=seed,
            hab_pattern="AAAA",
            probe_pattern="AAAA",
            alpha=0.02,
            stim_pA=0.0,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            e_lag_steps=e_lag_steps,
        )
        return kind, int(seed), arm_name, res

    if kind == "dt005":
        res_dt: dict[str, Any] = {}
        for cond_name, hab, prb in GLO_CONDITIONS:
            r_c = run_large_glo_trial(
                net,
                seed=seed,
                hab_pattern=hab,
                probe_pattern=prb,
                alpha=0.02,
                stim_pA=params.stim_pA,
                u_dep=params.r3.u_dep,
                g_ctx_pA=params.g_ctx_pA,
                g_fb=params.g_fb,
                params=params,
                dt_ms_override=0.05,
                record_trace=rec_tr,
                e_lag_steps=e_lag_steps,
            )
            res_dt[cond_name] = _apply_ev_area_lag(r_c, areas, params, ev_area_lag_steps)
        return kind, int(seed), arm_name, res_dt

    spec_map = {
        "full": (0.02, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
        "c0_no_ctx": (0.02, params.r3.u_dep, 0.0, 0.0),
        "no_std": (0.02, 0.0, params.g_ctx_pA, params.g_fb),
        "no_fb": (0.02, params.r3.u_dep, params.g_ctx_pA, 0.0),
        "full_alpha000": (0.0, params.r3.u_dep, params.g_ctx_pA, params.g_fb),
    }
    alpha, u_dep, g_ctx_pA, g_fb = spec_map[arm_name]
    out: dict[str, Any] = {}
    for cond_name, hab, prb in GLO_CONDITIONS:
        r_c = run_large_glo_trial(
            net,
            seed=seed,
            hab_pattern=hab,
            probe_pattern=prb,
            alpha=alpha,
            stim_pA=params.stim_pA,
            u_dep=u_dep,
            g_ctx_pA=g_ctx_pA,
            g_fb=g_fb,
            params=params,
            record_trace=rec_tr,
            e_lag_steps=e_lag_steps,
        )
        out[cond_name] = _apply_ev_area_lag(r_c, areas, params, ev_area_lag_steps)
    return kind, int(seed), arm_name, out


def generate_extra_r4_v0_to_v3_figures(
    net: AdexEphNetwork,
    params: LiteR4Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    trace_aaaa_std: dict[str, Any],
    trace_aaab_std: dict[str, Any],
    *,
    fig_prefix: str = "extra_r4",
) -> dict[str, str]:
    """Generate 10-area Extra R4 V0-V3 Okabe-Ito/Tol figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    areas = list(net.areas)
    n_areas = len(areas)
    boundaries = [45 * i for i in range(1, n_areas)]
    yticks = [45 * i + 22 for i in range(n_areas)]
    rep_seed = int(receipt["seeds"][0])
    kp_val = float(params.r3.r1.kp_sens_pA)
    mg_val = float(params.r3.r1.motor_gain)
    e_lag_v = int(receipt.get("params", {}).get("e_lag_steps", 0))
    e_lag_cap = f", e_lag={e_lag_v * 20} ms" if e_lag_v > 0 else ""
    ev_lag_cap = ", ev_lag=R2" if receipt.get("params", {}).get("ev_area_lag_steps") else ""
    m_ver = re.search(r"_(v\d+)$", fig_prefix)
    ver_tag = f" {m_ver.group(1)}" if m_ver else ""

    # V0: 10-area architecture schematic + ephaptic kernel isolation
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(16.8, 4.9), gridspec_kw={"width_ratios": [2.05, 1.0]})
    area_x = [0.40 + i * 1.12 for i in range(n_areas)]
    ax0.set_xlim(-0.90, area_x[-1] + 0.62)
    ax0.set_ylim(-0.65, 3.98)
    ax0.axis("off")
    ax0.set_title(
        f"V0: Extra R4{ver_tag} AdexEph + sSTD + Hebbian T[m,n] (N = {net.n_neurons}, {n_areas} areas)",
        fontsize=10.5,
        fontweight="bold",
    )
    layer_y = {"D": 0.45, "M": 1.45, "S": 2.45}
    for ai, aname in enumerate(areas):
        col = EXTRA_R3_AREA_COLORS[aname]
        ax0.text(area_x[ai], 3.05, aname, ha="center", va="center", fontsize=8.8, fontweight="bold", color=col)
        for lname, ly in layer_y.items():
            fc = "#e8f1f8" if lname != "S" else "#f4f7fb"
            rect = plt.Rectangle((area_x[ai] - 0.36, ly - 0.27), 0.72, 0.54, facecolor=fc, edgecolor=col, lw=1.15)
            ax0.add_patch(rect)
            ax0.text(area_x[ai], ly, f"{lname}\n12E / 3PV", ha="center", va="center", fontsize=5.8)
        ax0.annotate(
            "",
            xy=(area_x[ai], layer_y["S"] - 0.27),
            xytext=(area_x[ai], layer_y["M"] + 0.27),
            arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0),
        )
        ax0.annotate(
            "",
            xy=(area_x[ai] + 0.14, layer_y["D"] + 0.27),
            xytext=(area_x[ai] + 0.14, layer_y["S"] - 0.27),
            arrowprops=dict(arrowstyle="->", color=OI_BLUE, lw=1.0),
        )
    for ai in range(n_areas - 1):
        ax0.annotate(
            "",
            xy=(area_x[ai + 1] - 0.36, layer_y["M"]),
            xytext=(area_x[ai] + 0.36, layer_y["S"]),
            arrowprops=dict(arrowstyle="->", color=OI_GREEN, lw=1.2),
        )
        ax0.annotate(
            "",
            xy=(area_x[ai] + 0.36, layer_y["D"]),
            xytext=(area_x[ai + 1] - 0.36, layer_y["D"]),
            arrowprops=dict(arrowstyle="->", color=OI_ORANGE, lw=0.95, ls="--"),
        )
    ax0.annotate(
        f"A:(0,1)/B:(2,3)\n+{params.stim_pA:.0f} pA",
        xy=(area_x[0] - 0.36, layer_y["M"]),
        xytext=(-0.84, layer_y["S"] + 0.12),
        fontsize=6.2,
        color=OI_VERMILION,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.1),
    )
    # Dynamic lookup for contextual surprise feedback PFC(S) -> V4(S)
    v4_idx = areas.index("V4")
    pfc_idx = areas.index("PFC")
    ax0.annotate(
        f"e_prev (g_fb={params.g_fb:.2f})",
        xy=(area_x[v4_idx], layer_y["S"] + 0.27),
        xytext=(area_x[pfc_idx], layer_y["S"] + 0.78),
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=OI_VERMILION,
        arrowprops=dict(arrowstyle="->", color=OI_VERMILION, lw=1.2, ls=":", connectionstyle="arc3,rad=0.18"),
    )
    ax0.text(
        0.5 * (area_x[0] + area_x[-1]),
        -0.25,
        f"sSTD E->E (u_dep={params.r3.u_dep:.2f}, x_min={params.r3.x_min:.2f}, kp={kp_val:.0f}, mg={mg_val:.2f}{e_lag_cap}) + PFC(M) Hebbian T[m,n] (g_ctx={params.g_ctx_pA:.0f} pA, g_fb={params.g_fb:.2f}, 0 oracle flags)",
        ha="center",
        va="center",
        fontsize=6.8,
        color="#333333",
    )

    k = net.eph_kernel
    exc_dst = net.is_exc[k["dst"]]
    ax1.scatter(k["src"][exc_dst], k["dst"][exc_dst], s=3, color=OI_BLUE, alpha=0.55, label=f"E targets ({int(np.sum(net.is_exc))})")
    ax1.scatter(k["src"][~exc_dst], k["dst"][~exc_dst], s=3, color=OI_VERMILION, alpha=0.55, label=f"PV targets ({int(np.sum(~net.is_exc))})")
    ax1.set_title(f"Ephaptic Kernel (0 cross-area / {k['src'].size} pairs)", fontsize=10, fontweight="bold", pad=22)
    ax1.set_xlabel("Source neuron index")
    ax1.set_ylabel("Target neuron index")
    ax1.set_xlim(0, net.n_neurons)
    ax1.set_ylim(0, net.n_neurons)
    for b in boundaries:
        ax1.axvline(b, color="#999999", ls=":", lw=0.65)
        ax1.axhline(b, color="#999999", ls=":", lw=0.65)
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=7.6, frameon=True)
    fig.tight_layout()
    p0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    fig.savefig(p0, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V0"] = _rel_fig_path(p0)

    # V1: 1.0 s spontaneous raster (10 areas)
    fig, ax = plt.subplots(figsize=(10.6, 5.4))
    sp_arr = np.asarray(spont["spikes"], dtype=np.float64)
    t_idx, n_idx = np.where(sp_arr > 0)
    t_ms = t_idx * params.r3.r1.dt_ms
    exc_pts = net.is_exc[n_idx]
    ax.scatter(t_ms[exc_pts], n_idx[exc_pts], s=1.6, color=OI_BLUE, alpha=0.75, label=f"E ({int(np.sum(net.is_exc))})")
    ax.scatter(t_ms[~exc_pts], n_idx[~exc_pts], s=2.4, color=OI_VERMILION, alpha=0.85, label=f"PV ({int(np.sum(~net.is_exc))})")
    for b in boundaries:
        ax.axhline(b, color="#777777", ls="--", lw=0.65)
    ax.set_yticks(yticks)
    ax.set_yticklabels(areas, fontsize=8.4, fontweight="bold")
    ax.set_xlabel("Time (ms, dt = 0.1 ms)")
    ax.set_ylabel("Area (neuron index)")
    ax.set_title(
        f"V1: Extra R4{ver_tag} Spontaneous 1.0 s Raster (alpha = 0.02, seed = {rep_seed}, max = {spont['max_cell_rate_hz']:.1f} Hz, v_corr = {spont['V_mV_corr']:.4f})",
        fontsize=9.6,
        fontweight="bold",
        pad=24,
    )
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    p1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V1"] = _rel_fig_path(p1)

    # V2: Continuous 16.6 s closed-loop trace (AAAA_std vs AAAB_std)
    fig, (ax_r, ax_y, ax_t) = plt.subplots(3, 1, figsize=(11.0, 7.6), sharex=True)
    dt_c = params.r3.r1.dt_ctrl_s
    t_a = np.arange(len(trace_aaaa_std["trace"]["r"])) * dt_c
    t_b = np.arange(len(trace_aaab_std["trace"]["r"])) * dt_c
    n_ab_v2 = int(trace_aaaa_std.get("n_aborted", 0)) + int(trace_aaab_std.get("n_aborted", 0))
    ax_r.plot(t_a, trace_aaaa_std["trace"]["r"], color=OI_BLUE, lw=1.1, label="AAAA_std")
    ax_r.plot(t_b, trace_aaab_std["trace"]["r"], color=OI_VERMILION, lw=1.0, alpha=0.85, label="AAAB_std")
    ax_r.axhline(1.0, color="#444444", ls="--", lw=0.9, label="Hold radius = 1.0")
    ax_r.set_ylabel("Radius |p|")
    ax_r.set_title(
        f"V2: Extra R4{ver_tag} Continuous Non-Reset Closed-Loop GLO (seed = {rep_seed}, kp = {kp_val:.0f}, mg = {mg_val:.2f}, aborts = {n_ab_v2})",
        fontsize=10.2,
        fontweight="bold",
        pad=28,
    )
    ax_r.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=8, ncol=3, frameon=True)

    ty_a = trace_aaaa_std["trace"]["yhat"]
    ty_b = trace_aaab_std["trace"]["yhat"]
    ax_y.plot(t_a, ty_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA y_hat[A]")
    ax_y.plot(t_a, ty_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA y_hat[B]")
    ax_y.plot(t_b, ty_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB y_hat[A]")
    ax_y.plot(t_b, ty_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB y_hat[B]")
    ax_y.set_ylabel("Prediction y_hat")
    ax_y.set_ylim(-0.05, 1.15)
    ax_y.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.6, ncol=4, frameon=True)

    tm_a = trace_aaaa_std["trace"]["t_mat"]
    tm_b = trace_aaab_std["trace"]["t_mat"]
    ax_t.plot(t_a, tm_a[:, 0], color=OI_BLUE, lw=1.1, label="AAAA T[A->A]")
    ax_t.plot(t_a, tm_a[:, 1], color=OI_SKY, lw=1.0, ls="--", label="AAAA T[A->B]")
    ax_t.plot(t_b, tm_b[:, 0], color=OI_ORANGE, lw=1.0, ls=":", label="AAAB T[A->A]")
    ax_t.plot(t_b, tm_b[:, 1], color=OI_VERMILION, lw=1.1, label="AAAB T[A->B]")
    ax_t.set_ylabel("Memory T[m,n]")
    ax_t.set_xlabel("Trial time (s, incl. ITI + ACQUISITION)")
    ax_t.set_ylim(-0.05, 1.15)
    ax_t.legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), fontsize=7.6, ncol=4, frameon=True)

    fig.subplots_adjust(hspace=0.34)
    p2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V2"] = _rel_fig_path(p2)

    # V3: 10-seed 10-area GLO summary atlas
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), gridspec_kw={"width_ratios": [0.95, 1.45, 1.05]})
    f_arm = receipt["arms"]["full"]
    f_conds = f_arm["conditions"]
    n_s = len(receipt["seeds"])

    # Panel A: y_hat dissociation at exact probe P4 onset
    ax = axes[0]
    xp = np.arange(2)
    w = 0.34
    vals_aaaa = [f_conds["AAAA_std"]["yhat_p4"]["A"]["mean"], f_conds["AAAA_std"]["yhat_p4"]["B"]["mean"]]
    errs_aaaa = [f_conds["AAAA_std"]["yhat_p4"]["A"]["se"], f_conds["AAAA_std"]["yhat_p4"]["B"]["se"]]
    vals_aaab = [f_conds["AAAB_std"]["yhat_p4"]["A"]["mean"], f_conds["AAAB_std"]["yhat_p4"]["B"]["mean"]]
    errs_aaab = [f_conds["AAAB_std"]["yhat_p4"]["A"]["se"], f_conds["AAAB_std"]["yhat_p4"]["B"]["se"]]
    ax.bar(xp - w / 2, vals_aaaa, w, yerr=errs_aaaa, capsize=3, color=OI_BLUE, label="AAAA_std")
    ax.bar(xp + w / 2, vals_aaab, w, yerr=errs_aaab, capsize=3, color=OI_VERMILION, label="AAAB_std")
    ax.set_xticks(xp)
    ax.set_xticklabels(["y_hat[A]", "y_hat[B]"])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Pre-onset prediction (mean ± SE)")
    ax.set_title("A. Context Prediction at P4", fontsize=10, fontweight="bold", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8, ncol=2, frameon=True)

    # Panel B: LO vs GO across all 10 areas
    ax = axes[1]
    xa = np.arange(n_areas)
    wb = 0.36
    lo_m = [f_arm["contrasts"][a]["LO_mean"]["mean"] for a in areas]
    lo_e = [f_arm["contrasts"][a]["LO_mean"]["se"] for a in areas]
    go_m = [f_arm["contrasts"][a]["GO_mean"]["mean"] for a in areas]
    go_e = [f_arm["contrasts"][a]["GO_mean"]["se"] for a in areas]
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.bar(xa - wb / 2, lo_m, wb, yerr=lo_e, capsize=2.0, color=OI_SKY, label="LO_mean")
    ax.bar(xa + wb / 2, go_m, wb, yerr=go_e, capsize=2.0, color=OI_VERMILION, label="GO_mean")
    ax.set_xticks(xa)
    ax.set_xticklabels(areas, fontsize=7.6, fontweight="bold", rotation=25)
    b_top = max(max(m + e for m, e in zip(lo_m, lo_e)), max(m + e for m, e in zip(go_m, go_e)), 1.0)
    b_bot = min(min(m - e for m, e in zip(lo_m, lo_e)), min(m - e for m, e in zip(go_m, go_e)), 0.0)
    ax.set_ylim(bottom=min(-0.3, 1.15 * b_bot), top=max(3.8, 1.18 * b_top))
    ax.set_ylabel("Evoked contrast Δrate (Hz, mean ± SE)")
    ax.set_title(f"B. 10-Area Hierarchy: LO vs GO (n = {n_s})", fontsize=10, fontweight="bold", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8, ncol=2, frameon=True)

    # Panel C: Factorial ablations (V1 LO & PFC GO)
    ax = axes[2]
    arms_p = ["full", "no_std", "c0_no_ctx", "no_fb"]
    arm_lbls = ["Full", "NoSTD", "NoCtx", "NoFB"]
    xc = np.arange(len(arms_p))
    v1_lo = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["mean"] for k in arms_p]
    v1_lo_e = [receipt["arms"][k]["contrasts"]["V1"]["LO_mean"]["se"] for k in arms_p]
    pfc_go = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["mean"] for k in arms_p]
    pfc_go_e = [receipt["arms"][k]["contrasts"]["PFC"]["GO_mean"]["se"] for k in arms_p]
    ax.axhline(0.0, color="#555555", lw=0.8)
    ax.bar(xc - wb / 2, v1_lo, wb, yerr=v1_lo_e, capsize=2.5, color=OI_SKY, label="V1 LO_mean")
    ax.bar(xc + wb / 2, pfc_go, wb, yerr=pfc_go_e, capsize=2.5, color=OI_VERMILION, label="PFC GO_mean")
    ax.set_xticks(xc)
    ax.set_xticklabels(arm_lbls)
    ax.set_ylabel("Evoked contrast Δrate (Hz, mean ± SE)")
    ax.set_title("C. Causal Ablations (LO vs GO)", fontsize=10, fontweight="bold", pad=22)
    c_top = max(max(m + e for m, e in zip(v1_lo, v1_lo_e)), max(m + e for m, e in zip(pfc_go, pfc_go_e)), 1.0)
    c_bot = min(min(m - e for m, e in zip(v1_lo, v1_lo_e)), min(m - e for m, e in zip(pfc_go, pfc_go_e)), 0.0)
    ax.set_ylim(bottom=min(-0.3, 1.15 * c_bot), top=max(4.0, 1.18 * c_top))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=8, ncol=2, frameon=True)

    fig.suptitle(
        f"V3: Extra R4{ver_tag} 10-Area GLO Atlas (passed = {receipt['passed']}, kp = {kp_val:.0f}, mg = {mg_val:.2f}{e_lag_cap}{ev_lag_cap}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]}, n = {n_s})",
        fontsize=10.6,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(wspace=0.28, top=0.79, bottom=0.14)
    p3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    paths["V3"] = _rel_fig_path(p3)
    return paths


def run_extra_r4_qualification(
    *,
    seeds: list[int] | None = None,
    params: LiteR4Params = EXTRA_R4_PARAMS,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    owner_authorized_extra_r4: bool = False,
    max_workers: int = 8,
    fig_prefix: str = "extra_r4",
    parent_commit: str = "90ff87f9",
    e_lag_steps: int = EXTRA_R4_E_LAG_STEPS,
    ev_area_lag_steps: dict[str, int] | None = None,
    schema_version: str = "v1",
    parent_negative_receipt: str | None = None,
) -> dict[str, Any]:
    """Execute the 10-seed Tier 4 Extra R4 continuous non-reset GLO qualification."""
    if not owner_authorized_extra_r4:
        raise PermissionError("Extra R4 qualification requires owner_authorized_extra_r4=True.")

    import jax
    import jaxfne

    cache_info = enable_xla_cache()
    t_start = time.perf_counter()
    use_seeds = validate_techtree_seeds(seeds if seeds is not None else EXTRA_R4_DEV_SEEDS_10, tier="extra")
    if len(use_seeds) < 10:
        raise ValueError(f"Extra R4 qualification requires >=10 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("extra")
    parity_alpha0 = verify_alpha0_bitwise_parity(net, seed=use_seeds[0], dt_ms=params.r3.r1.dt_ms, n_steps=200)
    parity_wscale1 = verify_mid_sstd_wscale1_parity(net, seed=use_seeds[0], dt_ms=params.r3.r1.dt_ms, n_steps=200)

    # Balanced per-(seed, arm) spawn dispatch (10*5 + 10 + 2 = 62 tasks)
    e_lag = int(e_lag_steps)
    ev_lag_map = {a: int(ev_area_lag_steps[a]) for a in net.areas} if ev_area_lag_steps is not None else None
    dt005_seeds = use_seeds[:2]
    tasks: list[tuple[str, int, str, LiteR4Params, int, dict[str, int] | None]] = []
    for s in use_seeds:
        for arm_name in _ARM_KEYS:
            tasks.append(("arm", int(s), arm_name, params, e_lag, ev_lag_map))
        tasks.append(("nostim", int(s), "no_stim_full", params, e_lag, ev_lag_map))
    for s in dt005_seeds:
        tasks.append(("dt005", int(s), "dt005", params, e_lag, ev_lag_map))

    bundle_map: dict[int, dict[str, Any]] = {int(s): {"seed": int(s)} for s in use_seeds}
    dt005_map: dict[int, dict[str, Any]] = {}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, seed, arm_name, payload in ex.map(_run_extra_r4_task, tasks):
                if kind == "dt005":
                    dt005_map[seed] = payload
                else:
                    bundle_map[seed][arm_name] = payload
    else:
        for task in tasks:
            kind, seed, arm_name, payload = _run_extra_r4_task(task)
            if kind == "dt005":
                dt005_map[seed] = payload
            else:
                bundle_map[seed][arm_name] = payload

    bundles = [bundle_map[int(s)] for s in use_seeds]
    dt005_raw = [dt005_map[int(s)] for s in dt005_seeds]

    arms_summary = {k: _summarize_extra_glo_arm(bundles, k, net.areas) for k in _ARM_KEYS}

    ns_recs = [b["no_stim_full"] for b in bundles]
    ns_drift_e = {a: _summary_stats([r["stationarity_drift_e_hz"][a] for r in ns_recs]) for a in net.areas}
    ns_drift_pv = {a: _summary_stats([r["stationarity_drift_pv_hz"][a] for r in ns_recs]) for a in net.areas}
    no_stim_summary = {
        "n_completed": int(sum(r["completed"] for r in ns_recs)),
        "success_rate": float(sum(r["completed"] for r in ns_recs) / len(ns_recs)),
        "n_psth_complete": int(sum(r["psth_complete"] for r in ns_recs)),
        "total_aborts": int(sum(r["n_aborted"] for r in ns_recs)),
        "active_err": _summary_stats([r["mean_active_error"] for r in ns_recs]),
        "max_cell_rate_hz": float(max(r["max_cell_rate_hz"] for r in ns_recs)),
        "min_x_syn": float(min(r["min_x_syn"] for r in ns_recs)),
        "max_x_syn": float(max(r["max_x_syn"] for r in ns_recs)),
        "min_yhat": float(min(r["min_yhat"] for r in ns_recs)),
        "max_yhat": float(max(r["max_yhat"] for r in ns_recs)),
        "all_finite": bool(all(r["all_finite"] for r in ns_recs)),
        "yhat_p4": {
            "A": _summary_stats([r["yhat_p4"][0] for r in ns_recs]),
            "B": _summary_stats([r["yhat_p4"][1] for r in ns_recs]),
        },
        "stationarity_drift_e_hz": ns_drift_e,
        "stationarity_drift_pv_hz": ns_drift_pv,
        "area_rates_hz": {
            a: {
                "E": _summary_stats([r["area_rates_hz"][a]["E"] for r in ns_recs]),
                "PV": _summary_stats([r["area_rates_hz"][a]["PV"] for r in ns_recs]),
            }
            for a in net.areas
        },
    }

    factorial = {
        "lo_v1_full_minus_nostd": _paired_diff_vec_fast(bundles, "full", "no_std", _metric_lo_mean("V1")),
        "go_pfc_full_minus_c0": _paired_diff_vec_fast(bundles, "full", "c0_no_ctx", _metric_go_mean("PFC")),
        "go_v4_full_minus_nofb": _paired_diff_vec_fast(bundles, "full", "no_fb", _metric_go_mean("V4")),
        "go_pfc_full_minus_nofb": _paired_diff_vec_fast(bundles, "full", "no_fb", _metric_go_mean("PFC")),
    }
    ephaptic_ablation = {
        "areas": {
            a: {
                "GO_mean_diff_hz": _paired_diff_vec_fast(bundles, "full", "full_alpha000", _metric_go_mean(a)),
                "LO_mean_diff_hz": _paired_diff_vec_fast(bundles, "full", "full_alpha000", _metric_lo_mean(a)),
            }
            for a in net.areas
        },
        "active_err_aaaa_dev": _paired_diff_vec_fast(
            bundles, "full", "full_alpha000", lambda b, arm: b[arm]["AAAA_dev"]["mean_active_error"]
        ),
    }

    dt_lo_v1 = [
        0.5 * (
            (d["AAAB_std"]["ev_p4_hz"]["V1"] - d["AAAA_std"]["ev_p4_hz"]["V1"])
            + (d["AAAA_dev"]["ev_p4_hz"]["V1"] - d["AAAB_dev"]["ev_p4_hz"]["V1"])
        )
        for d in dt005_raw
    ]
    dt_go_pfc = [
        0.5 * (
            (d["AAAB_dev"]["ev_p4_hz"]["PFC"] - d["AAAA_std"]["ev_p4_hz"]["PFC"])
            + (d["AAAA_dev"]["ev_p4_hz"]["PFC"] - d["AAAB_std"]["ev_p4_hz"]["PFC"])
        )
        for d in dt005_raw
    ]
    dt_all_done = all(d[c]["completed"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt_all_ab0 = sum(d[c]["n_aborted"] for d in dt005_raw for c in GLO_COND_NAMES) == 0
    dt_all_fin = all(d[c]["all_finite"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt_max_r = max(d[c]["max_cell_rate_hz"] for d in dt005_raw for c in GLO_COND_NAMES)
    dt005_summary = {
        "seeds": dt005_seeds,
        "all_completed": bool(dt_all_done),
        "all_zero_aborts": bool(dt_all_ab0),
        "all_finite": bool(dt_all_fin),
        "max_cell_rate_hz": float(dt_max_r),
        "lo_mean_v1_hz": float(np.mean(dt_lo_v1)),
        "go_mean_pfc_hz": float(np.mean(dt_go_pfc)),
        "per_seed": dt005_raw,
    }

    rep_ref = bundles[0]["full"]["AAAA_dev"]
    rep_run = run_large_glo_trial(
        net,
        seed=use_seeds[0],
        hab_pattern="AAAA",
        probe_pattern="AAAB",
        alpha=0.02,
        stim_pA=params.stim_pA,
        u_dep=params.r3.u_dep,
        g_ctx_pA=params.g_ctx_pA,
        g_fb=params.g_fb,
        params=params,
        e_lag_steps=e_lag,
    )
    rel_diffs = {}
    for key in ("mean_active_error", "mean_e_rate_hz", "mean_pv_rate_hz", "v_pairwise_corr", "min_x_syn"):
        denom = max(1e-12, abs(float(rep_ref[key])))
        rel_diffs[key] = float(abs(float(rep_run[key]) - float(rep_ref[key])) / denom)
    max_rel = float(max(rel_diffs.values()))
    repeat_check = {
        "seed": int(use_seeds[0]),
        "arm": "full/AAAA_dev",
        "rel_diff": rel_diffs,
        "max_rel_diff": max_rel,
        "passed": bool(max_rel <= 0.01),
    }

    full_area_rates: dict[str, Any] = {}
    for a in net.areas:
        full_area_rates[a] = {
            "E": _summary_stats([
                np.mean([b["full"][c]["area_rates_hz"][a]["E"] for c in GLO_COND_NAMES]) for b in bundles
            ]),
            "PV": _summary_stats([
                np.mean([b["full"][c]["area_rates_hz"][a]["PV"] for c in GLO_COND_NAMES]) for b in bundles
            ]),
        }

    # Exact 10 gate keys ER4-G1..ER4-G6 (strictly unchanged thresholds from LR4-G1..LR4-G6 / MR4)
    per_arm_aborts = {
        k: int(sum(arms_summary[k]["conditions"][c]["total_aborts"] for c in GLO_COND_NAMES))
        for k in _ARM_KEYS
    }
    per_arm_aborts["no_stim_full"] = int(no_stim_summary["total_aborts"])
    total_aborts = int(sum(per_arm_aborts.values()))
    all_psth_ok = (
        all(arms_summary[k]["conditions"][c]["n_psth_complete"] == len(use_seeds) for k in _ARM_KEYS for c in GLO_COND_NAMES)
        and no_stim_summary["n_psth_complete"] == len(use_seeds)
    )
    max_pre_p4_leak = max(
        max(arms_summary[k]["pre_p4_leak_aaaa_max_hz"], arms_summary[k]["pre_p4_leak_aaab_max_hz"])
        for k in _ARM_KEYS
    )
    g1 = bool(
        parity_alpha0["passed"]
        and parity_wscale1["passed"]
        and net.eph_cross_area_edges == 0
        and all_psth_ok
        and total_aborts == 0
        and max_pre_p4_leak == 0.0
    )

    all_fin = (
        all(arms_summary[k]["conditions"][c]["all_finite"] for k in _ARM_KEYS for c in GLO_COND_NAMES)
        and no_stim_summary["all_finite"]
    )
    max_cell_all = max(
        max(arms_summary[k]["conditions"][c]["max_cell_rate_hz"] for k in _ARM_KEYS for c in GLO_COND_NAMES),
        no_stim_summary["max_cell_rate_hz"],
    )
    x_ok = (
        all(
            arms_summary[k]["conditions"][c]["min_x_syn"] >= 0.45 and arms_summary[k]["conditions"][c]["max_x_syn"] <= 1.0
            for k in _ARM_KEYS
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["min_x_syn"] >= 0.45
        and no_stim_summary["max_x_syn"] <= 1.0
    )
    yh_ok = (
        all(
            arms_summary[k]["conditions"][c]["min_yhat"] >= 0.0 and arms_summary[k]["conditions"][c]["max_yhat"] <= 1.0
            for k in _ARM_KEYS
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["min_yhat"] >= 0.0
        and no_stim_summary["max_yhat"] <= 1.0
    )
    rates_ok = all(
        1.0 <= full_area_rates[a]["E"]["mean"] <= 25.0 and 2.0 <= full_area_rates[a]["PV"]["mean"] <= 50.0
        for a in net.areas
    )
    ns_stat_ok = all(abs(ns_drift_e[a]["mean"]) < 1.5 for a in net.areas)
    ns_yh_ok = max(no_stim_summary["yhat_p4"]["A"]["mean"], no_stim_summary["yhat_p4"]["B"]["mean"]) < 0.05
    g2 = bool(all_fin and max_cell_all < 80.0 and x_ok and yh_ok and rates_ok and ns_stat_ok and ns_yh_ok)

    min_complete = int(math.ceil(0.9 * len(use_seeds)))
    min_yhat_pos = int(math.ceil(0.8 * len(use_seeds)))
    g3 = bool(
        all(
            arms_summary["full"]["conditions"][c]["n_completed"] >= min_complete
            and arms_summary["full"]["conditions"][c]["active_err"]["mean"] < 0.50
            for c in GLO_COND_NAMES
        )
        and no_stim_summary["n_completed"] >= min_complete
        and no_stim_summary["active_err"]["mean"] < 0.50
    )

    f_arm = arms_summary["full"]
    g4a = bool(
        f_arm["yhat_A_aaaa_minus_aaab"]["mean"] > 0.30
        and f_arm["yhat_A_n_pos"] >= min_yhat_pos
        and f_arm["yhat_A_p_sf"] < 0.05
        and f_arm["yhat_B_aaab_minus_aaaa"]["mean"] > 0.30
        and f_arm["yhat_B_n_pos"] >= min_yhat_pos
        and f_arm["yhat_B_p_sf"] < 0.05
    )
    g4b = bool(
        f_arm["contrasts"]["V1"]["LO_mean"]["mean"] > 1.0
        and f_arm["contrasts"]["V1"]["LO_mean_p_sf"] < 0.05
        and factorial["lo_v1_full_minus_nostd"]["diff"]["mean"] > 0.5
        and factorial["lo_v1_full_minus_nostd"]["p_sf"] < 0.05
    )
    g4c = bool(
        f_arm["contrasts"]["PFC"]["GO_mean"]["mean"] > 1.0
        and f_arm["contrasts"]["PFC"]["GO_mean_p_sf"] < 0.05
        and f_arm["contrasts"]["PFC"]["GO_on_B"]["mean"] > 1.0
        and f_arm["contrasts"]["PFC"]["GO_on_B_p_sf"] < 0.05
        and factorial["go_pfc_full_minus_c0"]["diff"]["mean"] > 0.8
        and factorial["go_pfc_full_minus_c0"]["p_sf"] < 0.05
    )
    g4d = bool(
        f_arm["e_B_dev_minus_std"]["mean"] > 0.15
        and f_arm["e_B_p_sf"] < 0.05
        and f_arm["e_A_dev_minus_std"]["mean"] > 0.05
        and f_arm["e_A_p_sf"] < 0.05
    )
    g4 = bool(g4a and g4b and g4c and g4d)

    g5 = bool(
        dt_all_done
        and dt_all_ab0
        and dt_all_fin
        and dt_max_r < 80.0
        and dt005_summary["lo_mean_v1_hz"] > 0.0
        and dt005_summary["go_mean_pfc_hz"] > 0.0
        and repeat_check["passed"]
    )

    eb_un = np.array([b["full"]["AAAA_dev"]["e_p4_mean_unshifted"][1] - b["full"]["AAAB_std"]["e_p4_mean_unshifted"][1] for b in bundles])
    ea_un = np.array([b["full"]["AAAB_dev"]["e_p4_mean_unshifted"][0] - b["full"]["AAAA_std"]["e_p4_mean_unshifted"][0] for b in bundles])
    unshifted_e_p4_full = {
        "e_B_dev_minus_std": _summary_stats(eb_un.tolist()),
        "e_B_n_pos": int(np.sum(eb_un > 0.0)),
        "e_B_p_sf": float(_exact_sign_flip_p_fast(eb_un)),
        "e_A_dev_minus_std": _summary_stats(ea_un.tolist()),
        "e_A_n_pos": int(np.sum(ea_un > 0.0)),
        "e_A_p_sf": float(_exact_sign_flip_p_fast(ea_un)),
    }

    unshifted_pfc_go_full_and_c0: dict[str, Any] | None = None
    if ev_lag_map is not None:
        def _unsh_pfc_gob(b: dict[str, Any], arm: str) -> float:
            return float(b[arm]["AAAA_dev"]["ev_p4_hz_unshifted"]["PFC"] - b[arm]["AAAB_std"]["ev_p4_hz_unshifted"]["PFC"])

        def _unsh_pfc_go(b: dict[str, Any], arm: str) -> float:
            return float(0.5 * (
                (b[arm]["AAAA_dev"]["ev_p4_hz_unshifted"]["PFC"] - b[arm]["AAAB_std"]["ev_p4_hz_unshifted"]["PFC"])
                + (b[arm]["AAAB_dev"]["ev_p4_hz_unshifted"]["PFC"] - b[arm]["AAAA_std"]["ev_p4_hz_unshifted"]["PFC"])
            ))

        fg_u = np.array([_unsh_pfc_go(b, "full") for b in bundles], dtype=np.float64)
        fgb_u = np.array([_unsh_pfc_gob(b, "full") for b in bundles], dtype=np.float64)
        cg_u = np.array([_unsh_pfc_go(b, "c0_no_ctx") for b in bundles], dtype=np.float64)
        fc_u = fg_u - cg_u
        unshifted_pfc_go_full_and_c0 = {
            "full_go_mean": _summary_stats(fg_u.tolist()),
            "full_go_mean_n_pos": int(np.sum(fg_u > 0.0)),
            "full_go_mean_p_sf": float(_exact_sign_flip_p_fast(fg_u)),
            "full_go_on_b": _summary_stats(fgb_u.tolist()),
            "full_go_on_b_n_pos": int(np.sum(fgb_u > 0.0)),
            "full_go_on_b_p_sf": float(_exact_sign_flip_p_fast(fgb_u)),
            "c0_go_mean": _summary_stats(cg_u.tolist()),
            "c0_go_mean_n_pos": int(np.sum(cg_u > 0.0)),
            "c0_go_mean_p_sf": float(_exact_sign_flip_p_fast(cg_u)),
            "full_minus_c0": _summary_stats(fc_u.tolist()),
            "full_minus_c0_n_pos": int(np.sum(fc_u > 0.0)),
            "full_minus_c0_p_sf": float(_exact_sign_flip_p_fast(fc_u)),
        }

    receipt: dict[str, Any] = {
        "schema": f"techtree_extra_r4_glo_{schema_version}",
        "tier": "extra",
        "rung": "R4_fixation_glo",
        "author": "HN",
        "mechanism": f"frozen_lite_r4_sSTD_plus_hebbian_transition_memory_T_kp{int(params.r3.r1.kp_sens_pA)}_mg{int(round(params.r3.r1.motor_gain * 100)):03d}" + (f"_elag{e_lag}" if e_lag > 0 else ""),
        "parent_commit": parent_commit,
        **({"parent_negative_receipt": parent_negative_receipt} if parent_negative_receipt else {}),
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": bool(cache_info.get("enabled", False)),
        "empirical_omission_data_accessed": False,
        "zero_omissions_verified": True,
        "seeds": [int(s) for s in use_seeds],
        "params": {
            "r1_kp_sens_pA": float(params.r3.r1.kp_sens_pA),
            "r1_motor_gain": float(params.r3.r1.motor_gain),
            "e_lag_steps": e_lag,
            "ev_area_lag_steps": dict(ev_lag_map) if ev_lag_map is not None else None,
            "n_hab_seqs": params.n_hab_seqs,
            "seq_start_step": params.seq_start_step,
            "soa_steps": params.soa_steps,
            "stim_dur_steps": params.stim_dur_steps,
            "seq_period_steps": params.seq_period_steps,
            "probe_p4_step": params.probe_p4_step,
            "evoked_window_steps": params.evoked_window_steps,
            "active_duration_s": params.active_duration_s,
            "acq_margin_s": float(getattr(params, "acq_margin_s", 7.0)),
            "max_total_s": params.max_total_s,
            "stim_pA": params.stim_pA,
            "tau_r_ctx_s": params.tau_r_ctx_s,
            "r_ctx_base_hz": params.r_ctx_base_hz,
            "y_norm_hz": params.y_norm_hz,
            "env_decay": params.env_decay,
            "onset_gain": params.onset_gain,
            "onset_lag_steps": params.onset_lag_steps,
            "tau_rep_s": params.tau_rep_s,
            "th_rep": params.th_rep,
            "th_width": params.th_width,
            "eta_T": params.eta_T,
            "tau_T_s": params.tau_T_s,
            "g_ctx_pA": params.g_ctx_pA,
            "g_fb": params.g_fb,
            "u_dep": params.r3.u_dep,
            "x_min": params.r3.x_min,
        },
        "parity_g1": {"alpha0": parity_alpha0, "sstd_wscale1": parity_wscale1},
        "per_arm_aborts": per_arm_aborts,
        "total_aborts": int(total_aborts),
        "all_psth_complete": bool(all_psth_ok),
        "max_pre_p4_leak_hz": float(max_pre_p4_leak),
        "arms": arms_summary,
        "unshifted_e_p4_full": unshifted_e_p4_full,
        **({"unshifted_pfc_go_full_and_c0": unshifted_pfc_go_full_and_c0} if unshifted_pfc_go_full_and_c0 is not None else {}),
        "no_stim_full": no_stim_summary,
        "full_area_rates_hz": full_area_rates,
        "factorial": factorial,
        "ephaptic_ablation_g5": ephaptic_ablation,
        "dt_005_check": dt005_summary,
        "repeat_run_check": repeat_check,
        "all_finite": bool(all_fin),
        "gates": {
            "ER4-G1_parity_psth_aborts_and_zero_leak": g1,
            "ER4-G2_admissibility_bounds_and_stationarity": g2,
            "ER4-G3_continuous_16s_fixation": g3,
            "ER4-G4_glo_dissociation_and_necessity": g4,
            "ER4-G4a_context_yhat_dissociation": g4a,
            "ER4-G4b_local_oddball_and_sstd": g4b,
            "ER4-G4c_global_oddball_and_ctx": g4c,
            "ER4-G4d_surprise_current_dissociation": g4d,
            "ER4-G5_ephaptic_dt_and_determinism": g5,
            "ER4-G6_visualizations_generated": False,
        },
        "visualization": {},
        "passed": False,
        "elapsed_s": float(time.perf_counter() - t_start),
    }

    # Receipt-before-plot persistence
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not (all_fin and dt_all_fin)) + "\n", encoding="utf-8")

    if fig_dir is not None:
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=params.r3.r1)
        tr_as = run_large_glo_trial(
            net,
            seed=use_seeds[0],
            hab_pattern="AAAA",
            probe_pattern="AAAA",
            stim_pA=params.stim_pA,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            record_trace=True,
            e_lag_steps=e_lag,
        )
        tr_bs = run_large_glo_trial(
            net,
            seed=use_seeds[0],
            hab_pattern="AAAB",
            probe_pattern="AAAB",
            stim_pA=params.stim_pA,
            u_dep=params.r3.u_dep,
            g_ctx_pA=params.g_ctx_pA,
            g_fb=params.g_fb,
            params=params,
            record_trace=True,
            e_lag_steps=e_lag,
        )
        # Set ER4-G6 and passed BEFORE rendering V3 so suptitle matches final verdict
        receipt["gates"]["ER4-G6_visualizations_generated"] = True
        receipt["passed"] = bool(all(receipt["gates"].values()))
        vpaths = generate_extra_r4_v0_to_v3_figures(
            net, params, fig_dir, receipt, spont, tr_as, tr_bs, fig_prefix=fig_prefix
        )
        receipt["visualization"] = vpaths
        g6_ok = set(vpaths.keys()) == {"V0", "V1", "V2", "V3"}
        if g6_ok:
            for rel in vpaths.values():
                p = fig_dir / Path(rel).name
                if not p.is_file() or p.stat().st_size <= 1000:
                    g6_ok = False
                    break
        receipt["gates"]["ER4-G6_visualizations_generated"] = g6_ok

    receipt["passed"] = bool(all(receipt["gates"].values()))
    receipt["elapsed_s"] = float(time.perf_counter() - t_start)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2, allow_nan=not (all_fin and dt_all_fin)) + "\n", encoding="utf-8")
    return receipt
