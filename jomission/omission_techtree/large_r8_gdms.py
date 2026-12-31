"""Tier 3 Large (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) Rung 8: Graded DMS (EGM-GWM).

Additive module preserving Lite R1-R8, Mid R1-R8, and Large R1-R7 verbatim. Carries forward
zero-shot ``LARGE_R6_V4_BASE_PARAMS`` (``mg=0.32, kd=70.0``) and ``MID_R8_PARAMS``
(``GDMSParams()`` with ``g_wm_pA=25.0, g_choice_pA=160.0, dwell_steps=2, g_om_pA=0.0``) with
exact unchanged ``R8`` / ``MR8`` gates under ``LR8-G1..LR8-G6`` (+ ``all_finite_005``),
``jaxfne==0.5.20`` persistent XLA caching in main and spawn workers, balanced chunked spawn
dispatch, receipt-before-plot persistence, and improved 7-area ``V0-V3`` figures (above-axes
legends on both ``V1`` and ``V2`` Panel 0, ``95% CI`` error whiskers on ``V3`` Panel 3).

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    AdexEphNetwork,
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.large_r6_egm import (
    LARGE_R6_V4_BASE_PARAMS,
    _AREA_BOUNDARIES,
    _plot_large_v0_schematic,
)
from jomission.omission_techtree.large_r7_dms import _plot_large_r7_v1_spont
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    LiteR1Params,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import LiteR4Params, _rel_fig_path
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params, _pair_contrast
from jomission.omission_techtree.lite_r8_gdms import (
    GDMS_QUAL_COND_NAMES,
    GDMS_QUAL_CONDITIONS,
    GDMS_QUAL_DT005_COND_NAMES,
    GDMSParams,
    _mix_cd,
    _spearman_rank,
    run_adexeph_gdms_trial,
)
from jomission.omission_techtree.mid_r8_gdms import MID_R8_PARAMS

LARGE_R8_DEV_SEEDS_20: list[int] = list(range(16281, 16301))
LARGE_R8_DT005_SEEDS_6: list[int] = list(range(16281, 16287))
LARGE_R8_PARAMS: GDMSParams = MID_R8_PARAMS
LARGE_R8_BASE_PARAMS: LiteR6Params = LARGE_R6_V4_BASE_PARAMS


def _large_r8_task(
    task: tuple[str, int, tuple[str, ...], dict[str, Any], float, float],
) -> tuple[str, int, dict[str, dict[str, Any]]]:
    """Balanced spawn worker executing a chunk of GDMS conditions at dt=0.1 or dt=0.05 ms."""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    enable_xla_cache()

    kind, seed, cnames, p_dict, motor_gain, kd_sens_pA = task
    net = build_adexeph_network("large")
    gdms_p = GDMSParams(**p_dict)
    base_p = LiteR6Params(
        r4=LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(motor_gain=float(motor_gain), kd_sens_pA=float(kd_sens_pA))))
    )
    cmap = {c[0]: c for c in GDMS_QUAL_CONDITIONS}
    dt_override = 0.05 if kind == "dt005" else None

    out: dict[str, dict[str, Any]] = {}
    for cname in cnames:
        _, s_mix, t_mix, d_steps, dist_mix, dist_off, alpha, stim_on, wm_on, comp_on = cmap[cname]
        out[cname] = run_adexeph_gdms_trial(
            net,
            seed=seed,
            sample_mix=s_mix,
            test_mix=t_mix,
            delay_steps=d_steps,
            distractor_mix=dist_mix,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            gdms_params=gdms_p,
            base_params=base_p,
            dt_ms_override=dt_override,
        )
    return kind, int(seed), out


def _plot_large_r8_v2(
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    n_neurons: int = 315,
    label_prefix: str = "Large R8 v1 (EGM-GWM, g_wm=25 pA)",
) -> None:
    """7-area V2 closed-loop graded DMS raster with above-axes legend preventing PFC overlap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr1 = demo_100["trace"]
    sp = tr1["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr1["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.0), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in _AREA_BOUNDARIES:
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (mix)")
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(
        f"{label_prefix} V2: Graded C vs (1-lam)C+lamD (seed {int(seed)})",
        fontsize=10.0,
        fontweight="bold",
        pad=22,
    )
    axes[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8, frameon=True)

    axes[1].plot(t_s, tr1["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C]")
    axes[1].plot(
        t_s,
        demo_000["trace"]["dm_trace"] - demo_000["trace"]["dn_trace"],
        color=OI_GREEN,
        lw=0.9,
        label="d_M-d_NM (lam=0)",
    )
    axes[1].plot(
        t_s,
        tr1["dn_trace"] - tr1["dm_trace"],
        color=OI_VERMILION,
        lw=0.9,
        label="d_NM-d_M (lam=1)",
    )
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="upper left", fontsize=8, ncol=3)

    axes[2].plot(t_s, demo_000["trace"]["pos_trace"][:, 0], color=OI_GREEN, lw=1.1, label="p_x (lam=0.00 Match)")
    axes[2].plot(t_s, demo_050["trace"]["pos_trace"][:, 0], color=OI_SKY, lw=1.1, label="p_x (lam=0.50 Blend)")
    axes[2].plot(t_s, tr1["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (lam=1.00 Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="upper left", fontsize=8, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_large_r8_v3_atlas(
    receipt: dict[str, Any],
    out_path: Path,
    *,
    label_prefix: str = "Large R8 v1 (EGM-GWM, g_wm=25 pA)",
) -> None:
    """3-panel GDMS qualification atlas with 95% CI whiskers matching receipt on Panel 3."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lams = receipt["psychometric_lams"]
    d_diff = receipt["psychometric_d_diff"]
    dpx = receipt["psychometric_dpx"]
    s = receipt["summaries"]
    c = receipt["contrasts"]
    seeds = list(receipt["seeds"])

    def _ci_half(entry: dict[str, Any]) -> float:
        if "ci95_high" in entry:
            return float(entry["ci95_high"]) - float(entry["mean"])
        return 1.96 * float(entry.get("se", 0.0))

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1))

    ax0 = axes[0]
    ax0.plot(lams, d_diff, marker="o", color=OI_BLUE, lw=1.5, label=f"d_NM-d_M (rho={receipt['spearman_d_diff']:.2f})")
    ax0.axhline(0.0, color="0.5", ls="--", lw=0.7)
    ax0.set_xlabel("Mixture weight lam")
    ax0.set_ylabel("d_NM - d_M", color=OI_BLUE)
    ax0.set_title("Graded Psychometric Curve")
    ax0_r = ax0.twinx()
    ax0_r.plot(
        lams,
        dpx,
        marker="s",
        color=OI_ORANGE,
        lw=1.4,
        ls="--",
        label=f"delta_px (rho={receipt['spearman_dpx']:.2f})",
    )
    ax0_r.set_ylabel("delta_px", color=OI_ORANGE)
    ax0.legend(loc="upper left", fontsize=7.5)
    ax0_r.legend(loc="lower right", fontsize=7.5)

    lbl2 = ["AC_AC", "AC_C", "AC_BD"]
    vals2 = [float(s[k]["test_d_diff_mean"]) for k in lbl2]
    axes[1].bar(lbl2, vals2, color=[OI_GREEN, OI_SKY, OI_VERMILION])
    axes[1].axhline(0.0, color="0.3", lw=0.8)
    lo2 = min(0.0, min(vals2))
    hi2 = max(0.05, max(vals2))
    pad2 = 0.12 * (hi2 - lo2)
    axes[1].set_ylim(lo2 - pad2, hi2 + pad2)
    axes[1].set_ylabel("d_NM - d_M")
    axes[1].set_title(f"45-deg Blends (cos={s['AC_AC']['delay_cos_ret_mean']:.2f})")

    lbl3 = ["Full", "NoWM", "NoComp", "Alpha0"]
    keys3 = (
        "delta_px_nm_minus_m_y_d100",
        "delta_px_nm_minus_m_y_nowm",
        "delta_px_nm_minus_m_y_nocomp",
        "delta_px_nm_minus_m_y_alpha0",
    )
    vals3 = [float(c[k]["mean"]) for k in keys3]
    errs3 = [_ci_half(c[k]) for k in keys3]
    axes[2].bar(
        lbl3,
        vals3,
        yerr=errs3,
        capsize=3.5,
        error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
        color=[OI_BLUE, "0.65", "0.65", OI_SKY],
    )
    axes[2].axhline(0.0, color="0.3", lw=0.8)
    lo3 = min(0.0, min(v - e for v, e in zip(vals3, errs3)))
    hi3 = max(0.01, max(v + e for v, e in zip(vals3, errs3)))
    pad3 = 0.12 * (hi3 - lo3)
    axes[2].set_ylim(lo3 - pad3, hi3 + pad3)
    axes[2].set_ylabel("delta_px (NM - M, ±95% CI)")
    axes[2].set_title("Orthogonal y-Axis Choice")

    fig.suptitle(
        f"{label_prefix} GDMS Qualification Atlas (passed={receipt['passed']}, seeds={seeds[0]}..{seeds[-1]})",
        fontsize=10.3,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_large_r8_v0_to_v3_figures(
    net: AdexEphNetwork,
    base_params: LiteR6Params,
    fig_dir: Path,
    receipt: dict[str, Any],
    spont: dict[str, Any],
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    *,
    fig_prefix: str = "large_r8_v1",
    label_prefix: str = "Large R8 v1 (EGM-GWM, g_wm=25 pA)",
) -> dict[str, str]:
    """Generate 7-area Large R8 V0-V3 Okabe-Ito figures."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    mg = float(base_params.r4.r3.r1.motor_gain)
    kd = float(base_params.r4.r3.r1.kd_sens_pA)
    g_wm = float(receipt["params"]["g_wm_pA"])
    g_ch = float(receipt["params"]["g_choice_pA"])
    v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
    v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
    v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
    v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
    _plot_large_v0_schematic(
        net,
        v0,
        f"V0: {label_prefix} (N = {net.n_neurons}, {len(net.areas)} areas)",
        f"mg={mg:.2f} · kd={kd:.0f} pA · g_wm={g_wm:.0f} pA · g_choice={g_ch:.0f} pA · dwell-Schmitt L2 · cos/sin comp · g_om=0",
    )
    _plot_large_r7_v1_spont(
        net,
        spont,
        v1,
        title_prefix=label_prefix,
        seed=int(receipt["seeds"][0]),
        motor_gain=mg,
    )
    _plot_large_r8_v2(
        demo_000,
        demo_050,
        demo_100,
        v2,
        int(receipt["seeds"][0]),
        n_neurons=net.n_neurons,
        label_prefix=label_prefix,
    )
    _plot_large_r8_v3_atlas(receipt, v3, label_prefix=label_prefix)
    return {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}


def run_large_r8_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    gdms_params: GDMSParams = LARGE_R8_PARAMS,
    base_params: LiteR6Params = LARGE_R8_BASE_PARAMS,
    max_workers: int = 8,
    owner_authorized_large_r8: bool = False,
    parent_commit: str = "e11889b2",
    fig_prefix: str = "large_r8_v1",
    schema_version: str = "large_r8_gdms_v1",
    label_prefix: str = "Large R8 v1 (EGM-GWM, g_wm=25 pA)",
) -> dict[str, Any]:
    """Execute frozen Tier 3 Large R8 GDMS 20-seed qualification against exact LR8-G1..LR8-G6."""
    if not owner_authorized_large_r8:
        raise PermissionError("Large R8 qualification requires owner_authorized_large_r8=True.")
    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Large R8 forbids omission current (g_om_pA={gdms_params.g_om_pA}).")

    cache_info = enable_xla_cache()
    xla_cache_enabled = bool(cache_info.get("enabled", False))
    import jax
    import jaxfne

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(LARGE_R8_DEV_SEEDS_20 if seeds is None else seeds), tier="large")
    if len(use_seeds) < 20:
        raise ValueError(f"Large R8 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("large")
    p_dict = asdict(gdms_params)
    motor_gain = float(base_params.r4.r3.r1.motor_gain)
    kd_sens_pA = float(base_params.r4.r3.r1.kd_sens_pA)
    if base_params != LiteR6Params(
        r4=LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(motor_gain=motor_gain, kd_sens_pA=kd_sens_pA)))
    ):
        raise ValueError("Worker tuple forwards only motor_gain and kd_sens_pA; other base_params overrides require extending the tuple.")

    ra = run_adexeph_gdms_trial(
        net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5},
        gdms_params=gdms_params, base_params=base_params,
    )
    rb = run_adexeph_gdms_trial(
        net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5},
        gdms_params=gdms_params, base_params=base_params,
    )
    repeat_diff = max(
        abs(ra["delay_cos_ret"] - rb["delay_cos_ret"]),
        abs(ra["test_d_diff"] - rb["test_d_diff"]),
        abs(ra["delta_px"] - rb["delta_px"]),
    )

    dt005_seeds = use_seeds[:6]
    cond_chunks = [tuple(GDMS_QUAL_COND_NAMES[i : i + 3]) for i in range(0, len(GDMS_QUAL_COND_NAMES), 3)]
    # Dispatch dt=0.05 single-condition tasks first (36 tasks), then balanced 3-condition chunks (200 tasks).
    tasks: list[tuple[str, int, tuple[str, ...], dict[str, Any], float, float]] = [
        ("dt005", s, (cname,), p_dict, motor_gain, kd_sens_pA)
        for s in dt005_seeds
        for cname in GDMS_QUAL_DT005_COND_NAMES
    ] + [
        ("main", s, chunk, p_dict, motor_gain, kd_sens_pA) for s in use_seeds for chunk in cond_chunks
    ]

    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in use_seeds}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {s: {} for s in dt005_seeds}
    if max_workers > 1:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
            for kind, s, payload in ex.map(_large_r8_task, tasks):
                if kind == "main":
                    by_seed_01[s].update(payload)
                else:
                    by_seed_005[s].update(payload)
    else:
        for task in tasks:
            kind, s, payload = _large_r8_task(task)
            if kind == "main":
                by_seed_01[s].update(payload)
            else:
                by_seed_005[s].update(payload)

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cond][key]) for s in use_seeds]

    def mcol(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in conds])) for s in use_seeds]

    lams = [0.00, 0.25, 0.50, 0.75, 1.00]
    tags = ["000", "025", "050", "075", "100"]
    psych_d_diff = [float(np.mean(mcol([f"C_CD{t}", f"D_DC{t}"], "test_d_diff"))) for t in tags]
    psych_dpx = [float(np.mean(mcol([f"C_CD{t}", f"D_DC{t}"], "delta_px"))) for t in tags]
    rho_d_diff = _spearman_rank(lams, psych_d_diff)
    rho_dpx = _spearman_rank(lams, psych_dpx)

    match_y = ["C_CD000", "D_DC000"]
    nm_y = ["C_CD100", "D_DC100"]
    nowm_m = ["NoWM_CC", "NoWM_DD"]
    nowm_n = ["NoWM_CD", "NoWM_DC"]
    nocomp_m = ["NoComp_CC", "NoComp_DD"]
    nocomp_n = ["NoComp_CD", "NoComp_DC"]
    all_dist = ["CAC_dist", "CAD_dist"]

    dpx_y_full = [a - b for a, b in zip(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px"))]

    contrasts = {
        "cos_ret_y_d100": _pair_contrast(mcol(match_y + nm_y, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_dist": _pair_contrast(mcol(all_dist, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "cos_ret_y_nocomp": _pair_contrast(mcol(nocomp_m + nocomp_n, "delay_cos_ret"), [0.0] * len(use_seeds)),
        "comp_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_d_diff"), mcol(match_y, "test_d_diff")),
        "comp_ac_bd_minus_ac_ac": _pair_contrast(col("AC_BD", "test_d_diff"), col("AC_AC", "test_d_diff")),
        "pfc_s_choice_nm_minus_m_y_d100": _pair_contrast(
            mcol(nm_y, "test_pfc_s_choice"), mcol(match_y, "test_pfc_s_choice")
        ),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(col("Alpha0_CD", "delta_px"), col("Alpha0_CC", "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(
            1
            for s in use_seeds
            for cm, cn in zip(m_list, n_list)
            if by_seed_01[s][cn]["delta_px"] > by_seed_01[s][cm]["delta_px"]
        )
        return float(hits) / max(1, len(use_seeds) * len(m_list))

    accuracy = {
        "y_ortho_acc": pair_acc(match_y, nm_y),
        "y_d060_acc": pair_acc(["CC_D060"], ["CD_D060"]),
        "y_d180_acc": pair_acc(["CC_D180"], ["CD_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(nowm_m, nowm_n),
        "y_nocomp_acc": pair_acc(nocomp_m, nocomp_n),
        "y_alpha0_acc": pair_acc(["Alpha0_CC"], ["Alpha0_CD"]),
    }

    per_cond_aborts = {c: int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)) for c in GDMS_QUAL_COND_NAMES}
    incomplete_by_cond = {
        c: [int(s) for s in use_seeds if not by_seed_01[s][c]["completed"]]
        for c in GDMS_QUAL_COND_NAMES
        if any(not by_seed_01[s][c]["completed"] for s in use_seeds)
    }
    n_01_total = len(use_seeds) * len(GDMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in GDMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(per_cond_aborts.values())
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    r50_vals = [
        float(by_seed_01[s][c]["max_r_50"])
        for s in use_seeds
        for c in GDMS_QUAL_COND_NAMES
        if np.isfinite(by_seed_01[s][c]["max_r_50"])
    ]
    max_r50_01 = max(r50_vals) if r50_vals else float("nan")
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)

    nostim_max_m_l2 = float(max(col("NoStim", "max_m_l2_all")))
    nostim_max_d = float(max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(max(max(col(c, "sample_d_max")) for c in match_y + nm_y))
    dist_max_m_other = float(max(max(col(c, "delay_m_other_max")) for c in all_dist))
    nowm_max_d = float(max(max(col(c, "max_d_all")) for c in nowm_m + nowm_n))
    nocomp_max_d = float(max(max(col(c, "max_d_all")) for c in nocomp_m + nocomp_n))

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(GDMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    all_finite_005 = all(bool(by_seed_005[s][c]["all_finite"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = max(
        float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES
    )
    dt005_nostim_m = float(max(by_seed_005[s]["NoStim"]["max_m_l2_all"] for s in s005_list))
    dt005_cos_d100 = float(
        np.mean([
            float(np.mean([by_seed_005[s][c]["delay_cos_ret"] for c in ("C_CD000", "C_CD050", "C_CD100")]))
            for s in s005_list
        ])
    )

    def _finite_max_r50(vals: list[float]) -> float:
        f = [v for v in vals if np.isfinite(v)]
        return float(max(f)) if f else float("nan")

    summaries = {
        c: {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": _finite_max_r50(col(c, "max_r_50")),
            "max_cell_rate_hz": float(max(by_seed_01[s][c]["max_cell_rate_hz"] for s in use_seeds)),
            "delay_m_l2_mean": float(np.mean(col(c, "delay_m_l2"))),
            "delay_cos_ret_mean": float(np.mean(col(c, "delay_cos_ret"))),
            "delay_m_other_max": float(max(col(c, "delay_m_other_max"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_d_diff_mean": float(np.mean(col(c, "test_d_diff"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }
        for c in GDMS_QUAL_COND_NAMES
    }

    # Exact unchanged Lite R8 / Mid R8 thresholds under LR8-G1..LR8-G6 (+ all_finite_005).
    gates = {
        "LR8-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and gdms_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "LR8-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_l2 < 0.05 and nostim_max_d < 0.05 and d100_max_sample_d < 0.05
        ),
        "LR8-G3_vector_retention_distractor_immunity": bool(
            contrasts["cos_ret_y_d100"]["mean"] >= 0.90
            and contrasts["cos_ret_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["cos_ret_dist"]["mean"] >= 0.90
            and contrasts["cos_ret_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_other < 0.05
            and summaries["AC_AC"]["delay_cos_ret_mean"] >= 0.90
        ),
        "LR8-G4_graded_psychometric_and_diagonal": bool(
            rho_d_diff >= 0.90
            and contrasts["comp_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["comp_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_ac_bd_minus_ac_ac"]["mean"] > 0.0
            and contrasts["comp_ac_bd_minus_ac_ac"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
        ),
        "LR8-G5_unconfounded_behavior_and_ablations": bool(
            rho_dpx >= 0.80
            and contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"])
            < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["cos_ret_y_nocomp"]["mean"] >= 0.90
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"])
            < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "LR8-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and all_finite_005
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_cos_d100 >= 0.90
        ),
    }

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "tier": "large",
        "rung": "R8_fixation_gdms",
        "parent_commit": parent_commit,
        "author": "HN",
        "jaxfne_version": str(jaxfne.__version__),
        "jax_version": str(jax.__version__),
        "platform": str(jax.default_backend()),
        "xla_cache_enabled": xla_cache_enabled,
        "r1_motor_gain": motor_gain,
        "r1_kd_sens_pA": kd_sens_pA,
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_kernel_pairs": int(net.eph_kernel["src"].size),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(gdms_params.g_om_pA),
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "params": p_dict,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_done": n_01_done,
        "n_total": n_01_total,
        "total_aborts": total_aborts_01,
        "per_cond_aborts": per_cond_aborts,
        "incomplete_by_cond": incomplete_by_cond,
        "all_finite": all_finite_01,
        "max_r_50": max_r50_01,
        "max_cell_rate_hz": max_rate_01,
        "repeat_diff": repeat_diff,
        "nostim_max_m_l2": nostim_max_m_l2,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_other": dist_max_m_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "psychometric_lams": lams,
        "psychometric_d_diff": psych_d_diff,
        "psychometric_dpx": psych_dpx,
        "spearman_d_diff": rho_d_diff,
        "spearman_dpx": rho_dpx,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "all_finite": all_finite_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_l2": dt005_nostim_m,
            "d100_cos_ret": dt005_cos_d100,
        },
        "accuracy": accuracy,
        "contrasts": contrasts,
        "summaries": summaries,
        "gates": gates,
        "passed": False,
        "visualization": {},
    }

    # Receipt-before-plot persistence, then set passed before rendering V3.
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    receipt["passed"] = bool(all(receipt["gates"].values()))
    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        d000 = run_adexeph_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.00),
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        d050 = run_adexeph_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.50),
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        d100 = run_adexeph_gdms_trial(
            net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(1.00),
            gdms_params=gdms_params, base_params=base_params, record_trace=True,
        )
        vpaths = generate_large_r8_v0_to_v3_figures(
            net,
            base_params,
            fig_dir,
            receipt,
            spont,
            d000,
            d050,
            d100,
            fig_prefix=fig_prefix,
            label_prefix=label_prefix,
        )
        all_exist = all(
            (fig_dir / Path(rel).name).is_file() and (fig_dir / Path(rel).name).stat().st_size > 0
            for rel in vpaths.values()
        )
        if not (len(vpaths) == 4 and all_exist):
            raise RuntimeError(f"Large R8 visualization contract failed: {vpaths}")
        receipt["visualization"] = vpaths

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
