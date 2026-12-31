"""Tier 2 Mid (5-area V1->V4->TEO->FEF->PFC, N=225) Rung 8: Graded DMS (EGM-GWM).

Additive module preserving Lite R1-R8 and Mid R1-R7 verbatim. Reuses frozen ``GDMSParams()``
with single-delta ``g_wm_pA = 25.0 pA`` inherited from ``Mid R7 v2`` (``172232ee``)
and ``run_adexeph_gdms_trial`` (tier-safe stepper cache) with exact ``R8-G1..R8-G6`` gates
under ``MR8-G1..MR8-G6`` (+ ``eph_cross_area_edges == 0``), explicit authorization guard,
receipt-before-plot persistence, single-pool spawn parallel execution, and 5-area V0-V3 figures.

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

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r1_fixation import (
    OI_BLUE,
    OI_GREEN,
    OI_ORANGE,
    OI_SKY,
    OI_VERMILION,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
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
from jomission.omission_techtree.mid_r6_egm import _plot_mid_v0_schematic, _plot_mid_v1_spont

MID_R8_DEV_SEEDS_20: list[int] = list(range(15281, 15301))
MID_R8_DT005_SEEDS_6: list[int] = list(range(15281, 15287))
MID_R8_PARAMS: GDMSParams = GDMSParams(**{**asdict(GDMSParams()), "g_wm_pA": 25.0})
MID_R8_BASE_PARAMS: LiteR6Params = LiteR6Params()


def _mid_r8_worker(
    args: tuple[int, dict[str, Any], bool],
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, p_dict, run_dt005 = args
    net = build_adexeph_network("mid")
    gdms_p = GDMSParams(**p_dict)
    base_p = MID_R8_BASE_PARAMS
    r01: dict[str, dict[str, Any]] = {}
    r005: dict[str, dict[str, Any]] = {}
    for cname, s_mix, t_mix, d_steps, dist_mix, dist_off, alpha, stim_on, wm_on, comp_on in GDMS_QUAL_CONDITIONS:
        r01[cname] = run_adexeph_gdms_trial(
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
        )
        if run_dt005 and cname in GDMS_QUAL_DT005_COND_NAMES:
            r005[cname] = run_adexeph_gdms_trial(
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
                dt_ms_override=0.05,
            )
    return seed, r01, r005


def _plot_mid_r8_v2(
    demo_000: dict[str, Any],
    demo_050: dict[str, Any],
    demo_100: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    n_neurons: int = 225,
) -> None:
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

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.8), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in range(45, n_neurons, 45):
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (mix)")
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(f"Mid R8 (EGM-GWM) V2: Graded C vs (1-lam)C+lamD (seed {int(seed)})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_s, tr1["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C]")
    axes[1].plot(t_s, demo_000["trace"]["dm_trace"] - demo_000["trace"]["dn_trace"], color=OI_GREEN, lw=0.9, label="d_M-d_NM (lam=0)")
    axes[1].plot(t_s, tr1["dn_trace"] - tr1["dm_trace"], color=OI_VERMILION, lw=0.9, label="d_NM-d_M (lam=1)")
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
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_mid_r8_v3(receipt: dict[str, Any], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lams = receipt["psychometric_lams"]
    d_diff = receipt["psychometric_d_diff"]
    dpx = receipt["psychometric_dpx"]
    s = receipt["summaries"]
    c = receipt["contrasts"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.0))

    ax0 = axes[0]
    ax0.plot(lams, d_diff, marker="o", color=OI_BLUE, lw=1.5, label=f"d_NM-d_M (rho={receipt['spearman_d_diff']:.2f})")
    ax0.axhline(0.0, color="0.5", ls="--", lw=0.7)
    ax0.set_xlabel("Mixture weight lam")
    ax0.set_ylabel("d_NM - d_M", color=OI_BLUE)
    ax0.set_title("Graded Psychometric Curve")
    ax0_r = ax0.twinx()
    ax0_r.plot(lams, dpx, marker="s", color=OI_ORANGE, lw=1.4, ls="--", label=f"delta_px (rho={receipt['spearman_dpx']:.2f})")
    ax0_r.set_ylabel("delta_px", color=OI_ORANGE)
    ax0.legend(loc="upper left", fontsize=7.5)
    ax0_r.legend(loc="lower right", fontsize=7.5)

    lbl2 = ["AC_AC", "AC_C", "AC_BD"]
    vals2 = [s[k]["test_d_diff_mean"] for k in lbl2]
    axes[1].bar(lbl2, vals2, color=[OI_GREEN, OI_SKY, OI_VERMILION])
    axes[1].axhline(0.0, color="0.3", lw=0.8)
    axes[1].set_ylabel("d_NM - d_M")
    axes[1].set_title(f"45-deg Blends (cos={s['AC_AC']['delay_cos_ret_mean']:.2f})")

    lbl3 = ["Full", "NoWM", "NoComp", "Alpha0"]
    vals3 = [
        c["delta_px_nm_minus_m_y_d100"]["mean"],
        c["delta_px_nm_minus_m_y_nowm"]["mean"],
        c["delta_px_nm_minus_m_y_nocomp"]["mean"],
        c["delta_px_nm_minus_m_y_alpha0"]["mean"],
    ]
    axes[2].bar(lbl3, vals3, color=[OI_BLUE, "0.65", "0.65", OI_SKY])
    axes[2].axhline(0.0, color="0.3", lw=0.8)
    axes[2].set_ylabel("delta_px (NM - M)")
    axes[2].set_title("Orthogonal y-Axis Choice")

    fig.suptitle(
        f"Mid R8 (EGM-GWM) GDMS Qualification Atlas (passed = {receipt['passed']}, seeds = {receipt['seeds'][0]}..{receipt['seeds'][-1]})",
        fontsize=10.5,
        weight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_mid_r8_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    gdms_params: GDMSParams = MID_R8_PARAMS,
    base_params: LiteR6Params = MID_R8_BASE_PARAMS,
    max_workers: int = 4,
    owner_authorized_mid_r8: bool = False,
    parent_commit: str = "172232ee",
    fig_prefix: str = "mid_r8",
) -> dict[str, Any]:
    """Execute frozen Tier 2 Mid R8 GDMS 20-seed qualification against exact R8-G1..R8-G6."""
    if not owner_authorized_mid_r8:
        raise PermissionError("Mid R8 qualification requires owner_authorized_mid_r8=True.")
    if gdms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Mid R8 forbids omission current (g_om_pA={gdms_params.g_om_pA}).")

    import jaxfne

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(MID_R8_DEV_SEEDS_20 if seeds is None else seeds), tier="mid")
    if len(use_seeds) < 20:
        raise ValueError(f"Mid R8 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("mid")
    p_dict = asdict(gdms_params)

    ra = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=gdms_params, base_params=base_params)
    rb = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=gdms_params, base_params=base_params)
    repeat_diff = max(
        abs(ra["delay_cos_ret"] - rb["delay_cos_ret"]),
        abs(ra["test_d_diff"] - rb["test_d_diff"]),
        abs(ra["delta_px"] - rb["delta_px"]),
    )

    dt005_seeds = set(use_seeds[:6])
    tasks = [(s, p_dict, s in dt005_seeds) for s in use_seeds]
    ctx = multiprocessing.get_context("spawn")
    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
        for s, r01, r005 in ex.map(_mid_r8_worker, tasks):
            by_seed_01[s] = r01
            if r005:
                by_seed_005[s] = r005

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
        "pfc_s_choice_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_pfc_s_choice"), mcol(match_y, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(col("Alpha0_CD", "delta_px"), col("Alpha0_CC", "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(1 for s in use_seeds for cm, cn in zip(m_list, n_list) if by_seed_01[s][cn]["delta_px"] > by_seed_01[s][cm]["delta_px"])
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

    n_01_total = len(use_seeds) * len(GDMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in GDMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in GDMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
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
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in GDMS_QUAL_DT005_COND_NAMES)
    dt005_nostim_m = float(max(by_seed_005[s]["NoStim"]["max_m_l2_all"] for s in s005_list))
    dt005_cos_d100 = float(np.mean([
        float(np.mean([by_seed_005[s][c]["delay_cos_ret"] for c in ("C_CD000", "C_CD050", "C_CD100")]))
        for s in s005_list
    ]))

    summaries = {
        c: {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": float(max(by_seed_01[s][c]["max_r_50"] for s in use_seeds)),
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

    gates = {
        "MR8-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and gdms_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "MR8-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_l2 < 0.05 and nostim_max_d < 0.05 and d100_max_sample_d < 0.05
        ),
        "MR8-G3_vector_retention_distractor_immunity": bool(
            contrasts["cos_ret_y_d100"]["mean"] >= 0.90
            and contrasts["cos_ret_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["cos_ret_dist"]["mean"] >= 0.90
            and contrasts["cos_ret_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_other < 0.05
            and summaries["AC_AC"]["delay_cos_ret_mean"] >= 0.90
        ),
        "MR8-G4_graded_psychometric_and_diagonal": bool(
            rho_d_diff >= 0.90
            and contrasts["comp_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["comp_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_ac_bd_minus_ac_ac"]["mean"] > 0.0
            and contrasts["comp_ac_bd_minus_ac_ac"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
        ),
        "MR8-G5_unconfounded_behavior_and_ablations": bool(
            rho_dpx >= 0.80
            and contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["cos_ret_y_nocomp"]["mean"] >= 0.90
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "MR8-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_cos_d100 >= 0.90
        ),
    }

    receipt: dict[str, Any] = {
        "schema_version": "mid_r8_gdms_v1",
        "tier": "mid",
        "rung": "R8_fixation_gdms",
        "parent_commit": parent_commit,
        "author": "HN",
        "engine": f"jaxfne=={jaxfne.__version__}",
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(gdms_params.g_om_pA),
        "seeds": use_seeds,
        "dt005_seeds": s005_list,
        "params": p_dict,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_done": n_01_done,
        "n_total": n_01_total,
        "total_aborts": total_aborts_01,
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
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_l2": dt005_nostim_m,
            "d100_cos_ret": dt005_cos_d100,
        },
        "accuracy": accuracy,
        "contrasts": contrasts,
        "summaries": summaries,
        "gates": gates,
        "passed": bool(all(gates.values())),
        "visualization": {},
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    if fig_dir is not None:
        fig_dir = Path(fig_dir)
        fig_dir.mkdir(parents=True, exist_ok=True)
        v0 = fig_dir / f"{fig_prefix}_v0_schematic.png"
        v1 = fig_dir / f"{fig_prefix}_v1_spont_raster.png"
        v2 = fig_dir / f"{fig_prefix}_v2_closed_loop.png"
        v3 = fig_dir / f"{fig_prefix}_v3_atlas.png"
        _plot_mid_v0_schematic(
            net,
            v0,
            "V0: Mid R8 AdexEph + EGM-GWM Graded DMS (N = 225, 5 areas)",
            "Frozen GDMSParams (Lite R8): 3rd-max bg-sub · dwell-Schmitt L2 · cos/sin comp · zero omissions (g_om=0)",
        )
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        _plot_mid_v1_spont(net, spont, v1, "Mid R8", use_seeds[0])
        d000 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.00), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        d050 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(0.50), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        d100 = run_adexeph_gdms_trial(net, seed=use_seeds[0], sample_mix={"C": 1.0}, test_mix=_mix_cd(1.00), gdms_params=gdms_params, base_params=base_params, record_trace=True)
        _plot_mid_r8_v2(d000, d050, d100, v2, use_seeds[0], n_neurons=net.n_neurons)
        _plot_mid_r8_v3(receipt, v3)
        receipt["visualization"] = {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
