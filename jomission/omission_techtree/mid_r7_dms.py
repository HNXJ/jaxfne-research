"""Tier 2 Mid (5-area V1->V4->TEO->FEF->PFC, N=225) Rung 7: Delayed Match-to-Sample (DMS, EGM-WM Dwell-Schmitt).

Additive module preserving Lite R1-R8 and Mid R1-R6 verbatim. Reuses frozen ``DMS_V3_PARAMS``
and ``run_adexeph_dms_trial`` (tier-safe stepper cache) with exact ``R7-G1..R7-G6`` gates
under ``MR7-G1..MR7-G6`` (+ ``eph_cross_area_edges == 0``), explicit authorization guard,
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
    OI_VERMILION,
    run_spontaneous_1s,
)
from jomission.omission_techtree.lite_r4_glo import _rel_fig_path
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params, _pair_contrast
from jomission.omission_techtree.lite_r7_dms import (
    DMS_QUAL_COND_NAMES,
    DMS_QUAL_CONDITIONS,
    DMS_QUAL_DT005_COND_NAMES,
    DMS_V3_PARAMS,
    DMSParams,
    _plot_v3_atlas_r7,
    run_adexeph_dms_trial,
)
from jomission.omission_techtree.mid_r6_egm import _plot_mid_v0_schematic, _plot_mid_v1_spont

MID_R7_DEV_SEEDS_20: list[int] = list(range(15261, 15281))
MID_R7_DT005_SEEDS_6: list[int] = list(range(15261, 15267))
MID_R7_PARAMS: DMSParams = DMS_V3_PARAMS
MID_R7_V2_DEV_SEEDS_20: list[int] = list(range(15301, 15321))
MID_R7_V2_DT005_SEEDS_6: list[int] = list(range(15301, 15307))
MID_R7_V2_PARAMS: DMSParams = DMSParams(**{**asdict(DMS_V3_PARAMS), "g_wm_pA": 25.0})
MID_R7_BASE_PARAMS: LiteR6Params = LiteR6Params()


def _mid_r7_worker(
    args: tuple[int, dict[str, Any], bool],
) -> tuple[int, dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    seed, p_dict, run_dt005 = args
    net = build_adexeph_network("mid")
    dms_p = DMSParams(**p_dict)
    base_p = MID_R7_BASE_PARAMS
    r01: dict[str, dict[str, Any]] = {}
    r005: dict[str, dict[str, Any]] = {}
    for cname, s_tok, t_tok, d_steps, dist_tok, dist_off, alpha, stim_on, wm_on, comp_on in DMS_QUAL_CONDITIONS:
        r01[cname] = run_adexeph_dms_trial(
            net,
            seed=seed,
            sample_tok=s_tok,
            test_tok=t_tok,
            delay_steps=d_steps,
            distractor_tok=dist_tok,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            dms_params=dms_p,
            base_params=base_p,
        )
        if run_dt005 and cname in DMS_QUAL_DT005_COND_NAMES:
            r005[cname] = run_adexeph_dms_trial(
                net,
                seed=seed,
                sample_tok=s_tok,
                test_tok=t_tok,
                delay_steps=d_steps,
                distractor_tok=dist_tok,
                distractor_offset_steps=dist_off,
                alpha=alpha,
                stim_on=stim_on,
                wm_enabled=wm_on,
                comp_enabled=comp_on,
                dms_params=dms_p,
                base_params=base_p,
                dt_ms_override=0.05,
            )
    return seed, r01, r005


def _plot_mid_r7_v2(
    demo_m: dict[str, Any],
    demo_nm: dict[str, Any],
    out_path: Path,
    seed: int,
    *,
    n_neurons: int = 225,
    label_prefix: str = "Mid R7 (EGM-WM Dwell-Schmitt)",
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tr_nm = demo_nm["trace"]
    tr_m = demo_m["trace"]
    sp = tr_nm["spike_chunks_20ms"]
    t_s = np.arange(sp.shape[0]) * 0.02
    meta = tr_nm["meta"]
    t_samp = meta["sample_on"] * 0.02
    t_test = meta["test_on"] * 0.02

    fig, axes = plt.subplots(3, 1, figsize=(10.2, 6.8), sharex=True)
    ts, ns = np.nonzero(sp > 0)
    axes[0].scatter(t_s[ts], ns, s=0.8, c=OI_BLUE, alpha=0.6)
    for b in range(45, n_neurons, 45):
        axes[0].axhline(b, color="0.5", ls="--", lw=0.65)
    axes[0].axvline(t_samp, color=OI_GREEN, ls=":", lw=1.0, label="Sample (C)")
    axes[0].axvline(t_test, color=OI_VERMILION, ls=":", lw=1.0, label="Test (D)")
    axes[0].set_ylabel(f"Neuron (0-{n_neurons - 1})")
    axes[0].set_title(f"{label_prefix} V2: Closed-Loop CD_D100 vs CC_D100 (seed {int(seed)})")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t_s, tr_nm["m_wm_trace"][:, 2], color=OI_BLUE, lw=1.2, label="m_wm[C] (CD)")
    axes[1].plot(t_s, tr_nm["dm_trace"], color=OI_GREEN, lw=1.0, label="d_match (CD)")
    axes[1].plot(t_s, tr_nm["dn_trace"], color=OI_VERMILION, lw=1.0, label="d_nonmatch (CD)")
    axes[1].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[1].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[1].set_ylabel("WM / Comp")
    axes[1].legend(loc="upper left", fontsize=8, ncol=3)

    axes[2].plot(t_s, tr_m["pos_trace"][:, 0], color=OI_BLUE, lw=1.1, label="p_x (CC Match)")
    axes[2].plot(t_s, tr_nm["pos_trace"][:, 0], color=OI_ORANGE, lw=1.1, label="p_x (CD Nonmatch)")
    axes[2].axhline(0.0, color="0.5", ls="--", lw=0.7)
    axes[2].axvline(t_samp, color=OI_GREEN, ls=":", lw=0.9)
    axes[2].axvline(t_test, color=OI_VERMILION, ls=":", lw=0.9)
    axes[2].set_ylabel("Gaze p_x")
    axes[2].set_xlabel("ACTIVE Time (s)")
    axes[2].legend(loc="upper left", fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_mid_r7_qualification(
    *,
    seeds: list[int] | None = None,
    fig_dir: Path | None = None,
    out_json: Path | None = None,
    dms_params: DMSParams = MID_R7_PARAMS,
    base_params: LiteR6Params = MID_R7_BASE_PARAMS,
    max_workers: int = 4,
    owner_authorized_mid_r7: bool = False,
    parent_commit: str = "7b1b747d",
    fig_prefix: str = "mid_r7",
    schema_version: str = "mid_r7_dms_v1",
    label_prefix: str = "Mid R7 (EGM-WM Dwell-Schmitt)",
    v0_subtitle: str = "Frozen DMS_V3_PARAMS (Lite R7 v3): V1(M) afferent · dwell-Schmitt · tau_wm=6.0 s · zero omissions (g_om=0)",
) -> dict[str, Any]:
    """Execute frozen Tier 2 Mid R7 DMS 20-seed qualification against exact R7-G1..R7-G6."""
    if not owner_authorized_mid_r7:
        raise PermissionError("Mid R7 qualification requires owner_authorized_mid_r7=True.")
    if dms_params.g_om_pA != 0.0:
        raise RuntimeError(f"Mid R7 forbids omission current (g_om_pA={dms_params.g_om_pA}).")

    t0 = time.perf_counter()
    use_seeds = validate_techtree_seeds(list(MID_R7_DEV_SEEDS_20 if seeds is None else seeds), tier="mid")
    if len(use_seeds) < 20:
        raise ValueError(f"Mid R7 qualification requires >=20 seeds, got {len(use_seeds)}.")

    net = build_adexeph_network("mid")
    p_dict = asdict(dms_params)

    rep_a = run_adexeph_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    rep_b = run_adexeph_dms_trial(
        net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
        dms_params=dms_params, base_params=base_params,
    )
    repeat_diff = max(
        abs(rep_a["delay_m_wm_sel"] - rep_b["delay_m_wm_sel"]),
        abs(rep_a["test_d_match"] - rep_b["test_d_match"]),
        abs(rep_a["delta_px"] - rep_b["delta_px"]),
        abs(rep_a["err"] - rep_b["err"]),
    )

    dt005_seeds = set(use_seeds[:6])
    tasks = [(s, p_dict, s in dt005_seeds) for s in use_seeds]
    ctx = multiprocessing.get_context("spawn")
    by_seed_01: dict[int, dict[str, dict[str, Any]]] = {}
    by_seed_005: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(max_workers), mp_context=ctx) as ex:
        for s, r01, r005 in ex.map(_mid_r7_worker, tasks):
            by_seed_01[s] = r01
            if r005:
                by_seed_005[s] = r005

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed_01[s][cond][key]) for s in use_seeds]

    def mean_col(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed_01[s][c][key] for c in conds])) for s in use_seeds]

    match_d100 = ["AA_D100", "BB_D100", "CC_D100", "DD_D100"]
    nm_d100 = ["AB_D100", "BA_D100", "CD_D100", "DC_D100"]
    all_d100 = match_d100 + nm_d100
    match_y_d100 = ["CC_D100", "DD_D100"]
    nm_y_d100 = ["CD_D100", "DC_D100"]
    all_dist = ["ACA_dist", "ACB_dist", "CAC_dist", "CAD_dist"]
    match_y_nowm = ["NoWM_CC", "NoWM_DD"]
    nm_y_nowm = ["NoWM_CD", "NoWM_DC"]
    all_y_nowm = match_y_nowm + nm_y_nowm
    match_y_nocomp = ["NoComp_CC", "NoComp_DD"]
    nm_y_nocomp = ["NoComp_CD", "NoComp_DC"]
    all_y_nocomp = match_y_nocomp + nm_y_nocomp
    match_y_alpha0 = ["Alpha0_CC", "Alpha0_DD"]
    nm_y_alpha0 = ["Alpha0_CD", "Alpha0_DC"]

    n_01_total = len(use_seeds) * len(DMS_QUAL_CONDITIONS)
    n_01_done = sum(1 for s in use_seeds for c in DMS_QUAL_COND_NAMES if by_seed_01[s][c]["completed"])
    total_aborts_01 = sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)
    all_finite_01 = all(bool(by_seed_01[s][c]["all_finite"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)
    max_r50_01 = max(float(by_seed_01[s][c]["max_r_50"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES if np.isfinite(by_seed_01[s][c]["max_r_50"]))
    max_rate_01 = max(float(by_seed_01[s][c]["max_cell_rate_hz"]) for s in use_seeds for c in DMS_QUAL_COND_NAMES)

    nostim_max_m_wm = float(max(col("NoStim", "max_m_wm_all")))
    nostim_max_d = float(max(col("NoStim", "max_d_all")))
    d100_max_sample_d = float(max(max(col(c, "sample_d_max")) for c in all_d100))
    dist_max_m_wm_other = float(max(max(col(c, "delay_m_wm_other_max")) for c in all_dist))
    nowm_max_d = float(max(max(col(c, "max_d_all")) for c in all_y_nowm))
    nocomp_max_d = float(max(max(col(c, "max_d_all")) for c in all_y_nocomp))

    dpx_y_full = [a - b for a, b in zip(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px"))]

    contrasts = {
        "delay_m_wm_sel_d100": _pair_contrast(mean_col(all_d100, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_pfc_m_sel_d100": _pair_contrast(mean_col(all_d100, "delay_pfc_m_s"), mean_col(all_d100, "delay_pfc_m_other")),
        "delay_m_wm_sel_dist": _pair_contrast(mean_col(all_dist, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "delay_m_wm_sel_y_nocomp": _pair_contrast(mean_col(all_y_nocomp, "delay_m_wm_sel"), [0.0] * len(use_seeds)),
        "comp_match_d100": _pair_contrast(mean_col(match_d100, "test_d_match"), mean_col(match_d100, "test_d_nonmatch")),
        "comp_nonmatch_d100": _pair_contrast(mean_col(nm_d100, "test_d_nonmatch"), mean_col(nm_d100, "test_d_match")),
        "pfc_s_choice_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "test_pfc_s_choice"), mean_col(match_d100, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "delta_px"), mean_col(match_d100, "delta_px")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mean_col(nm_y_nowm, "delta_px"), mean_col(match_y_nowm, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mean_col(nm_y_nocomp, "delta_px"), mean_col(match_y_nocomp, "delta_px")),
        "delta_px_nm_minus_m_y_alpha0": _pair_contrast(mean_col(nm_y_alpha0, "delta_px"), mean_col(match_y_alpha0, "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_d060": _pair_contrast(mean_col(["CD_D060", "DC_D060"], "delta_px"), mean_col(["CC_D060", "DD_D060"], "delta_px")),
        "delta_px_nm_minus_m_y_d180": _pair_contrast(mean_col(["CD_D180", "DC_D180"], "delta_px"), mean_col(["CC_D180", "DD_D180"], "delta_px")),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(1 for s in use_seeds for cm, cn in zip(m_list, n_list) if by_seed_01[s][cn]["delta_px"] > by_seed_01[s][cm]["delta_px"])
        return float(hits) / max(1, len(use_seeds) * len(m_list))

    accuracy = {
        "y_ortho_acc": pair_acc(match_y_d100, nm_y_d100),
        "d100_all_pairs": pair_acc(match_d100, nm_d100),
        "y_d060_acc": pair_acc(["CC_D060", "DD_D060"], ["CD_D060", "DC_D060"]),
        "y_d180_acc": pair_acc(["CC_D180", "DD_D180"], ["CD_D180", "DC_D180"]),
        "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
        "y_nowm_acc": pair_acc(match_y_nowm, nm_y_nowm),
        "y_nocomp_acc": pair_acc(match_y_nocomp, nm_y_nocomp),
        "y_alpha0_acc": pair_acc(match_y_alpha0, nm_y_alpha0),
    }

    s005_list = sorted(by_seed_005.keys())
    n_005_total = len(s005_list) * len(DMS_QUAL_DT005_COND_NAMES)
    n_005_done = sum(1 for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES if by_seed_005[s][c]["completed"])
    total_aborts_005 = sum(int(by_seed_005[s][c]["aborts"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    max_rate_005 = max(float(by_seed_005[s][c]["max_cell_rate_hz"]) for s in s005_list for c in DMS_QUAL_DT005_COND_NAMES)
    dt005_nostim_m = float(max(by_seed_005[s]["NoStim"]["max_m_wm_all"] for s in s005_list))
    dt005_d100_sel = float(np.mean([
        0.5 * (by_seed_005[s]["CC_D100"]["delay_m_wm_sel"] + by_seed_005[s]["CD_D100"]["delay_m_wm_sel"])
        for s in s005_list
    ]))

    summaries: dict[str, Any] = {}
    for c in DMS_QUAL_COND_NAMES:
        summaries[c] = {
            "aborts": int(sum(int(by_seed_01[s][c]["aborts"]) for s in use_seeds)),
            "max_r_50": float(max(by_seed_01[s][c]["max_r_50"] for s in use_seeds)),
            "max_cell_rate_hz": float(max(by_seed_01[s][c]["max_cell_rate_hz"] for s in use_seeds)),
            "delay_m_wm_s_mean": float(np.mean(col(c, "delay_m_wm_s"))),
            "delay_m_wm_other_max": float(max(col(c, "delay_m_wm_other_max"))),
            "delay_pfc_m_sel_mean": float(np.mean(col(c, "delay_pfc_m_sel"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_pfc_s_choice_mean": float(np.mean(col(c, "test_pfc_s_choice"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }

    gates = {
        "MR7-G1_closure_determinism_firewall": bool(
            n_01_done == n_01_total
            and total_aborts_01 == 0
            and all_finite_01
            and max_r50_01 < 1.0
            and max_rate_01 < 40.0
            and repeat_diff == 0.0
            and dms_params.g_om_pA == 0.0
            and net.eph_cross_area_edges == 0
        ),
        "MR7-G2_nostim_silence_no_premature_comp": bool(
            nostim_max_m_wm < 0.05 and nostim_max_d < 0.05 and d100_max_sample_d < 0.05
        ),
        "MR7-G3_delay_retention_distractor_immunity": bool(
            contrasts["delay_m_wm_sel_d100"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["delay_m_wm_sel_dist"]["mean"] > 0.70
            and contrasts["delay_m_wm_sel_dist"]["p_sf_two_sided"] < 0.05
            and dist_max_m_wm_other < 0.05
        ),
        "MR7-G4_neural_match_nonmatch_comparison": bool(
            contrasts["comp_match_d100"]["mean"] > 0.40
            and contrasts["comp_match_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["comp_nonmatch_d100"]["mean"] > 0.40
            and contrasts["comp_nonmatch_d100"]["p_sf_two_sided"] < 0.05
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["mean"] > 0.0
            and contrasts["pfc_s_choice_nm_minus_m_d100"]["p_sf_two_sided"] < 0.05
        ),
        "MR7-G5_unconfounded_behavior_and_ablations": bool(
            contrasts["delta_px_nm_minus_m_y_d100"]["mean"] > 0.0
            and contrasts["delta_px_nm_minus_m_y_d100"]["p_sf_two_sided"] < 0.05
            and accuracy["y_ortho_acc"] > 0.75
            and nowm_max_d == 0.0
            and contrasts["ablation_y_nowm"]["mean"] > 0.0
            and contrasts["ablation_y_nowm"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nowm"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
            and contrasts["delay_m_wm_sel_y_nocomp"]["mean"] > 0.70
            and nocomp_max_d == 0.0
            and contrasts["ablation_y_nocomp"]["mean"] > 0.0
            and contrasts["ablation_y_nocomp"]["p_sf_two_sided"] < 0.05
            and abs(contrasts["delta_px_nm_minus_m_y_nocomp"]["mean"]) < abs(contrasts["delta_px_nm_minus_m_y_d100"]["mean"]) / 2.0
        ),
        "MR7-G6_dt005_robustness": bool(
            n_005_done == n_005_total
            and total_aborts_005 == 0
            and max_rate_005 < 40.0
            and dt005_nostim_m < 0.05
            and dt005_d100_sel > 0.70
        ),
    }

    import jaxfne

    receipt: dict[str, Any] = {
        "schema_version": schema_version,
        "tier": "mid",
        "rung": "R7_fixation_dms",
        "parent_commit": parent_commit,
        "author": "HN",
        "engine": f"jaxfne=={jaxfne.__version__}",
        "areas": list(net.areas),
        "n_neurons": int(net.n_neurons),
        "eph_cross_area_edges": int(net.eph_cross_area_edges),
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(dms_params.g_om_pA),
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
        "nostim_max_m_wm": nostim_max_m_wm,
        "nostim_max_d": nostim_max_d,
        "d100_max_sample_d": d100_max_sample_d,
        "dist_max_m_wm_other": dist_max_m_wm_other,
        "nowm_max_d": nowm_max_d,
        "nocomp_max_d": nocomp_max_d,
        "dt005": {
            "n_done": n_005_done,
            "n_total": n_005_total,
            "total_aborts": total_aborts_005,
            "max_cell_rate_hz": max_rate_005,
            "nostim_max_m_wm": dt005_nostim_m,
            "d100_delay_m_wm_sel": dt005_d100_sel,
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
            f"V0: {label_prefix} (N = {net.n_neurons}, {len(net.areas)} areas)",
            v0_subtitle,
        )
        spont = run_spontaneous_1s(net, seed=use_seeds[0], alpha=0.02, params=base_params.r4.r3.r1)
        _plot_mid_v1_spont(net, spont, v1, label_prefix, use_seeds[0])
        demo_m = run_adexeph_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="C", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        demo_nm = run_adexeph_dms_trial(
            net, seed=use_seeds[0], sample_tok="C", test_tok="D", delay_steps=50,
            dms_params=dms_params, base_params=base_params, record_trace=True,
        )
        _plot_mid_r7_v2(demo_m, demo_nm, v2, use_seeds[0], n_neurons=net.n_neurons, label_prefix=label_prefix)
        _plot_v3_atlas_r7(receipt, v3, label_prefix=label_prefix)
        receipt["visualization"] = {k: _rel_fig_path(p) for k, p in (("V0", v0), ("V1", v1), ("V2", v2), ("V3", v3))}

    receipt["elapsed_s"] = float(time.perf_counter() - t0)
    if out_json is not None:
        out_json.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt
