"""Bounded 8-seed development check for Lite R7 DMS (EGM-WM) on [14421..14428].

Does NOT consume reserved R7 qualification seeds [14441..14460].
Writes ``works/fixation-oglo/data/techtree_lite_r7_dms_devcheck_8.json``.

Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r6_fourglo import _pair_contrast
from jomission.omission_techtree.lite_r7_dms import (
    DMS_COND_NAMES,
    DMS_CONDITIONS,
    DMS_DEV_SEEDS_8,
    DMSParams,
    run_adexeph_dms_trial,
    validate_r7_dev_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = REPO_ROOT / "works/fixation-oglo/data/techtree_lite_r7_dms_devcheck_8.json"


def _seed_worker(args: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, dict[str, Any]]]:
    seed, p_dict = args
    net = build_adexeph_network("lite")
    p = DMSParams(**p_dict)
    out: dict[str, dict[str, Any]] = {}
    for cname, s_tok, t_tok, delay_steps, dist_tok, dist_off, alpha, stim_on, wm_on, comp_on in DMS_CONDITIONS:
        out[cname] = run_adexeph_dms_trial(
            net,
            seed=seed,
            sample_tok=s_tok,
            test_tok=t_tok,
            delay_steps=delay_steps,
            distractor_tok=dist_tok,
            distractor_offset_steps=dist_off,
            alpha=alpha,
            stim_on=stim_on,
            wm_enabled=wm_on,
            comp_enabled=comp_on,
            dms_params=p,
        )
    return seed, out


def main() -> None:
    t0 = time.perf_counter()
    seeds = validate_r7_dev_seeds(list(DMS_DEV_SEEDS_8))
    dms_params = DMSParams()
    p_dict = asdict(dms_params)

    # Exact repeat-run determinism check on seed[0], AA_D100
    net0 = build_adexeph_network("lite")
    rep_a = run_adexeph_dms_trial(net0, seed=seeds[0], sample_tok="A", test_tok="A", delay_steps=50, dms_params=dms_params)
    rep_b = run_adexeph_dms_trial(net0, seed=seeds[0], sample_tok="A", test_tok="A", delay_steps=50, dms_params=dms_params)
    repeat_diff = max(
        abs(rep_a["delay_m_wm_sel"] - rep_b["delay_m_wm_sel"]),
        abs(rep_a["test_d_match"] - rep_b["test_d_match"]),
        abs(rep_a["delta_px"] - rep_b["delta_px"]),
        abs(rep_a["err"] - rep_b["err"]),
    )

    ctx = multiprocessing.get_context("spawn")
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=8, mp_context=ctx) as ex:
        for s, out in ex.map(_seed_worker, [(s, p_dict) for s in seeds]):
            by_seed[s] = out

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed[s][cond][key]) for s in seeds]

    def mean_col(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed[s][c][key] for c in conds])) for s in seeds]

    match_d100 = ["AA_D100", "BB_D100", "CC_D100", "DD_D100"]
    nm_d100 = ["AB_D100", "BA_D100", "CD_D100", "DC_D100"]
    match_y_d100 = ["CC_D100", "DD_D100"]
    nm_y_d100 = ["CD_D100", "DC_D100"]
    match_dist = ["ACA_dist", "CAC_dist"]
    nm_dist = ["ACB_dist", "CAD_dist"]

    all_d100 = match_d100 + nm_d100
    all_dist = match_dist + nm_dist
    n_total = len(seeds) * len(DMS_COND_NAMES)
    n_done = sum(1 for s in seeds for c in DMS_COND_NAMES if by_seed[s][c]["completed"])
    total_aborts = sum(int(by_seed[s][c]["aborts"]) for s in seeds for c in DMS_COND_NAMES)
    all_finite = all(bool(by_seed[s][c]["all_finite"]) for s in seeds for c in DMS_COND_NAMES)
    max_r50 = max(float(by_seed[s][c]["max_r_50"]) for s in seeds for c in DMS_COND_NAMES if np.isfinite(by_seed[s][c]["max_r_50"]))
    max_rate = max(float(by_seed[s][c]["max_cell_rate_hz"]) for s in seeds for c in DMS_COND_NAMES)

    # Exact paired sign-flip contrasts (n=8 independent seeds)
    contrasts = {
        "delay_m_wm_sel_d100": _pair_contrast(mean_col(all_d100, "delay_m_wm_s"), [0.0] * len(seeds)),
        "delay_pfc_m_sel_d100": _pair_contrast(mean_col(all_d100, "delay_pfc_m_s"), mean_col(all_d100, "delay_pfc_m_other")),
        "comp_match_d100": _pair_contrast(mean_col(match_d100, "test_d_match"), mean_col(match_d100, "test_d_nonmatch")),
        "comp_nonmatch_d100": _pair_contrast(mean_col(nm_d100, "test_d_nonmatch"), mean_col(nm_d100, "test_d_match")),
        "pfc_s_choice_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "test_pfc_s_choice"), mean_col(match_d100, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_d100": _pair_contrast(mean_col(nm_d100, "delta_px"), mean_col(match_d100, "delta_px")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mean_col(nm_y_d100, "delta_px"), mean_col(match_y_d100, "delta_px")),
        "delta_px_nm_minus_m_d060": _pair_contrast(col("AB_D060", "delta_px"), col("AA_D060", "delta_px")),
        "delta_px_nm_minus_m_d180": _pair_contrast(col("AB_D180", "delta_px"), col("AA_D180", "delta_px")),
        "delay_m_wm_sel_dist": _pair_contrast(mean_col(all_dist, "delay_m_wm_s"), [0.0] * len(seeds)),
        "delta_px_nm_minus_m_dist": _pair_contrast(mean_col(nm_dist, "delta_px"), mean_col(match_dist, "delta_px")),
        "delta_px_nm_minus_m_nowm": _pair_contrast(col("NoWM_AB", "delta_px"), col("NoWM_AA", "delta_px")),
        "delta_px_nm_minus_m_nocomp": _pair_contrast(col("NoComp_AB", "delta_px"), col("NoComp_AA", "delta_px")),
        "delta_px_nm_minus_m_alpha0": _pair_contrast(col("Alpha0_AB", "delta_px"), col("Alpha0_AA", "delta_px")),
    }

    # Binary choice accuracy per seed (delta_px < 0 for Match, > 0 for Nonmatch)
    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = 0
        tot = 0
        for s in seeds:
            for c_m, c_n in zip(m_list, n_list):
                if by_seed[s][c_n]["delta_px"] > by_seed[s][c_m]["delta_px"]:
                    hits += 1
                tot += 1
        return float(hits) / max(1, tot)

    accuracy = {
        "d100_all_pairs": pair_acc(match_d100, nm_d100),
        "d100_y_ortho_pairs": pair_acc(match_y_d100, nm_y_d100),
        "d060_pair": pair_acc(["AA_D060"], ["AB_D060"]),
        "d180_pair": pair_acc(["AA_D180"], ["AB_D180"]),
        "dist_pairs": pair_acc(match_dist, nm_dist),
        "nowm_pair": pair_acc(["NoWM_AA"], ["NoWM_AB"]),
        "nocomp_pair": pair_acc(["NoComp_AA"], ["NoComp_AB"]),
        "alpha0_pair": pair_acc(["Alpha0_AA"], ["Alpha0_AB"]),
    }

    summaries = {}
    for c in DMS_COND_NAMES:
        summaries[c] = {
            "aborts": int(sum(int(by_seed[s][c]["aborts"]) for s in seeds)),
            "max_r_50": float(max(by_seed[s][c]["max_r_50"] for s in seeds)),
            "max_cell_rate_hz": float(max(by_seed[s][c]["max_cell_rate_hz"] for s in seeds)),
            "delay_m_wm_s_mean": float(np.mean(col(c, "delay_m_wm_s"))),
            "delay_m_wm_other_max": float(max(col(c, "delay_m_wm_other_max"))),
            "delay_pfc_m_sel_mean": float(np.mean(col(c, "delay_pfc_m_sel"))),
            "sample_d_max": float(max(col(c, "sample_d_max"))),
            "test_d_match_mean": float(np.mean(col(c, "test_d_match"))),
            "test_d_nonmatch_mean": float(np.mean(col(c, "test_d_nonmatch"))),
            "test_pfc_s_choice_mean": float(np.mean(col(c, "test_pfc_s_choice"))),
            "delta_px_mean": float(np.mean(col(c, "delta_px"))),
        }

    receipt = {
        "tag": "DEV_CHECK_R7_DMS",
        "author": "HN",
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(dms_params.g_om_pA),
        "seeds": seeds,
        "params": p_dict,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_done": n_done,
        "n_total": n_total,
        "total_aborts": total_aborts,
        "all_finite": all_finite,
        "max_r_50": max_r50,
        "max_cell_rate_hz": max_rate,
        "repeat_diff": repeat_diff,
        "nostim_max_m_wm": float(max(col("NoStim", "max_m_wm_all"))),
        "nostim_max_d": float(max(col("NoStim", "max_d_all"))),
        "nostim_u_tot": float(sum(col("NoStim", "pre_sample_u_tot"))),
        "d100_max_sample_d": float(max(summaries[c]["sample_d_max"] for c in all_d100)),
        "dist_max_m_wm_other": float(max(summaries[c]["delay_m_wm_other_max"] for c in all_dist)),
        "accuracy": accuracy,
        "contrasts": contrasts,
        "summaries": summaries,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} in {receipt['elapsed_s']:.1f}s")
    print(f"  done={n_done}/{n_total} aborts={total_aborts} max_r50={max_r50:.3f} max_Hz={max_rate:.1f} repeat_diff={repeat_diff}")
    print(f"  NoStim: max_m={receipt['nostim_max_m_wm']:.3f} max_d={receipt['nostim_max_d']:.3f} u_tot={receipt['nostim_u_tot']:.0f}")
    print(f"  D100 max_sample_d={receipt['d100_max_sample_d']:.3f} dist_max_m_other={receipt['dist_max_m_wm_other']:.3f}")
    for k, v in contrasts.items():
        print(f"  contrast {k:30s}: mean={v['mean']:+.4f} p_sf={v['p_sf_two_sided']:.4g} pos={v['n_pos']}/{v['n']}")
    print("  accuracy:", json.dumps(accuracy))


if __name__ == "__main__":
    main()
