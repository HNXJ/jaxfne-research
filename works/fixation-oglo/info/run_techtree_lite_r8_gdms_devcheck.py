"""Bounded 8-seed development check for Lite R8 GDMS (EGM-GWM) on [14501..14508].

Does NOT consume reserved R8 qualification seeds [14521..14540].
Writes ``works/fixation-oglo/data/techtree_lite_r8_gdms_devcheck_8.json``.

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
from jomission.omission_techtree.lite_r8_gdms import (
    GDMS_DEV_SEEDS_8,
    GDMS_QUAL_COND_NAMES,
    GDMS_QUAL_CONDITIONS,
    GDMSParams,
    run_adexeph_gdms_trial,
    validate_r8_dev_seeds,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
OUT_PATH = REPO_ROOT / "works/fixation-oglo/data/techtree_lite_r8_gdms_devcheck_8.json"


def _spearman_rank(x: list[float], y: list[float]) -> float:
    xr = np.argsort(np.argsort(np.asarray(x, dtype=np.float64))).astype(np.float64)
    yr = np.argsort(np.argsort(np.asarray(y, dtype=np.float64))).astype(np.float64)
    xr -= np.mean(xr)
    yr -= np.mean(yr)
    den = float(np.linalg.norm(xr) * np.linalg.norm(yr))
    return float(np.dot(xr, yr) / den) if den > 1e-12 else 0.0


def _worker(args: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, dict[str, Any]]]:
    seed, p_dict = args
    net = build_adexeph_network("lite")
    p = GDMSParams(**p_dict)
    out: dict[str, dict[str, Any]] = {}
    for cname, s_mix, t_mix, d_steps, dist_mix, dist_off, alpha, stim_on, wm_on, comp_on in GDMS_QUAL_CONDITIONS:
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
            gdms_params=p,
        )
    return seed, out


def main() -> None:
    t0 = time.perf_counter()
    seeds = validate_r8_dev_seeds(list(GDMS_DEV_SEEDS_8))
    p = GDMSParams()
    p_dict = asdict(p)

    net0 = build_adexeph_network("lite")
    ra = run_adexeph_gdms_trial(net0, seed=seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=p)
    rb = run_adexeph_gdms_trial(net0, seed=seeds[0], sample_mix={"C": 1.0}, test_mix={"C": 0.5, "D": 0.5}, gdms_params=p)
    repeat_diff = max(
        abs(ra["delay_cos_ret"] - rb["delay_cos_ret"]),
        abs(ra["test_d_diff"] - rb["test_d_diff"]),
        abs(ra["delta_px"] - rb["delta_px"]),
    )

    ctx = multiprocessing.get_context("spawn")
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        for s, out in ex.map(_worker, [(s, p_dict) for s in seeds]):
            by_seed[s] = out

    def col(cond: str, key: str) -> list[float]:
        return [float(by_seed[s][cond][key]) for s in seeds]

    def mcol(conds: list[str], key: str) -> list[float]:
        return [float(np.mean([by_seed[s][c][key] for c in conds])) for s in seeds]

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

    dpx_y_full = [a - b for a, b in zip(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px"))]
    dpx_y_nowm = [a - b for a, b in zip(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px"))]
    dpx_y_nocomp = [a - b for a, b in zip(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px"))]

    contrasts = {
        "comp_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_d_diff"), mcol(match_y, "test_d_diff")),
        "comp_ac_bd_minus_ac_ac": _pair_contrast(col("AC_BD", "test_d_diff"), col("AC_AC", "test_d_diff")),
        "pfc_s_choice_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "test_pfc_s_choice"), mcol(match_y, "test_pfc_s_choice")),
        "delta_px_nm_minus_m_y_d100": _pair_contrast(mcol(nm_y, "delta_px"), mcol(match_y, "delta_px")),
        "delta_px_nm_minus_m_y_nowm": _pair_contrast(mcol(nowm_n, "delta_px"), mcol(nowm_m, "delta_px")),
        "delta_px_nm_minus_m_y_nocomp": _pair_contrast(mcol(nocomp_n, "delta_px"), mcol(nocomp_m, "delta_px")),
        "ablation_y_nowm": _pair_contrast(dpx_y_full, dpx_y_nowm),
        "ablation_y_nocomp": _pair_contrast(dpx_y_full, dpx_y_nocomp),
        "delta_px_nm_minus_m_y_dist": _pair_contrast(col("CAD_dist", "delta_px"), col("CAC_dist", "delta_px")),
    }

    def pair_acc(m_list: list[str], n_list: list[str]) -> float:
        hits = sum(1 for s in seeds for cm, cn in zip(m_list, n_list) if by_seed[s][cn]["delta_px"] > by_seed[s][cm]["delta_px"])
        return float(hits) / max(1, len(seeds) * len(m_list))

    n_total = len(seeds) * len(GDMS_QUAL_COND_NAMES)
    n_done = sum(1 for s in seeds for c in GDMS_QUAL_COND_NAMES if by_seed[s][c]["completed"])
    total_aborts = sum(int(by_seed[s][c]["aborts"]) for s in seeds for c in GDMS_QUAL_COND_NAMES)
    all_finite = all(bool(by_seed[s][c]["all_finite"]) for s in seeds for c in GDMS_QUAL_COND_NAMES)
    max_r50 = max(float(by_seed[s][c]["max_r_50"]) for s in seeds for c in GDMS_QUAL_COND_NAMES if np.isfinite(by_seed[s][c]["max_r_50"]))
    max_rate = max(float(by_seed[s][c]["max_cell_rate_hz"]) for s in seeds for c in GDMS_QUAL_COND_NAMES)

    summaries = {
        c: {
            "aborts": int(sum(int(by_seed[s][c]["aborts"]) for s in seeds)),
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

    receipt = {
        "tag": "DEV_CHECK_R8_GDMS",
        "author": "HN",
        "empirical_omission_data_accessed": False,
        "g_om_pA": float(p.g_om_pA),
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
        "nostim_max_m_l2": float(max(col("NoStim", "max_m_l2_all"))),
        "nostim_max_d": float(max(col("NoStim", "max_d_all"))),
        "d100_max_sample_d": float(max(max(col(c, "sample_d_max")) for c in match_y + nm_y)),
        "dist_max_m_other": float(max(max(col(c, "delay_m_other_max")) for c in ("CAC_dist", "CAD_dist"))),
        "psychometric_lams": lams,
        "psychometric_d_diff": psych_d_diff,
        "psychometric_dpx": psych_dpx,
        "spearman_d_diff": rho_d_diff,
        "spearman_dpx": rho_dpx,
        "accuracy": {
            "y_ortho_acc": pair_acc(match_y, nm_y),
            "y_d060_acc": pair_acc(["CC_D060"], ["CD_D060"]),
            "y_d180_acc": pair_acc(["CC_D180"], ["CD_D180"]),
            "y_dist_acc": pair_acc(["CAC_dist"], ["CAD_dist"]),
            "y_nowm_acc": pair_acc(nowm_m, nowm_n),
            "y_nocomp_acc": pair_acc(nocomp_m, nocomp_n),
            "y_alpha0_acc": pair_acc(["Alpha0_CC"], ["Alpha0_CD"]),
        },
        "contrasts": contrasts,
        "summaries": summaries,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} in {receipt['elapsed_s']:.1f}s")
    print(f"  done={n_done}/{n_total} aborts={total_aborts} max_r50={max_r50:.3f} max_Hz={max_rate:.1f} repeat_diff={repeat_diff}")
    print(f"  NoStim: max_m_l2={receipt['nostim_max_m_l2']:.3f} max_d={receipt['nostim_max_d']:.3f} | D100 max_sample_d={receipt['d100_max_sample_d']:.3f} dist_max_m_other={receipt['dist_max_m_other']:.3f}")
    print(f"  psych d_diff: {[round(x, 3) for x in psych_d_diff]} (rho={rho_d_diff:.3f})")
    print(f"  psych dpx:    {[round(x, 4) for x in psych_dpx]} (rho={rho_dpx:.3f})")
    print(f"  AC_AC cos={summaries['AC_AC']['delay_cos_ret_mean']:.3f} m_l2={summaries['AC_AC']['delay_m_l2_mean']:.3f} d_diff={summaries['AC_AC']['test_d_diff_mean']:+.3f} | AC_BD d_diff={summaries['AC_BD']['test_d_diff_mean']:+.3f} | AC_C d_diff={summaries['AC_C']['test_d_diff_mean']:+.3f}")
    print("  accuracy:", json.dumps(receipt["accuracy"]))
    for k, v in contrasts.items():
        print(f"  contrast {k:32s}: mean={v['mean']:+.4f} p_sf={v['p_sf_two_sided']:.4g} pos={v['n_pos']}/{v['n']}")


if __name__ == "__main__":
    main()
