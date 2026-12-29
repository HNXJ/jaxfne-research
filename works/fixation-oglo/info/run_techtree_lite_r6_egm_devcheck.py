"""Bounded 8-seed closed-loop development check for Lite R6 EGM on [14393..14400].

Retains V1(M) afferent (tau_r_ctx_s=0.08 s, g_ctx_pA=240.0 pA).
Does NOT touch reserved qualification seeds [14401..14420] or unlock R7.
Author: HN
"""
from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r1_fixation import _exact_sign_flip_p
from jomission.omission_techtree.lite_r6_egm import (
    EGM_DEV_SEEDS_8,
    EGMParams,
    run_adexeph_fourglo_egm_trial,
    validate_egm_dev_seeds,
)
from jomission.omission_techtree.lite_r6_fourglo import (
    FOURGLO_CONDITIONS,
    FOURGLO_COND_NAMES,
    LiteR6Params,
)

OUT_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r6_egm_devcheck_8.json"


def _worker(seed: int) -> tuple[int, dict[str, dict[str, Any]]]:
    net = build_adexeph_network("lite")
    egm_p = EGMParams()
    base_p = LiteR6Params()
    out: dict[str, dict[str, Any]] = {}
    for cname, hab, probe, alpha, stim_on, u_dep, g_ctx_on in FOURGLO_CONDITIONS:
        out[cname] = run_adexeph_fourglo_egm_trial(
            net,
            seed=seed,
            hab_seqs=hab,
            probe_seq=probe,
            alpha=alpha,
            stim_pA=base_p.r4.stim_pA if stim_on else 0.0,
            u_dep=u_dep,
            g_ctx_pA=egm_p.g_ctx_pA if g_ctx_on else 0.0,
            egm_params=egm_p,
            base_params=base_p,
        )
    return seed, out


def _pair(a: list[float], b: list[float]) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if not np.all(np.isfinite(diffs)):
        return {"mean": float("nan"), "p_sf": float("nan"), "n_pos": int(np.sum(diffs > 0.0)), "n": int(diffs.size)}
    return {
        "mean": float(np.mean(diffs)),
        "p_sf": float(_exact_sign_flip_p(diffs.tolist())),
        "n_pos": int(np.sum(diffs > 0.0)),
        "n": int(diffs.size),
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = validate_egm_dev_seeds(list(EGM_DEV_SEEDS_8))
    workers = int(os.environ.get("EGM_WORKERS", "8"))
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for s, out in ex.map(_worker, seeds):
            by_seed[s] = out

    def col(c: str, k: str, sub: str | None = None) -> list[float]:
        return [float(by_seed[s][c][k][sub]) if sub is not None else float(by_seed[s][c][k]) for s in seeds]

    aborts = {
        c: int(sum(int(by_seed[s][c]["aborts"]) for s in seeds))
        for c in FOURGLO_COND_NAMES
        if any(int(by_seed[s][c]["aborts"]) > 0 for s in seeds)
    }
    n_done = sum(1 for s in seeds for c in FOURGLO_COND_NAMES if by_seed[s][c]["completed"])
    n_total = len(seeds) * len(FOURGLO_CONDITIONS)
    max_r50 = float(max(by_seed[s][c]["max_r_50"] for s in seeds for c in FOURGLO_COND_NAMES if np.isfinite(by_seed[s][c]["max_r_50"])))
    max_rate = float(max(by_seed[s][c]["max_cell_rate_hz"] for s in seeds for c in FOURGLO_COND_NAMES))
    t_ab = [float(by_seed[s]["AAAB_std"]["T_mat"][0][1]) for s in seeds]
    t_off = [float(np.mean([by_seed[s]["AAAB_std"]["T_mat"][0][k] for k in (0, 2, 3)])) for s in seeds]
    t_ns = [float(by_seed[s]["NoStim"]["T_mat"][0][1]) for s in seeds]

    contrasts = {
        "expch_lo_v1_ch": _pair(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch")),
        "expch_lo_sstd_abl": _pair(
            [a - b for a, b in zip(col("AAAB_std", "v1_ch"), col("AAAA_rep_go", "v1_ch"))],
            [a - b for a, b in zip(col("NoSTD_AAAB_std", "v1_ch"), col("NoSTD_AAAA_rep_go", "v1_ch"))],
        ),
        "pure_ssa_v1_ch": _pair(col("DCBA_ms", "v1_ch"), col("AAAA_rep_go", "v1_ch")),
        "t_selectivity": _pair(t_ab, t_off),
        "t_vs_nostim": _pair(t_ab, t_ns),
        "rep_go_pfc": _pair(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC")),
        "rep_go_ctx_abl": _pair(
            [a - b for a, b in zip(col("AAAA_rep_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
            [a - b for a, b in zip(col("NoCtx_AAAA_rep_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
        ),
        "nov_go_pfc": _pair(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC")),
        "nov_go_ctx_abl": _pair(
            [a - b for a, b in zip(col("AAAC_nov_go", "ev", "PFC"), col("AAAB_std", "ev", "PFC"))],
            [a - b for a, b in zip(col("NoCtx_AAAC_nov_go", "ev", "PFC"), col("NoCtx_AAAB_std", "ev", "PFC"))],
        ),
    }

    receipt = {
        "schema_version": "lite_r6_egm_devcheck_8",
        "tag": "DEV_CHECK_EGM",
        "author": "HN",
        "engine": "jaxfne==0.5.19",
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "egm_params": asdict(EGMParams()),
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "closure": {
            "n_done": n_done,
            "n_total": n_total,
            "total_aborts": sum(aborts.values()),
            "aborts_by_cond": aborts,
            "max_r50": max_r50,
            "max_rate_hz": max_rate,
            "nostim_yh_max_ev": float(np.mean(col("NoStim", "yhat_max_ev"))),
            "nostim_e_sum_ev": float(np.mean(col("NoStim", "eprev_sum_ev"))),
            "aaab_pre_p4_yhat": float(np.mean(col("AAAB_std", "pre_p4_yhat"))),
            "aaab_max_p3_eneg": float(np.mean(col("AAAB_std", "max_p3_eneg"))),
            "aaab_e_sum_ev": float(np.mean(col("AAAB_std", "eprev_sum_ev"))),
            "aaaa_e_sum_ev": float(np.mean(col("AAAA_rep_go", "eprev_sum_ev"))),
            "aaac_e_sum_ev": float(np.mean(col("AAAC_nov_go", "eprev_sum_ev"))),
        },
        "contrasts": contrasts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    cl = receipt["closure"]
    print(f"EGM 8-seed dev check finished in {receipt['elapsed_s']:.1f}s -> {OUT_PATH}")
    print(f"  done={n_done}/{n_total} ab={cl['total_aborts']} {aborts} r50={max_r50:.3f} rate={max_rate:.1f}")
    print(
        f"  NS_yh={cl['nostim_yh_max_ev']:.4f} NS_e={cl['nostim_e_sum_ev']:.4f} "
        f"preP4={cl['aaab_pre_p4_yhat']:.3f} P3_en={cl['aaab_max_p3_eneg']:.3f} "
        f"e_sum(AB/AA/AC)={cl['aaab_e_sum_ev']:.3f}/{cl['aaaa_e_sum_ev']:.3f}/{cl['aaac_e_sum_ev']:.3f}"
    )
    for k, v in contrasts.items():
        print(f"  {k:20s}: mean={v['mean']:+.3f} p_sf={v['p_sf']:.5f} n_pos={v['n_pos']}/{v['n']}")


if __name__ == "__main__":
    main()
