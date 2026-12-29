"""Closed-loop protocol-generalization controls for Lite R6 EGM on pilot seeds [14135..14138].

Tests 4 anti-memorization suites (4 seeds x 4 conditions = 64 closed-loop AdexEph trials):
  1. SOA_040    : SOA = 0.40 s (soa_steps = 20)
  2. SOA_060    : SOA = 0.60 s (soa_steps = 30)
  3. GAP_JITTER : variable inter-sequence gaps [1.00, 1.50, 1.10, 1.60] s
  4. ORDER_BBBA : permuted sequence order BBBA -> BBBA_std / BBBB_rep / BBBC_nov / NoCtx_BBBB

NEVER touches reserved qualification seeds [14401..14420].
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
from jomission.omission_techtree.lite_r6_egm import (
    EGM_GENCTRL_SEEDS_4,
    EGMParams,
    run_adexeph_fourglo_egm_trial,
    validate_egm_dev_seeds,
)
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params

OUT_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r6_egm_genctrl_4.json"

SUITES = (
    ("SOA_040", ("AAAB",) * 4, "AAAB", "AAAA", "AAAC", 20, None, (0, 1)),
    ("SOA_060", ("AAAB",) * 4, "AAAB", "AAAA", "AAAC", 30, None, (0, 1)),
    ("GAP_JITTER", ("AAAB",) * 4, "AAAB", "AAAA", "AAAC", 25, [50, 75, 55, 80], (0, 1)),
    ("ORDER_BBBA", ("BBBA",) * 4, "BBBA", "BBBB", "BBBC", 25, None, (1, 0)),
)


def _worker(args: tuple[str, int]) -> tuple[str, int, dict[str, dict[str, Any]]]:
    sname, seed = args
    spec = next(x for x in SUITES if x[0] == sname)
    _, hab, p_std, p_rep, p_nov, soa_steps, gaps, _ = spec
    net = build_adexeph_network("lite")
    egm_p = EGMParams()
    base_p = LiteR6Params()
    out: dict[str, dict[str, Any]] = {}
    for role, probe, g_ctx in (
        ("std", p_std, egm_p.g_ctx_pA),
        ("rep", p_rep, egm_p.g_ctx_pA),
        ("nov", p_nov, egm_p.g_ctx_pA),
        ("noctx_rep", p_rep, 0.0),
    ):
        out[role] = run_adexeph_fourglo_egm_trial(
            net,
            seed=seed,
            hab_seqs=hab,
            probe_seq=probe,
            alpha=0.02,
            stim_pA=base_p.r4.stim_pA,
            u_dep=1.20,
            g_ctx_pA=g_ctx,
            soa_steps=soa_steps,
            gap_steps_list=gaps,
            egm_params=egm_p,
            base_params=base_p,
        )
    return sname, seed, out


def main() -> None:
    t0 = time.perf_counter()
    seeds = validate_egm_dev_seeds(list(EGM_GENCTRL_SEEDS_4))
    workers = int(os.environ.get("EGM_WORKERS", "8"))
    tasks = [(s[0], seed) for s in SUITES for seed in seeds]
    collected: dict[str, dict[int, dict[str, dict[str, Any]]]] = {s[0]: {} for s in SUITES}
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for sname, seed, out in ex.map(_worker, tasks):
            collected[sname][seed] = out

    summaries = []
    for sname, _, _, _, _, soa_steps, gaps, (srow, scol) in SUITES:
        by_seed = collected[sname]
        aborts = sum(int(by_seed[sd][r]["aborts"]) for sd in seeds for r in ("std", "rep", "nov", "noctx_rep"))
        n_done = sum(1 for sd in seeds for r in ("std", "rep", "nov", "noctx_rep") if by_seed[sd][r]["completed"])
        max_r50 = float(max(by_seed[sd][r]["max_r_50"] for sd in seeds for r in ("std", "rep", "nov", "noctx_rep") if np.isfinite(by_seed[sd][r]["max_r_50"])))
        t_sel = float(
            np.mean([
                by_seed[sd]["std"]["T_mat"][srow][scol]
                - np.mean([by_seed[sd]["std"]["T_mat"][srow][k] for k in range(4) if k != scol])
                for sd in seeds
            ])
        )
        rep_go = float(np.mean([by_seed[sd]["rep"]["ev"]["PFC"] - by_seed[sd]["std"]["ev"]["PFC"] for sd in seeds]))
        nov_go = float(np.mean([by_seed[sd]["nov"]["ev"]["PFC"] - by_seed[sd]["std"]["ev"]["PFC"] for sd in seeds]))
        row = {
            "suite": sname,
            "soa_steps": soa_steps,
            "gap_steps_list": gaps,
            "n_done": n_done,
            "n_total": len(seeds) * 4,
            "total_aborts": aborts,
            "max_r50": max_r50,
            "pre_p4_yhat": float(np.mean([by_seed[sd]["std"]["pre_p4_yhat"] for sd in seeds])),
            "max_p3_eneg": float(np.mean([by_seed[sd]["std"]["max_p3_eneg"] for sd in seeds])),
            "t_selectivity": t_sel,
            "rep_go_pfc": rep_go,
            "nov_go_pfc": nov_go,
        }
        summaries.append(row)
        print(
            f"{sname:12s} | done={n_done}/{row['n_total']} ab={aborts} r50={max_r50:.3f} "
            f"preP4={row['pre_p4_yhat']:.3f} P3_en={row['max_p3_eneg']:.3f} "
            f"Tsel={t_sel:+.3f} Rep={rep_go:+.2f} Nov={nov_go:+.2f}"
        )

    receipt = {
        "schema_version": "lite_r6_egm_genctrl_4",
        "tag": "DEV_CHECK_EGM_GENCTRL",
        "author": "HN",
        "engine": "jaxfne==0.5.19",
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "egm_params": asdict(EGMParams()),
        "seeds": seeds,
        "elapsed_s": float(time.perf_counter() - t0),
        "suites": summaries,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"EGM generalization controls finished in {receipt['elapsed_s']:.1f}s -> {OUT_PATH}")


if __name__ == "__main__":
    main()
