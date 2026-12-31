#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 6 (fixation fourglo EGM)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.harness.compile_cache import enable_xla_cache  # noqa: E402
from jomission.omission_techtree.large_r6_egm import (  # noqa: E402
    LARGE_R6_BASE_PARAMS,
    LARGE_R6_DEV_SEEDS_20,
    LARGE_R6_EGM_PARAMS,
    LARGE_R6_V2_BASE_PARAMS,
    LARGE_R6_V2_DEV_SEEDS_20,
    LARGE_R6_V3_BASE_PARAMS,
    LARGE_R6_V3_DEV_SEEDS_20,
    LARGE_R6_V4_BASE_PARAMS,
    LARGE_R6_V4_DEV_SEEDS_20,
    LARGE_R6_V5_BASE_PARAMS,
    LARGE_R6_V5_DEV_SEEDS_40,
    run_large_r6_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R6 FourGLO EGM qualification.")
    parser.add_argument("--version", choices=("v1", "v2", "v3", "v4", "v5"), default="v1")
    parser.add_argument("--owner-authorized-large-r6", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    enable_xla_cache()
    if args.version == "v5":
        seeds = LARGE_R6_V5_DEV_SEEDS_40
        base_params = LARGE_R6_V5_BASE_PARAMS
        out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r6_fourglo_v5.json"
        fig_prefix = "large_r6_v5"
        parent_commit = "fce0ee02"
        schema_version = "large_r6_fourglo_v5"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_large_r6_fourglo_v4.json"
    elif args.version == "v4":
        seeds = LARGE_R6_V4_DEV_SEEDS_20
        base_params = LARGE_R6_V4_BASE_PARAMS
        out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r6_fourglo_v4.json"
        fig_prefix = "large_r6_v4"
        parent_commit = "64b64157"
        schema_version = "large_r6_fourglo_v4"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_large_r6_fourglo_v3.json"
    elif args.version == "v3":
        seeds = LARGE_R6_V3_DEV_SEEDS_20
        base_params = LARGE_R6_V3_BASE_PARAMS
        out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r6_fourglo_v3.json"
        fig_prefix = "large_r6_v3"
        parent_commit = "aa012727"
        schema_version = "large_r6_fourglo_v3"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_large_r6_fourglo_v2.json"
    elif args.version == "v2":
        seeds = LARGE_R6_V2_DEV_SEEDS_20
        base_params = LARGE_R6_V2_BASE_PARAMS
        out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r6_fourglo_v2.json"
        fig_prefix = "large_r6_v2"
        parent_commit = "cb31d105"
        schema_version = "large_r6_fourglo_v2"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_large_r6_fourglo_v1.json"
    else:
        seeds = LARGE_R6_DEV_SEEDS_20
        base_params = LARGE_R6_BASE_PARAMS
        out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r6_fourglo_v1.json"
        fig_prefix = "large_r6"
        parent_commit = "5c2de641"
        schema_version = "large_r6_fourglo_v1"
        parent_negative_receipt = None

    res = run_large_r6_qualification(
        seeds=seeds,
        fig_dir=args.fig_dir,
        out_json=out_json,
        egm_params=LARGE_R6_EGM_PARAMS,
        base_params=base_params,
        max_workers=args.max_workers,
        owner_authorized_large_r6=args.owner_authorized_large_r6,
        parent_commit=parent_commit,
        fig_prefix=fig_prefix,
        schema_version=schema_version,
        parent_negative_receipt=parent_negative_receipt,
    )
    c = res["contrasts"]
    cl = res["closure"]
    print(
        f"LARGE_R6_{args.version.upper()}_DONE passed={res['passed']} done={cl['n_01_done']}/{cl['n_01_total']} "
        f"aborts={cl['total_aborts_01']} max_r50={cl['max_r50_01']:.4f} "
        f"max_rate={cl['max_rate_01_hz']:.2f} cache={res['xla_cache_enabled']} "
        f"mg={res['r1_motor_gain']:.2f} kd={res['r1_kd_sens_pA']:.1f} "
        f"LO={c['expch_lo_v1_ch']['mean']:.3f}(p={c['expch_lo_v1_ch']['p_sf_two_sided']:.5f}) "
        f"SSA={c['pure_ssa_v1_ch']['mean']:.3f} "
        f"T_sel={c['t_selectivity_aaab']['mean']:.4f} "
        f"Rep={c['rep_go_pfc']['mean']:.3f}(p={c['rep_go_pfc']['p_sf_two_sided']:.5f}) "
        f"Nov={c['nov_go_pfc']['mean']:.3f}(p={c['nov_go_pfc']['p_sf_two_sided']:.5f}) "
        f"dt005={cl['n_005_done']}/{cl['n_005_total']}(ab={cl['total_aborts_005']}) "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
