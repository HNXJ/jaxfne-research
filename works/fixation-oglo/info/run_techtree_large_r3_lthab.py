#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 3 (fixation longterm habituation)."""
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
from jomission.omission_techtree.large_r3_lthab import (  # noqa: E402
    LARGE_R3_AREA_LAG_STEPS,
    LARGE_R3_DEV_SEEDS_10,
    LARGE_R3_PARAMS,
    LARGE_R3_V2_DEV_SEEDS_20,
    LARGE_R3_V3_DEV_SEEDS_20,
    LARGE_R3_V3_PARAMS,
    LARGE_R3_V4_DEV_SEEDS_20,
    LARGE_R3_V4_PARAMS,
    LARGE_R3_V5_DEV_SEEDS_20,
    LARGE_R3_V5_PARAMS,
    LARGE_R3_V6_DEV_SEEDS_20,
    LARGE_R3_V6_PARAMS,
    run_large_r3_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R3 habituation qualification.")
    parser.add_argument("--owner-authorized-large-r3", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2", "v3", "v4", "v5", "v6"), default="v1")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    enable_xla_cache()
    if args.version == "v6":
        out_json = DATA_DIR / "techtree_large_r3_lthab_v6.json"
        seeds = LARGE_R3_V6_DEV_SEEDS_20
        params = LARGE_R3_V6_PARAMS
        parent_commit = "b7e0779a"
        fig_prefix = "large_r3_v6"
        schema_version = "v6"
    elif args.version == "v5":
        out_json = DATA_DIR / "techtree_large_r3_lthab_v5.json"
        seeds = LARGE_R3_V5_DEV_SEEDS_20
        params = LARGE_R3_V5_PARAMS
        parent_commit = "2cdc515a"
        fig_prefix = "large_r3_v5"
        schema_version = "v5"
    elif args.version == "v4":
        out_json = DATA_DIR / "techtree_large_r3_lthab_v4.json"
        seeds = LARGE_R3_V4_DEV_SEEDS_20
        params = LARGE_R3_V4_PARAMS
        parent_commit = "e2981308"
        fig_prefix = "large_r3_v4"
        schema_version = "v4"
    elif args.version == "v3":
        out_json = DATA_DIR / "techtree_large_r3_lthab_v3.json"
        seeds = LARGE_R3_V3_DEV_SEEDS_20
        params = LARGE_R3_V3_PARAMS
        parent_commit = "3175ef82"
        fig_prefix = "large_r3_v3"
        schema_version = "v3"
    elif args.version == "v2":
        out_json = DATA_DIR / "techtree_large_r3_lthab_v2.json"
        seeds = LARGE_R3_V2_DEV_SEEDS_20
        params = LARGE_R3_PARAMS
        parent_commit = "7cc18186"
        fig_prefix = "large_r3_v2"
        schema_version = "v2"
    else:
        out_json = DATA_DIR / "techtree_large_r3_lthab_v1.json"
        seeds = LARGE_R3_DEV_SEEDS_10
        params = LARGE_R3_PARAMS
        parent_commit = "e88f2424"
        fig_prefix = "large_r3"
        schema_version = "v1"

    res = run_large_r3_qualification(
        seeds=seeds,
        params=params,
        area_lag_steps=LARGE_R3_AREA_LAG_STEPS,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_large_r3=args.owner_authorized_large_r3,
        max_workers=args.max_workers,
        parent_commit=parent_commit,
        fig_prefix=fig_prefix,
        schema_version=schema_version,
    )
    print(
        f"LARGE_R3_{args.version.upper()}_DONE passed={res['passed']} "
        f"succ={res['arms']['hab_full']['n_completed']}/{len(seeds)} "
        f"err={res['arms']['hab_full']['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_hab_full']:.2f} "
        f"cache={res['xla_cache_enabled']} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
