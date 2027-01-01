#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 4 Extra (10-area, N=450) — Rung 4 (fixation glo)."""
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

enable_xla_cache()

from jomission.omission_techtree.extra_r3_lthab import EXTRA_R3_AREA_LAG_STEPS  # noqa: E402
from jomission.omission_techtree.extra_r4_glo import (  # noqa: E402
    EXTRA_R4_DEV_SEEDS_10,
    EXTRA_R4_E_LAG_STEPS,
    EXTRA_R4_PARAMS,
    EXTRA_R4_V2_DEV_SEEDS_10,
    EXTRA_R4_V2_PARAMS,
    EXTRA_R4_V3_DEV_SEEDS_10,
    EXTRA_R4_V3_PARAMS,
    EXTRA_R4_V4_DEV_SEEDS_20,
    EXTRA_R4_V4_PARAMS,
    run_extra_r4_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 4 Extra R4 fixation GLO qualification.")
    parser.add_argument("--owner-authorized-extra-r4", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2", "v3", "v4"), default="v1")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    out_json = DATA_DIR / f"techtree_extra_r4_glo_{args.version}.json"
    ev_area_lag_steps = None
    if args.version == "v4":
        seeds = EXTRA_R4_V4_DEV_SEEDS_20
        params = EXTRA_R4_V4_PARAMS
        ev_area_lag_steps = dict(EXTRA_R3_AREA_LAG_STEPS)
        fig_prefix = "extra_r4_v4"
        parent_commit = "aff7d475"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_extra_r4_glo_v3.json"
    elif args.version == "v3":
        seeds = EXTRA_R4_V3_DEV_SEEDS_10
        params = EXTRA_R4_V3_PARAMS
        ev_area_lag_steps = dict(EXTRA_R3_AREA_LAG_STEPS)
        fig_prefix = "extra_r4_v3"
        parent_commit = "bc3f54ed"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_extra_r4_glo_v2.json"
    elif args.version == "v2":
        seeds = EXTRA_R4_V2_DEV_SEEDS_10
        params = EXTRA_R4_V2_PARAMS
        fig_prefix = "extra_r4_v2"
        parent_commit = "aee68dc0"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_extra_r4_glo_v1.json"
    else:
        seeds = EXTRA_R4_DEV_SEEDS_10
        params = EXTRA_R4_PARAMS
        fig_prefix = "extra_r4"
        parent_commit = "90ff87f9"
        parent_negative_receipt = None
    res = run_extra_r4_qualification(
        seeds=seeds,
        params=params,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_extra_r4=args.owner_authorized_extra_r4,
        max_workers=args.max_workers,
        fig_prefix=fig_prefix,
        parent_commit=parent_commit,
        e_lag_steps=EXTRA_R4_E_LAG_STEPS,
        ev_area_lag_steps=ev_area_lag_steps,
        schema_version=args.version,
        parent_negative_receipt=parent_negative_receipt,
    )
    f_arm = res["arms"]["full"]
    lo = {a: round(f_arm["contrasts"][a]["LO_mean"]["mean"], 3) for a in res["areas"]}
    go = {a: round(f_arm["contrasts"][a]["GO_mean"]["mean"], 3) for a in res["areas"]}
    print(
        f"EXTRA_R4_{args.version.upper()}_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"aborts={res['total_aborts']} leak={res['max_pre_p4_leak_hz']:.6f} "
        f"cache={res['xla_cache_enabled']} "
        f"yhat_A={f_arm['yhat_A_aaaa_minus_aaab']['mean']:.4f} "
        f"yhat_B={f_arm['yhat_B_aaab_minus_aaaa']['mean']:.4f} "
        f"e_B={f_arm['e_B_dev_minus_std']['mean']:.4f} "
        f"e_A={f_arm['e_A_dev_minus_std']['mean']:.4f} "
        f"LO={lo} GO={go} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
