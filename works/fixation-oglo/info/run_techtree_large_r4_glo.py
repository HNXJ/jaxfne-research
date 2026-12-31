#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 4 (fixation glo)."""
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
from jomission.omission_techtree.large_r4_glo import (  # noqa: E402
    LARGE_R4_DEV_SEEDS_10,
    LARGE_R4_PARAMS,
    LARGE_R4_V2_DEV_SEEDS_10,
    LARGE_R4_V2_E_LAG_STEPS,
    run_large_r4_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R4 fixation GLO qualification.")
    parser.add_argument("--owner-authorized-large-r4", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    enable_xla_cache()
    if args.version == "v2":
        out_json = DATA_DIR / "techtree_large_r4_glo_v2.json"
        seeds = LARGE_R4_V2_DEV_SEEDS_10
        params = LARGE_R4_PARAMS
        e_lag_steps = LARGE_R4_V2_E_LAG_STEPS
        parent_commit = "6404b4d5"
        fig_prefix = "large_r4_v2"
        schema_version = "v2"
    else:
        out_json = DATA_DIR / "techtree_large_r4_glo_v1.json"
        seeds = LARGE_R4_DEV_SEEDS_10
        params = LARGE_R4_PARAMS
        e_lag_steps = 0
        parent_commit = "bcc35f93"
        fig_prefix = "large_r4"
        schema_version = "v1"
    res = run_large_r4_qualification(
        seeds=seeds,
        params=params,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_large_r4=args.owner_authorized_large_r4,
        max_workers=args.max_workers,
        fig_prefix=fig_prefix,
        parent_commit=parent_commit,
        e_lag_steps=e_lag_steps,
        schema_version=schema_version,
    )
    f_arm = res["arms"]["full"]
    lo = {a: round(f_arm["contrasts"][a]["LO_mean"]["mean"], 3) for a in res["areas"]}
    go = {a: round(f_arm["contrasts"][a]["GO_mean"]["mean"], 3) for a in res["areas"]}
    print(
        f"LARGE_R4_{args.version.upper()}_DONE passed={res['passed']} all_finite={res['all_finite']} "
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
