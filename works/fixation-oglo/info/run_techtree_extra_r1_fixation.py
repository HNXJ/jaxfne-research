#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 4 Extra (10-area, N=450) — Rung 1 (fixation task)."""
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

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 4 Extra R1 fixation qualification.")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--owner-authorized-extra-r1", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    # Enable XLA compilation cache before importing adexeph_tfne / jax.
    enable_xla_cache()
    from jomission.omission_techtree.extra_r1_fixation import (
        EXTRA_R1_DEV_SEEDS_10,
        EXTRA_R1_V2_DEV_SEEDS_10,
        EXTRA_R1_V2_PARAMS,
        run_extra_r1_qualification,
    )
    from jomission.omission_techtree.lite_r1_fixation import LiteR1Params

    if args.version == "v2":
        seeds = EXTRA_R1_V2_DEV_SEEDS_10
        params = EXTRA_R1_V2_PARAMS
        default_json = DATA_DIR / "techtree_extra_r1_fixation_v2.json"
        parent_commit = "76a1d59e"
        fig_prefix = "extra_r1_v2"
        schema = "techtree_extra_r1_fixation_v2"
        label_prefix = "Extra R1 v2"
    else:
        seeds = EXTRA_R1_DEV_SEEDS_10
        params = LiteR1Params()
        default_json = DATA_DIR / "techtree_extra_r1_fixation_v1.json"
        parent_commit = "7558f829"
        fig_prefix = "extra_r1"
        schema = "techtree_extra_r1_fixation_v1"
        label_prefix = "Extra R1"

    out_json = args.out_json if args.out_json is not None else default_json
    res = run_extra_r1_qualification(
        seeds=seeds,
        params=params,
        fig_dir=args.fig_dir,
        out_json=out_json,
        owner_authorized_extra_r1=args.owner_authorized_extra_r1,
        parent_commit=parent_commit,
        fig_prefix=fig_prefix,
        schema=schema,
        label_prefix=label_prefix,
    )
    print(
        f"EXTRA_R1_{args.version.upper()}_DONE passed={res['passed']} "
        f"succ={res['arms']['adexeph_alpha002']['n_completed']}/10 "
        f"err={res['arms']['adexeph_alpha002']['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_alpha002']:.2f} "
        f"dt005_ok={res['dt_005_check']['completed']} "
        f"cache={res['xla_cache_enabled']} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
