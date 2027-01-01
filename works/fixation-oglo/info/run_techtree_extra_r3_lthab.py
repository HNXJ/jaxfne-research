#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 4 Extra (10-area, N=450) — Rung 3 (fixation longterm habituation)."""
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
    parser = argparse.ArgumentParser(description="Run Tier 4 Extra R3 habituation qualification.")
    parser.add_argument("--owner-authorized-extra-r3", action="store_true")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    # Enable XLA compilation cache before importing adexeph_tfne / jax.
    enable_xla_cache()
    from jomission.omission_techtree.extra_r3_lthab import (
        EXTRA_R3_AREA_LAG_STEPS,
        EXTRA_R3_DEV_SEEDS_20,
        EXTRA_R3_PARAMS,
        run_extra_r3_qualification,
    )

    out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_extra_r3_lthab_v1.json"
    res = run_extra_r3_qualification(
        seeds=EXTRA_R3_DEV_SEEDS_20,
        params=EXTRA_R3_PARAMS,
        area_lag_steps=EXTRA_R3_AREA_LAG_STEPS,
        fig_dir=args.fig_dir,
        out_json=out_json,
        owner_authorized_extra_r3=args.owner_authorized_extra_r3,
        max_workers=args.max_workers,
        parent_commit="3950cd95",
        fig_prefix="extra_r3",
        schema_version="v1",
    )
    print(
        f"EXTRA_R3_V1_DONE passed={res['passed']} "
        f"succ={res['arms']['hab_full']['n_completed']}/{len(EXTRA_R3_DEV_SEEDS_20)} "
        f"err={res['arms']['hab_full']['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_hab_full']:.2f} "
        f"aborts={res['pref1_leakage_g1']['total_aborts']} "
        f"cache={res['xla_cache_enabled']} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
