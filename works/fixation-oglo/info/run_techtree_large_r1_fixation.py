#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 1 (fixation task)."""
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
from jomission.omission_techtree.large_r1_fixation import (  # noqa: E402
    LARGE_R1_DEV_SEEDS_10,
    run_large_r1_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R1 fixation qualification.")
    parser.add_argument("--owner-authorized-large-r1", action="store_true")
    args = parser.parse_args()

    enable_xla_cache()
    out_json = DATA_DIR / "techtree_large_r1_fixation_v1.json"
    res = run_large_r1_qualification(
        seeds=LARGE_R1_DEV_SEEDS_10,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_large_r1=args.owner_authorized_large_r1,
        parent_commit="b8c85713",
    )
    print(
        f"LARGE_R1_DONE passed={res['passed']} "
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
