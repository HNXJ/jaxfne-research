#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 4 Extra (10-area, N=450) — Rung 2 (fixation flash)."""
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
    parser = argparse.ArgumentParser(description="Run Tier 4 Extra R2 flash qualification.")
    parser.add_argument("--owner-authorized-extra-r2", action="store_true")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    # Enable XLA compilation cache before importing adexeph_tfne / jax.
    enable_xla_cache()
    from jomission.omission_techtree.extra_r2_flash import (
        EXTRA_R2_DEV_SEEDS_10,
        EXTRA_R2_PARAMS,
        run_extra_r2_qualification,
    )

    out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_extra_r2_flash_v1.json"
    res = run_extra_r2_qualification(
        seeds=EXTRA_R2_DEV_SEEDS_10,
        params=EXTRA_R2_PARAMS,
        fig_dir=args.fig_dir,
        out_json=out_json,
        owner_authorized_extra_r2=args.owner_authorized_extra_r2,
        parent_commit="7f4cb6d5",
    )
    print(
        f"EXTRA_R2_DONE passed={res['passed']} "
        f"succ_hf={res['arms']['high_flash']['n_completed']}/10 "
        f"err_hf={res['arms']['high_flash']['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_high_flash']:.2f} "
        f"cache={res['xla_cache_enabled']} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
