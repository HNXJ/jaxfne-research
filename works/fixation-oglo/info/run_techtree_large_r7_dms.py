#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 3 Large (7-area, N=315) — Rung 7 (fixation dms)."""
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
from jomission.omission_techtree.large_r7_dms import (  # noqa: E402
    LARGE_R7_BASE_PARAMS,
    LARGE_R7_DEV_SEEDS_20,
    LARGE_R7_PARAMS,
    run_large_r7_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 3 Large R7 DMS qualification.")
    parser.add_argument("--version", choices=("v1",), default="v1")
    parser.add_argument("--owner-authorized-large-r7", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()

    enable_xla_cache()
    out_json = args.out_json if args.out_json is not None else DATA_DIR / "techtree_large_r7_dms_v1.json"
    res = run_large_r7_qualification(
        seeds=LARGE_R7_DEV_SEEDS_20,
        fig_dir=args.fig_dir,
        out_json=out_json,
        dms_params=LARGE_R7_PARAMS,
        base_params=LARGE_R7_BASE_PARAMS,
        max_workers=args.max_workers,
        owner_authorized_large_r7=args.owner_authorized_large_r7,
        parent_commit="c7f0e3fc",
        fig_prefix="large_r7_v1",
        schema_version="large_r7_dms_v1",
        label_prefix="Large R7 v1 (EGM-WM, g_wm=25 pA)",
    )
    print(
        f"LARGE_R7_{args.version.upper()}_DONE passed={res['passed']} done={res['n_done']}/{res['n_total']} "
        f"aborts={res['total_aborts']} max_r50={res['max_r_50']:.4f} "
        f"max_rate={res['max_cell_rate_hz']:.2f} cache={res['xla_cache_enabled']} "
        f"mg={res['r1_motor_gain']:.2f} kd={res['r1_kd_sens_pA']:.1f} g_wm={res['params']['g_wm_pA']:.1f} "
        f"y_acc={res['accuracy']['y_ortho_acc']:.3f} "
        f"wm_d100={res['contrasts']['delay_m_wm_sel_d100']['mean']:.4f} "
        f"wm_dist={res['contrasts']['delay_m_wm_sel_dist']['mean']:.4f} "
        f"dt005={res['dt005']['n_done']}/{res['dt005']['n_total']}(ab={res['dt005']['total_aborts']}) "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
