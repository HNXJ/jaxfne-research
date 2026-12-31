#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 7 (fixation dms)."""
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

from jomission.omission_techtree.mid_r7_dms import (  # noqa: E402
    MID_R7_DEV_SEEDS_20,
    MID_R7_PARAMS,
    run_mid_r7_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R7 DMS qualification.")
    parser.add_argument("--owner-authorized-mid-r7", action="store_true")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    out_json = DATA_DIR / "techtree_mid_r7_dms_v1.json"
    res = run_mid_r7_qualification(
        seeds=MID_R7_DEV_SEEDS_20,
        fig_dir=FIG_DIR,
        out_json=out_json,
        dms_params=MID_R7_PARAMS,
        max_workers=args.max_workers,
        owner_authorized_mid_r7=args.owner_authorized_mid_r7,
        parent_commit="7b1b747d",
    )
    print(
        f"MID_R7_DONE passed={res['passed']} done={res['n_done']}/{res['n_total']} "
        f"aborts={res['total_aborts']} max_r50={res['max_r_50']:.4f} "
        f"max_rate={res['max_cell_rate_hz']:.2f} "
        f"y_acc={res['accuracy']['y_ortho_acc']:.3f} "
        f"wm_d100={res['contrasts']['delay_m_wm_sel_d100']['mean']:.4f} "
        f"wm_dist={res['contrasts']['delay_m_wm_sel_dist']['mean']:.4f} "
        f"dt005={res['dt005']['n_done']}/{res['dt005']['n_total']}(ab={res['dt005']['total_aborts']}) "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
