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
    MID_R7_V2_DEV_SEEDS_20,
    MID_R7_V2_PARAMS,
    run_mid_r7_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R7 DMS qualification.")
    parser.add_argument("--owner-authorized-mid-r7", action="store_true")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    if args.version == "v2":
        out_json = DATA_DIR / "techtree_mid_r7_dms_v2.json"
        seeds = MID_R7_V2_DEV_SEEDS_20
        dms_params = MID_R7_V2_PARAMS
        parent_commit = "6aa5c9b9"
        fig_prefix = "mid_r7_v2"
        schema_version = "mid_r7_dms_v2"
        label_prefix = "Mid R7 v2 (g_wm=25 pA)"
        v0_subtitle = "Single-delta vs v1: g_wm_pA 45.0 -> 25.0 pA (g_choice=160.0 pA, zero omissions g_om=0)"
    else:
        out_json = DATA_DIR / "techtree_mid_r7_dms_v1.json"
        seeds = MID_R7_DEV_SEEDS_20
        dms_params = MID_R7_PARAMS
        parent_commit = "7b1b747d"
        fig_prefix = "mid_r7"
        schema_version = "mid_r7_dms_v1"
        label_prefix = "Mid R7 (EGM-WM Dwell-Schmitt)"
        v0_subtitle = "Frozen DMS_V3_PARAMS (Lite R7 v3): V1(M) afferent · dwell-Schmitt · tau_wm=6.0 s · zero omissions (g_om=0)"

    res = run_mid_r7_qualification(
        seeds=seeds,
        fig_dir=FIG_DIR,
        out_json=out_json,
        dms_params=dms_params,
        max_workers=args.max_workers,
        owner_authorized_mid_r7=args.owner_authorized_mid_r7,
        parent_commit=parent_commit,
        fig_prefix=fig_prefix,
        schema_version=schema_version,
        label_prefix=label_prefix,
        v0_subtitle=v0_subtitle,
    )
    print(
        f"MID_R7_{args.version.upper()}_DONE passed={res['passed']} done={res['n_done']}/{res['n_total']} "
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
