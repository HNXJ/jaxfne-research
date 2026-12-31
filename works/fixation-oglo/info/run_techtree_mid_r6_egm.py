#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 6 (fixation fourglo EGM)."""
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

from jomission.omission_techtree.mid_r6_egm import (  # noqa: E402
    MID_R6_DEV_SEEDS_20,
    MID_R6_EGM_PARAMS,
    run_mid_r6_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R6 FourGLO EGM qualification.")
    parser.add_argument("--owner-authorized-mid-r6", action="store_true")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    out_json = DATA_DIR / "techtree_mid_r6_fourglo_v1.json"
    res = run_mid_r6_qualification(
        seeds=MID_R6_DEV_SEEDS_20,
        fig_dir=FIG_DIR,
        out_json=out_json,
        egm_params=MID_R6_EGM_PARAMS,
        max_workers=args.max_workers,
        owner_authorized_mid_r6=args.owner_authorized_mid_r6,
        parent_commit="6efdbf01",
    )
    c = res["contrasts"]
    cl = res["closure"]
    print(
        f"MID_R6_DONE passed={res['passed']} done={cl['n_01_done']}/{cl['n_01_total']} "
        f"aborts={cl['total_aborts_01']} max_r50={cl['max_r50_01']:.4f} "
        f"max_rate={cl['max_rate_01_hz']:.2f} "
        f"LO={c['expch_lo_v1_ch']['mean']:.3f}(p={c['expch_lo_v1_ch']['p_sf_two_sided']:.5f}) "
        f"SSA={c['pure_ssa_v1_ch']['mean']:.3f} "
        f"T_sel={c['t_selectivity_aaab']['mean']:.4f} "
        f"Rep={c['rep_go_pfc']['mean']:.3f}(p={c['rep_go_pfc']['p_sf_two_sided']:.5f}) "
        f"Nov={c['nov_go_pfc']['mean']:.3f}(p={c['nov_go_pfc']['p_sf_two_sided']:.5f}) "
        f"dt005={cl['n_005_done']}/{cl['n_005_total']}(ab={cl['total_aborts_005']}) "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
