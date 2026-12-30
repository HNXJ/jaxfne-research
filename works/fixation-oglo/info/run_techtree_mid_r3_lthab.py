#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 3 (fixation longterm habituation, v1/v2/v3)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r3_lthab import (  # noqa: E402
    MID_R3_AREA_LAG_STEPS,
    MID_R3_DEV_SEEDS_10,
    MID_R3_PARAMS,
    MID_R3_V2_DEV_SEEDS_10,
    MID_R3_V2_PARAMS,
    MID_R3_V3_DEV_SEEDS_10,
    MID_R3_V3_PARAMS,
    run_mid_r3_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R3 longterm habituation qualification.")
    parser.add_argument("--version", choices=("v1", "v2", "v3"), default="v1")
    parser.add_argument("--owner-authorized-mid-r3", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    area_lag_steps = None
    if args.version == "v3":
        seeds = MID_R3_V3_DEV_SEEDS_10
        params = MID_R3_V3_PARAMS
        out_json = DATA_DIR / "techtree_mid_r3_lthab_v3.json"
        fig_prefix = "mid_r3_v3"
        parent_commit = "fb20a6d7"
        area_lag_steps = MID_R3_AREA_LAG_STEPS
    elif args.version == "v2":
        seeds = MID_R3_V2_DEV_SEEDS_10
        params = MID_R3_V2_PARAMS
        out_json = DATA_DIR / "techtree_mid_r3_lthab_v2.json"
        fig_prefix = "mid_r3_v2"
        parent_commit = "4d70c572"
    else:
        seeds = MID_R3_DEV_SEEDS_10
        params = MID_R3_PARAMS
        out_json = DATA_DIR / "techtree_mid_r3_lthab_v1.json"
        fig_prefix = "mid_r3"
        parent_commit = "82d52c02"

    res = run_mid_r3_qualification(
        seeds=seeds,
        params=params,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_mid_r3=args.owner_authorized_mid_r3,
        max_workers=args.max_workers,
        fig_prefix=fig_prefix,
        schema_version=args.version,
        parent_commit=parent_commit,
        area_lag_steps=area_lag_steps,
    )
    hf = res["arms"]["hab_full"]
    hdrop = {a: round(res["hab_full_metrics"]["areas"][a]["h_drop_hz"]["mean"], 2) for a in res["areas"]}
    rec = {a: round(res["hab_full_metrics"]["areas"][a]["rec_hz"]["mean"], 2) for a in res["areas"]}
    print(
        f"MID_R3_{args.version.upper()}_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ_hab={hf['n_completed']}/10 err_hab={hf['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_hab_full']:.2f}Hz h_drop={hdrop} rec={rec} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
