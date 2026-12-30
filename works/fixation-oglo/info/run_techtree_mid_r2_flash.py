#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 2 (fixation flash, v1/v2)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r2_flash import LiteR2Params  # noqa: E402
from jomission.omission_techtree.mid_r2_flash import (  # noqa: E402
    MID_R2_DEV_SEEDS_10,
    MID_R2_V2_DEV_SEEDS_10,
    MID_R2_V2_PARAMS,
    run_mid_r2_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R2 flash qualification.")
    parser.add_argument("--version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--owner-authorized-mid-r2", action="store_true")
    args = parser.parse_args()

    if args.version == "v2":
        seeds = MID_R2_V2_DEV_SEEDS_10
        params = MID_R2_V2_PARAMS
        out_json = DATA_DIR / "techtree_mid_r2_flash_v2.json"
        fig_prefix = "mid_r2_v2"
        parent_commit = "fea8b7b6"
    else:
        seeds = MID_R2_DEV_SEEDS_10
        params = LiteR2Params()
        out_json = DATA_DIR / "techtree_mid_r2_flash_v1.json"
        fig_prefix = "mid_r2"
        parent_commit = "3fbcdfe6"

    res = run_mid_r2_qualification(
        seeds=seeds,
        params=params,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_mid_r2=args.owner_authorized_mid_r2,
        fig_prefix=fig_prefix,
        schema_version=args.version,
        parent_commit=parent_commit,
    )
    hf = res["arms"]["high_flash"]
    t20s = {
        a: (
            round(res["high_flash_metrics"]["areas"][a]["t20_ms"]["mean"], 2)
            if res["high_flash_metrics"]["areas"][a]["t20_ms"] is not None
            else None
        )
        for a in res["areas"]
    }
    print(
        f"MID_R2_{args.version.upper()}_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ_hf={hf['n_completed']}/10 err_hf={hf['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_high_flash']:.2f}Hz t20={t20s} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
