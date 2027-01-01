#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 4 (fixation glo)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r4_glo import (  # noqa: E402
    MID_R4_DEV_SEEDS_10,
    MID_R4_PARAMS,
    run_mid_r4_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R4 fixation GLO qualification.")
    parser.add_argument("--owner-authorized-mid-r4", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    out_json = DATA_DIR / "techtree_mid_r4_glo_v1.json"
    res = run_mid_r4_qualification(
        seeds=MID_R4_DEV_SEEDS_10,
        params=MID_R4_PARAMS,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_mid_r4=args.owner_authorized_mid_r4,
        max_workers=args.max_workers,
        fig_prefix="mid_r4",
        parent_commit="a086fc36",
    )
    f_arm = res["arms"]["full"]
    lo = {a: round(f_arm["contrasts"][a]["LO_mean"]["mean"], 3) for a in res["areas"]}
    go = {a: round(f_arm["contrasts"][a]["GO_mean"]["mean"], 3) for a in res["areas"]}
    print(
        f"MID_R4_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"aborts={res['total_aborts']} leak={res['max_pre_p4_leak_hz']:.6f} "
        f"yhat_A={f_arm['yhat_A_aaaa_minus_aaab']['mean']:.4f} "
        f"yhat_B={f_arm['yhat_B_aaab_minus_aaaa']['mean']:.4f} "
        f"e_B={f_arm['e_B_dev_minus_std']['mean']:.4f} "
        f"e_A={f_arm['e_A_dev_minus_std']['mean']:.4f} "
        f"LO={lo} GO={go} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
