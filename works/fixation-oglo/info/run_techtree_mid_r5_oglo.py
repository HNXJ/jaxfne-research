#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 5 (fixation oglo)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r5_oglo import (  # noqa: E402
    MID_R5_DEV_SEEDS_10,
    MID_R5_PARAMS,
    MID_R5_V2_DEV_SEEDS_20,
    run_mid_r5_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R5 fixation OGLO qualification.")
    parser.add_argument("--version", choices=("v1", "v2"), default="v2")
    parser.add_argument("--owner-authorized-mid-r5", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    if args.version == "v2":
        seeds = MID_R5_V2_DEV_SEEDS_20
        out_json = DATA_DIR / "techtree_mid_r5_oglo_v2.json"
        fig_prefix = "mid_r5_v2"
        parent_commit = "450294d0"
        schema_name = "techtree_mid_r5_oglo_v2"
        parent_negative_receipt = "works/fixation-oglo/data/techtree_mid_r5_oglo_v1.json"
        n_dt005_seeds = 6
    else:
        seeds = MID_R5_DEV_SEEDS_10
        out_json = DATA_DIR / "techtree_mid_r5_oglo_v1.json"
        fig_prefix = "mid_r5"
        parent_commit = "a0eb6571"
        schema_name = "techtree_mid_r5_oglo_v1"
        parent_negative_receipt = None
        n_dt005_seeds = 3

    res = run_mid_r5_qualification(
        seeds=seeds,
        params=MID_R5_PARAMS,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_mid_r5=args.owner_authorized_mid_r5,
        max_workers=args.max_workers,
        n_dt005_seeds=n_dt005_seeds,
        fig_prefix=fig_prefix,
        parent_commit=parent_commit,
        schema_name=schema_name,
        parent_negative_receipt=parent_negative_receipt,
    )
    c = res["contrasts"]
    print(
        f"MID_R5_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"aborts={res['total_aborts']} leak={res['max_pre_p4_leak_hz']:.6f} "
        f"pt_AO={res['conditions']['AAAA_omit']['p_temp_om_mean']['mean']:.4f} "
        f"pt_BO={res['conditions']['AAAB_omit']['p_temp_om_mean']['mean']:.4f} "
        f"pt_NS={res['conditions']['NoStim']['p_temp_om_mean']['mean']:.4f} "
        f"AO_NS={c['pfc_aaaa_omit_minus_nostim']['diff']['mean']:.3f} "
        f"BO_NS={c['pfc_aaab_omit_minus_nostim']['diff']['mean']:.3f} "
        f"flip={c['id_flip_aaaa_minus_aaab']['diff']['mean']:.3f} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
