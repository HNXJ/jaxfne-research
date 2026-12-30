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
    run_mid_r5_qualification,
)

DATA_DIR = ROOT / "works" / "fixation-oglo" / "data"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R5 fixation OGLO qualification.")
    parser.add_argument("--owner-authorized-mid-r5", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    out_json = DATA_DIR / "techtree_mid_r5_oglo_v1.json"
    res = run_mid_r5_qualification(
        seeds=MID_R5_DEV_SEEDS_10,
        params=MID_R5_PARAMS,
        fig_dir=FIG_DIR,
        out_json=out_json,
        owner_authorized_mid_r5=args.owner_authorized_mid_r5,
        max_workers=args.max_workers,
        n_dt005_seeds=3,
        fig_prefix="mid_r5",
        parent_commit="a0eb6571",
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
