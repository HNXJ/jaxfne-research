#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 1 (fixation task)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r1_fixation import run_mid_r1_qualification  # noqa: E402

OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r1_fixation_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R1 fixation qualification.")
    parser.add_argument("--owner-authorized-mid-r1", action="store_true")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    res = run_mid_r1_qualification(
        fig_dir=FIG_DIR,
        out_json=OUT_JSON,
        owner_authorized_mid_r1=args.owner_authorized_mid_r1,
    )
    a02 = res["arms"]["adexeph_alpha002"]
    print(
        f"MID_R1_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ={a02['n_completed']}/10 err={a02['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_alpha002']:.2f}Hz "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
