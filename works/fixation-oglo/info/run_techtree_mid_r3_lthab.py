#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 3 (fixation longterm habituation)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r3_lthab import run_mid_r3_qualification  # noqa: E402

OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r3_lthab_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R3 longterm habituation qualification.")
    parser.add_argument("--owner-authorized-mid-r3", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    args = parser.parse_args()

    res = run_mid_r3_qualification(
        fig_dir=FIG_DIR,
        out_json=OUT_JSON,
        owner_authorized_mid_r3=args.owner_authorized_mid_r3,
        max_workers=args.max_workers,
    )
    hf = res["arms"]["hab_full"]
    hdrop = {a: round(res["hab_full_metrics"]["areas"][a]["h_drop_hz"]["mean"], 2) for a in res["areas"]}
    rec = {a: round(res["hab_full_metrics"]["areas"][a]["rec_hz"]["mean"], 2) for a in res["areas"]}
    print(
        f"MID_R3_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ_hab={hf['n_completed']}/10 err_hab={hf['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_hab_full']:.2f}Hz h_drop={hdrop} rec={rec} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
