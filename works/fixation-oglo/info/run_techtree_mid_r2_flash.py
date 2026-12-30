#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 2 Mid (5-area, N=225) — Rung 2 (fixation flash)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.mid_r2_flash import run_mid_r2_qualification  # noqa: E402

OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r2_flash_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Mid R2 flash qualification.")
    parser.add_argument("--owner-authorized-mid-r2", action="store_true")
    args = parser.parse_args()

    res = run_mid_r2_qualification(
        fig_dir=FIG_DIR,
        out_json=OUT_JSON,
        owner_authorized_mid_r2=args.owner_authorized_mid_r2,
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
        f"MID_R2_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ_hf={hf['n_completed']}/10 err_hf={hf['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_high_flash']:.2f}Hz t20={t20s} "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
