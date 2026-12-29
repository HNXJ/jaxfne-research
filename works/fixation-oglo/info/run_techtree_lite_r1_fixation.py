#!/usr/bin/env python3
"""Runner for Omission Tech-Tree Tier 1 Lite — Rung 1 (fixation task, AdexEph TFNE dt=0.1 ms)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r1_fixation import run_lite_r1_qualification  # noqa: E402

OUT_JSON = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r1_fixation_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    res = run_lite_r1_qualification(fig_dir=FIG_DIR)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    a02 = res["arms"]["adexeph_alpha002"]
    print(
        f"LITE_R1_DONE passed={res['passed']} all_finite={res['all_finite']} "
        f"succ={a02['n_completed']}/10 err={a02['active_err']['mean']:.4f} "
        f"max_rate={res['max_cell_rate_hz_alpha002']:.2f}Hz "
        f"max_rel_diff={res['repeat_run_check']['max_rel_diff']:.6f} "
        f"gates={res['gates']} elapsed={res['elapsed_s']:.1f}s out={OUT_JSON}",
        flush=True,
    )


if __name__ == "__main__":
    main()
