"""CLI runner for Tier 1 Lite Rung 4 (fixation glo) 10-seed qualification.

Author: HN
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from jomission.omission_techtree.lite_r4_glo import LITE_R4_V2_DEV_SEEDS_10, run_lite_r4_qualification

ROOT = Path(__file__).resolve().parents[3]
RECEIPT_PATH = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r4_glo_v2.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def main() -> None:
    receipt = run_lite_r4_qualification(seeds=LITE_R4_V2_DEV_SEEDS_10, fig_dir=FIG_DIR, max_workers=6)
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {RECEIPT_PATH}")
    print(f"passed={receipt['passed']} elapsed_s={receipt['elapsed_s']:.2f}")
    for k, v in receipt["gates"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
