"""Runner for Tier 1 Lite Rung 5 (fixation oglo) 20-seed CPU qualification (Lineage v9).

Author: HN
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r5_oglo import (
    LITE_R5_V9_DEV_SEEDS_20,
    LiteR5Params,
    run_lite_r5_qualification,
)


def main() -> int:
    receipt_path = ROOT / "works/fixation-oglo/data/techtree_lite_r5_oglo_v9.json"
    fig_dir = ROOT / "docs/subprojects/omission-techtree/figures"
    max_workers = int(os.environ.get("LITE_R5_WORKERS", "8"))
    receipt = run_lite_r5_qualification(
        seeds=LITE_R5_V9_DEV_SEEDS_20,
        fig_dir=fig_dir,
        receipt_path=receipt_path,
        params=LiteR5Params(),
        max_workers=max_workers,
    )
    print(f"Lite R5 v9 qualification finished in {receipt['elapsed_s']:.1f}s | passed={receipt['passed']}")
    print("Gates:")
    for k, v in receipt["gates"].items():
        print(f"  {k}: {v}")
    print("Current proportionality:", json.dumps(receipt["current_proportionality"]))
    print(f"Receipt: {receipt_path}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
