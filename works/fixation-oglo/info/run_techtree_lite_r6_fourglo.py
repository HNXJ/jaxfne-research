"""Runner for Tier 1 Lite Rung 6 (fixation fourglo) 20-seed CPU qualification (Lineage v3).

Preserves v1 and v2 receipts verbatim.
Author: HN
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r6_fourglo import (
    LITE_R6_V3_DEV_SEEDS_20,
    LiteR6Params,
    run_lite_r6_qualification,
)


def main() -> int:
    receipt_path = ROOT / "works/fixation-oglo/data/techtree_lite_r6_fourglo_v3.json"
    fig_dir = ROOT / "docs/subprojects/omission-techtree/figures"
    max_workers = int(os.environ.get("LITE_R6_WORKERS", "8"))
    receipt = run_lite_r6_qualification(
        seeds=LITE_R6_V3_DEV_SEEDS_20,
        fig_dir=fig_dir,
        receipt_path=receipt_path,
        params=LiteR6Params(),
        max_workers=max_workers,
    )
    print(f"Lite R6 v3 qualification finished in {receipt['elapsed_s']:.1f}s | passed={receipt['passed']}")
    print("Gates:")
    for k, v in receipt["gates"].items():
        print(f"  {k}: {v}")
    print("Holm (m=4):", receipt["holm_bonferroni_m4"])
    print(f"Receipt: {receipt_path}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
