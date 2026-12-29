"""Single-shot qualification runner for Tier 1 Lite Rung 6 Lineage v4 (EGM).

Requires explicit ``--owner-authorized-v4`` flag. Executes strictly frozen
EGMParams on fresh disjoint seeds [14401..14420] (dt=0.05 ms on [14401..14406])
against the unchanged R6-G1..R6-G6 gates. Preserves v1-v3 receipts and figures.

Author: HN
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from jomission.omission_techtree.lite_r6_egm import (
    EGMParams,
    LITE_R6_V4_DEV_SEEDS_20,
    run_lite_r6_v4_qualification,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Lite R6 v4 (EGM) single-shot qualification runner")
    ap.add_argument(
        "--owner-authorized-v4",
        action="store_true",
        help="Required explicit authorization flag for consuming [14401..14420].",
    )
    args = ap.parse_args()
    if not args.owner_authorized_v4:
        print("ERROR: --owner-authorized-v4 is required to execute Lite R6 v4 qualification.", file=sys.stderr)
        return 2

    receipt_path = ROOT / "works/fixation-oglo/data/techtree_lite_r6_fourglo_v4.json"
    fig_dir = ROOT / "docs/subprojects/omission-techtree/figures"
    max_workers = int(os.environ.get("LITE_R6_WORKERS", "8"))
    receipt = run_lite_r6_v4_qualification(
        seeds=LITE_R6_V4_DEV_SEEDS_20,
        fig_dir=fig_dir,
        receipt_path=receipt_path,
        egm_params=EGMParams(),
        max_workers=max_workers,
        owner_authorized_v4=True,
    )
    print(f"Lite R6 v4 (EGM) qualification finished in {receipt['elapsed_s']:.1f}s | passed={receipt['passed']}")
    print("Gates:")
    for k, v in receipt["gates"].items():
        print(f"  {k}: {v}")
    print("Holm (m=4):", receipt["holm_bonferroni_m4"])
    print(f"Receipt: {receipt_path}")
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
