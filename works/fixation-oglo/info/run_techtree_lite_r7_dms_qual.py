"""Single-shot qualification runner for Lite R7 DMS (EGM-WM) on [14441..14460].

Fail-closed: requires explicit ``--owner-authorized-r7`` flag.
Writes ``works/fixation-oglo/data/techtree_lite_r7_dms_qual.json`` and V0-V3 PNGs under
``docs/subprojects/omission-techtree/figures/``.

Author: HN
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jomission.omission_techtree.lite_r7_dms import (
    DMSParams,
    LITE_R7_QUAL_SEEDS_20,
    run_lite_r7_qualification,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "docs/subprojects/omission-techtree/figures"
RECEIPT_PATH = REPO_ROOT / "works/fixation-oglo/data/techtree_lite_r7_dms_qual.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Lite R7 DMS single-shot qualification runner")
    parser.add_argument("--owner-authorized-r7", action="store_true", help="Explicit owner authorization flag")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    receipt = run_lite_r7_qualification(
        seeds=list(LITE_R7_QUAL_SEEDS_20),
        fig_dir=FIG_DIR,
        receipt_path=RECEIPT_PATH,
        dms_params=DMSParams(),
        max_workers=int(args.max_workers),
        owner_authorized_r7=bool(args.owner_authorized_r7),
    )
    print(f"Wrote {RECEIPT_PATH} in {receipt['elapsed_s']:.1f}s | passed={receipt['passed']}")
    print("GATES:", json.dumps(receipt["gates"], indent=2))
    print(f"done={receipt['n_done']}/{receipt['n_total']} aborts={receipt['total_aborts']} max_r50={receipt['max_r_50']:.3f} max_Hz={receipt['max_cell_rate_hz']:.1f} repeat_diff={receipt['repeat_diff']}")
    print("accuracy:", json.dumps(receipt["accuracy"]))
    print("dt005:", json.dumps(receipt["dt005"]))


if __name__ == "__main__":
    main()
