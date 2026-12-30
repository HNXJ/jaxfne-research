"""Single-shot qualification runner for Lite R8 GDMS (EGM-GWM) on [14521..14540].

Fail-closed: requires explicit ``--owner-authorized-r8`` flag.
Writes ``works/fixation-oglo/data/techtree_lite_r8_gdms_qual.json`` and V0-V3 PNGs under
``docs/subprojects/omission-techtree/figures/``.

Author: HN
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from jomission.omission_techtree.lite_r8_gdms import (
    GDMSParams,
    LITE_R8_QUAL_SEEDS_20,
    run_lite_r8_qualification,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = REPO_ROOT / "docs/subprojects/omission-techtree/figures"
RECEIPT_PATH = REPO_ROOT / "works/fixation-oglo/data/techtree_lite_r8_gdms_qual.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Lite R8 GDMS single-shot qualification runner")
    parser.add_argument("--owner-authorized-r8", action="store_true", help="Explicit owner authorization flag")
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    receipt = run_lite_r8_qualification(
        seeds=list(LITE_R8_QUAL_SEEDS_20),
        fig_dir=FIG_DIR,
        receipt_path=RECEIPT_PATH,
        gdms_params=GDMSParams(),
        max_workers=int(args.max_workers),
        owner_authorized_r8=bool(args.owner_authorized_r8),
    )
    print(f"Wrote {RECEIPT_PATH} in {receipt['elapsed_s']:.1f}s | passed={receipt['passed']}")
    print("GATES:", json.dumps(receipt["gates"], indent=2))
    print(f"done={receipt['n_done']}/{receipt['n_total']} aborts={receipt['total_aborts']} max_r50={receipt['max_r_50']:.3f} max_Hz={receipt['max_cell_rate_hz']:.1f} repeat_diff={receipt['repeat_diff']}")
    print(f"psych d_diff: {[round(x, 3) for x in receipt['psychometric_d_diff']]} (rho={receipt['spearman_d_diff']:.3f})")
    print(f"psych dpx:    {[round(x, 4) for x in receipt['psychometric_dpx']]} (rho={receipt['spearman_dpx']:.3f})")
    print("accuracy:", json.dumps(receipt["accuracy"]))
    print("dt005:", json.dumps(receipt["dt005"]))


if __name__ == "__main__":
    main()
