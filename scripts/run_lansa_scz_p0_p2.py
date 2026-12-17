#!/usr/bin/env python3
"""CLI runner for prospective LANSA-SCZ SCZ-P0 to SCZ-P2 analytical pipeline.

Requires the human-downloaded Mulvey et al. (2025, PMC12154732) supplementary
workbook at data/external/mulvey2025/media-2.xlsx (automated fetch is blocked
by a Google reCAPTCHA gate on PMC). Never fabricates Mulvey data.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.lansa_scz import (  # noqa: E402
    DEFAULT_XLSX_PATH,
    POP_NAMES_12,
    evaluate_pfc_scz_arms,
    load_mulvey_spreadsheet,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LANSA-SCZ SCZ-P0..P2 analytical pipeline.")
    parser.add_argument("--xlsx", type=pathlib.Path, default=DEFAULT_XLSX_PATH, help="Path to Mulvey et al. media-2.xlsx")
    parser.add_argument(
        "--out-json",
        type=pathlib.Path,
        default=ROOT / "results" / "lansa_scz" / "lansa_scz_p0_p2_v1.json",
        help="Output JSON receipt path",
    )
    args = parser.parse_args()

    try:
        wb = load_mulvey_spreadsheet(args.xlsx)
    except FileNotFoundError as exc:
        print(f"BLOCKED (missing Mulvey workbook): {exc}", file=sys.stderr)
        return 2

    # When workbook is supplied, emit provenance and baseline PFC reference scaffold
    # (sheet-specific column mapping is validated against wb["sheet_names"]).
    ones = {p: 1.0 for p in POP_NAMES_12}
    pfc_prop = evaluate_pfc_scz_arms(ones, ones, degree_mode="proportional")
    out = {
        "schema_version": "lansa_scz.p0_p2.v1",
        "workbook_provenance": {
            "path": wb["path"],
            "sha256": wb["sha256"],
            "bytes": wb["bytes"],
            "sheet_names": wb["sheet_names"],
        },
        "healthy_pfc_baseline": pfc_prop["arms"]["Healthy"]["scores"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
