#!/usr/bin/env python3
"""Generate Pre-E1 physical calibration, empirical covariance, and reference operator receipt."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.laminar.eph1_sheet_e0 import compute_pre_e1_closure_report  # noqa: E402

SPEC_E1 = ROOT / "docs" / "programme" / "SPEC_P9_E1_FROZEN_2026-12-16.md"
OUT_JSON = ROOT / "results" / "lansa_divergence" / "lansa_p9_e0_pre_e1_closure_v1.json"


def main() -> None:
    report = compute_pre_e1_closure_report(ROOT, SPEC_E1)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[Pre-E1] Wrote {OUT_JSON.relative_to(ROOT)} (e1_simulations_executed={report['e1_simulations_executed']})")


if __name__ == "__main__":
    main()
