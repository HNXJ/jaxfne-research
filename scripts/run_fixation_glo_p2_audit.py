#!/usr/bin/env python3
"""Run Fixation-GLO P2 numerical (dt-refinement) and mechanistic (spiking V4 readout) audit."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jomission.fixation_boat.glo_hierarchy_audit import run_glo_p2_audit  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p2_numerical_and_mechanistic_audit_v1.json"


def main() -> None:
    report = run_glo_p2_audit()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[GLO-Audit] Complete in {report['runtime_s']:.2f}s -> {OUT_JSON.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
