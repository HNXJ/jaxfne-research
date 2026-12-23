#!/usr/bin/env python3
"""Read-only diagnostic of Stage 4 strict-Schmitt IOI downward bias and A2 PFC headroom.

Disjoint seeds: OGLO5_DEV_SEEDS_8 = [4018..4025] ONLY (OGLO5_CONF_SEEDS_8 locked).
Output:         results/fixation_oglo/fixation_oglo_5area_stage4_ioi_diag_v1.json
"""
from __future__ import annotations

import json
import os as _os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
if _env_jaxfne := _os.environ.get("JAXFNE_REPO"):
    if _env_jaxfne not in sys.path:
        sys.path.append(_env_jaxfne)

from jomission.fixation_oglo.oglo_5area import (  # noqa: E402
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
    build_5area_weights,
    validate_oglo5_dev_seeds,
)
from jomission.fixation_oglo.oglo_5area_stage5 import diagnose_stage4_ioi_and_headroom  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage4_ioi_diag_v1.json"


def main() -> None:
    validate_oglo5_dev_seeds(OGLO5_DEV_SEEDS_8)
    t0 = time.perf_counter()
    w_ff25 = build_5area_weights(OGLO5_DEV_SEEDS_8, ff_fef_pfc_scale=2.5)
    arms_out: dict[str, Any] = {}
    for arm in (
        "A5_S3_A2_SchmittIOI_Sin_SOA1000",
        "A5_S3_A3_SchmittIOI_Sin_SOA1200",
        "A5_S3_A4_SchmittIOI_Sin_SOA1500",
    ):
        arms_out[arm] = diagnose_stage4_ioi_and_headroom(arm, OGLO5_DEV_SEEDS_8, w_ff25, iti_s=2.0)

    payload = {
        "schema": "fixation_oglo_5area_stage4_ioi_diag_v1",
        "empirical_omission_data_accessed": False,
        "oglo5_dev_seeds_8": list(OGLO5_DEV_SEEDS_8),
        "oglo5_conf_seeds_8_locked": list(OGLO5_CONF_SEEDS_8),
        "seed_2026_executed": False,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Stage 4 IOI diagnostic receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
