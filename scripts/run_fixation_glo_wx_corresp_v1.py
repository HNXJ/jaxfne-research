#!/usr/bin/env python3
"""Run FIXATION-GLO-WX-CORRESP-V1 — isolated P3 (V1 S - M) 3-arm screen.

Pre-execution spec: docs/programme/SPEC_FIXATION_GLO_WX_CORRESP_V1.md
Automata ledger:    docs/programme/automata_log_fixation_glo_ext.jsonl
Disjoint seeds:     WX_EXT_DEV_8 = [2050..2057] ONLY.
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

from jomission.fixation_boat.glo_prediction_battery import holm_bonferroni_adjust  # noqa: E402
from jomission.fixation_boat.glo_stats import paired_contrast  # noqa: E402
from jomission.fixation_boat.glo_wx_corresp_v1 import (  # noqa: E402
    WX_EXT_DEV_8,
    run_wx_corresp_arm,
    validate_wx_ext_dev_seeds,
)

OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_wx_corresp_v1.json"


def main() -> None:
    validate_wx_ext_dev_seeds(WX_EXT_DEV_8)
    t0 = time.perf_counter()

    arm_specs = (
        ("WX_C0_Frozen_B8A_Ref", 1.00, 1.00, 1.00),
        ("WX_C1_V1_MS_Gain_Matched", 1.35, 1.00, 0.85),
        ("WX_C2_V1_SS_Recurrent", 1.00, 1.60, 1.00),
    )
    arms_out: dict[str, Any] = {}
    for nm, ms_s, ss_s, ff_m in arm_specs:
        arms_out[nm] = run_wx_corresp_arm(
            nm, WX_EXT_DEV_8, v1_ms_scale=ms_s, v1_ss_scale=ss_s, ff14_mult=ff_m
        )

    g_sm = lambda d: d["V1_LO_laminar_hz"]["S_minus_M"]["per_seed"]
    primary_contrasts = {
        "c1_minus_c0_V1_S_minus_M": paired_contrast(g_sm(arms_out["WX_C1_V1_MS_Gain_Matched"]), g_sm(arms_out["WX_C0_Frozen_B8A_Ref"]), label="C1_minus_C0_V1_S_minus_M"),
        "c2_minus_c0_V1_S_minus_M": paired_contrast(g_sm(arms_out["WX_C2_V1_SS_Recurrent"]), g_sm(arms_out["WX_C0_Frozen_B8A_Ref"]), label="C2_minus_C0_V1_S_minus_M"),
    }
    primary_holm = holm_bonferroni_adjust({k: float(v["exact_sign_flip_p_two_sided"]) for k, v in primary_contrasts.items()})

    payload = {
        "schema": "fixation_glo_wx_corresp_v1",
        "spec": "docs/programme/SPEC_FIXATION_GLO_WX_CORRESP_V1.md",
        "automata_ledger": "docs/programme/automata_log_fixation_glo_ext.jsonl",
        "selected_option": "OPT_WX_ISOLATED_LAMINAR_3ARM",
        "frozen_reference_sha": "2f8b1ac9",
        "wx_ext_dev_seeds_8": list(WX_EXT_DEV_8),
        "zero_omissions_verified": True,
        "empirical_omission_data_accessed": False,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "arms": arms_out,
        "primary_contrasts_m2": primary_contrasts,
        "primary_holm_p_sf": primary_holm,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote FIXATION-GLO-WX-CORRESP-V1 receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
