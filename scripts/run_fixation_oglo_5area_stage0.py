#!/usr/bin/env python3
"""Run Fixation-OGLO 5-Area Augmented Blind Developmental Screen (Stage 0).

Pre-execution spec: docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE0_V1.md
Disjoint seeds: OGLO5_DEV_SEEDS_8 = [4018..4025] ONLY (OGLO5_CONF_SEEDS_8 locked).
Strict blind firewall: empirical_omission_data_accessed = False.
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
    AREAS_5,
    ERR_FEF_GAIN_5,
    ERR_PFC_GAIN_5,
    FB_SCALES_5,
    FF_SCALES_5,
    INH_SCALES_5,
    NMDA_FEF_FACTOR_5,
    OGLO5_CONF_SEEDS_8,
    OGLO5_DEV_SEEDS_8,
    OGLO5_STAGE0_ARM_NAMES,
    build_5area_weights,
    compute_5area_contrasts,
    run_oglo_5area_arm,
    validate_oglo5_dev_seeds,
)

BASELINE_SHA = "de7dcba51fcd757d9dbe4827a7d1dac01289f452"
OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_5area_stage0_v1.json"


def main() -> None:
    validate_oglo5_dev_seeds(OGLO5_DEV_SEEDS_8)
    t0 = time.perf_counter()
    w_dict = build_5area_weights(OGLO5_DEV_SEEDS_8)
    arms_out: dict[str, Any] = {}
    for arm in OGLO5_STAGE0_ARM_NAMES:
        arms_out[arm] = run_oglo_5area_arm(arm, OGLO5_DEV_SEEDS_8, w_dict, iti_s=2.0)

    contrasts = compute_5area_contrasts(arms_out)
    payload = {
        "schema": "fixation_oglo_5area_stage0_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE0_V1.md",
        "baseline_sha": BASELINE_SHA,
        "areas": list(AREAS_5),
        "n_neurons_total": len(AREAS_5) * 96,
        "inh_scales": list(INH_SCALES_5),
        "ff_scales": list(FF_SCALES_5),
        "fb_scales_high_to_low": list(FB_SCALES_5),
        "err_pfc_gain": ERR_PFC_GAIN_5,
        "err_fef_gain": ERR_FEF_GAIN_5,
        "nmda_fef_factor": NMDA_FEF_FACTOR_5,
        "empirical_omission_data_accessed": False,
        "oglo5_dev_seeds_8": list(OGLO5_DEV_SEEDS_8),
        "oglo5_conf_seeds_8_locked": list(OGLO5_CONF_SEEDS_8),
        "oglo_dev_or_conf_executed": False,
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "symmetric_iti_decay": True,
        "continuous_amp_env_iti_decay": True,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "total_wall_clock_s": float(time.perf_counter() - t0),
        "spiking_arms": arms_out,
        "paired_contrasts": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote 5-area Stage 0 receipt: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
