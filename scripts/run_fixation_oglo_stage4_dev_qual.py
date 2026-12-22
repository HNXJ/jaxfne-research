#!/usr/bin/env python3
"""Fixation-OGLO Stage 4 Final Blind Developmental Qualification Runner.

Spec: docs/programme/SPEC_FIXATION_OGLO_STAGE4_DEV_QUAL_V1.md
Firewall: empirical_omission_data_accessed = False.
Seeds: OGLO_DEV_SEEDS_8 = [3018..3025] ONLY (OGLO_CONF_SEEDS_8 strictly locked).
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

from jomission.fixation_oglo import (  # noqa: E402
    OGLO_CONF_SEEDS_8,
    OGLO_DEV_SEEDS_8,
    OGLO_STAGE4_ARM_NAMES,
    compute_stage4_contrasts,
    run_oglo_stage4_arm_full288,
    validate_oglo_dev_seeds,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_W  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_stage4_dev_qual_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    validate_oglo_dev_seeds(OGLO_DEV_SEEDS_8)

    print("=== Fixation-OGLO Stage 4 Final Blind Developmental Qualification ===", flush=True)
    print(f"Seeds (dev only, n={len(OGLO_DEV_SEEDS_8)}): {OGLO_DEV_SEEDS_8}", flush=True)
    print(f"Reserved confirmation seeds (NOT executed): {OGLO_CONF_SEEDS_8}", flush=True)

    w_dict = build_b5_weights(OGLO_DEV_SEEDS_8, **B8_A_W)
    arms_out: dict[str, Any] = {}

    # Pass 1: Reference S4_A measures exact realized active-slot (x_std, x_ms)
    arms_out["S4_A_Ref_S3C"] = run_oglo_stage4_arm_full288(
        "S4_A_Ref_S3C",
        OGLO_DEV_SEEDS_8,
        w_dict,
        n_hab=120,
        n_main=120,
        n_ctrl_warmup=120,
        n_ctrl=120,
        iti_s=2.0,
    )
    x_std_match = float(arms_out["S4_A_Ref_S3C"]["realized_std_active_slots"]["x_std_act_mean"])
    x_ms_match = float(arms_out["S4_A_Ref_S3C"]["realized_std_active_slots"]["x_ms_act_mean"])
    print(
        f"  -> Extracted matched static STD from S4_A p1..p4 active slots: "
        f"x_std={x_std_match:.4f}, x_ms={x_ms_match:.4f}",
        flush=True,
    )

    # Pass 2: S4_B (matched static STD) + S4_C..S4_G
    for arm in OGLO_STAGE4_ARM_NAMES[1:]:
        kw = {"static_x_std": x_std_match, "static_x_ms": x_ms_match} if arm == "S4_B_MatchedStaticSTD" else {}
        arms_out[arm] = run_oglo_stage4_arm_full288(
            arm,
            OGLO_DEV_SEEDS_8,
            w_dict,
            n_hab=120,
            n_main=120,
            n_ctrl_warmup=120,
            n_ctrl=120,
            iti_s=2.0,
            **kw,
        )

    contrasts = compute_stage4_contrasts(arms_out)
    print("\n--- Pre-Registered Paired Contrasts (n=8, exact two-sided p_sf) ---", flush=True)
    for k, c in contrasts.items():
        print(f"  {k:36s}: {c['mean']:+.4f} (p_sf={c['exact_sign_flip_p_two_sided']:.4f})", flush=True)

    total_wall = float(time.perf_counter() - t0)
    receipt = {
        "schema": "fixation_oglo_stage4_dev_qual_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_STAGE4_DEV_QUAL_V1.md",
        "frozen_reference_lineage": "B8_A_GainMatched_DualSign@2f8b1ac9",
        "stage3_baseline_sha": "b2562e94",
        "empirical_omission_data_accessed": False,
        "oglo_dev_seeds_8": list(OGLO_DEV_SEEDS_8),
        "oglo_conf_seeds_executed": False,
        "oglo_conf_seeds_reserved": list(OGLO_CONF_SEEDS_8),
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "symmetric_iti_decay": True,
        "continuous_amp_env_iti_decay": True,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "matched_static_std": {"x_std": x_std_match, "x_ms": x_ms_match},
        "block_counts": {"n_hab": 120, "n_main": 120, "n_ctrl_warmup": 120, "n_ctrl": 120},
        "total_wall_clock_s": total_wall,
        "spiking_arms": arms_out,
        "paired_contrasts": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote receipt: {OUT_JSON} ({total_wall:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
