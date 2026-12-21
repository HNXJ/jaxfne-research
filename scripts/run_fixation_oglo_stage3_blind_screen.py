#!/usr/bin/env python3
"""Fixation-OGLO Stage 3 Blind Screen Runner (OGLO_DEV_SEEDS_8 only).

Spec: docs/programme/SPEC_FIXATION_OGLO_STAGE3_RELENV_DIVNORM_V1.md
Firewall: empirical_omission_data_accessed = False.
Seeds: OGLO_DEV_SEEDS_8 = [3018..3025] ONLY.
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
    OGLO_STAGE3_ARM_NAMES,
    compute_stage3_contrasts,
    run_oglo_stage3_arm_full288,
    validate_oglo_dev_seeds,
    verify_theorem_oglo2_divnorm_np,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_W  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_stage3_blind_screen_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    validate_oglo_dev_seeds(OGLO_DEV_SEEDS_8)

    print("=== Fixation-OGLO Stage 3 Blind Screen (Scale-Free Envelope + DivNormH) ===", flush=True)
    print(f"Seeds (dev only, n={len(OGLO_DEV_SEEDS_8)}): {OGLO_DEV_SEEDS_8}", flush=True)
    print(f"Reserved confirmation seeds (NOT executed): {OGLO_CONF_SEEDS_8}", flush=True)

    thm2 = verify_theorem_oglo2_divnorm_np()
    print("\n--- Theorem OGLO-2 Analytical Check ---", flush=True)
    print(
        f"  raw ctrl/main norm ratio={thm2['raw_ctrl_over_main_ratio']:.4f} | "
        f"divnorm ratio={thm2['divnorm_ctrl_over_main_ratio']:.4f} | "
        f"zero-safe={thm2['zero_input_divnorm_norm']:.4f}",
        flush=True,
    )

    print("\n--- Full-288 Spiking Screen (5 arms, 120/120/120/120) ---", flush=True)
    w_dict = build_b5_weights(OGLO_DEV_SEEDS_8, **B8_A_W)
    arms_out: dict[str, Any] = {}
    for arm in OGLO_STAGE3_ARM_NAMES:
        arms_out[arm] = run_oglo_stage3_arm_full288(
            arm,
            OGLO_DEV_SEEDS_8,
            w_dict,
            n_hab=120,
            n_main=120,
            n_ctrl_warmup=120,
            n_ctrl=120,
            slot_dur_s=0.50,
            iti_s=2.0,
        )

    contrasts = compute_stage3_contrasts(arms_out)
    print("\n--- Pre-Registered Paired Contrasts (n=8, exact two-sided p_sf) ---", flush=True)
    for k, c in contrasts.items():
        print(f"  {k:36s}: {c['mean']:+.4f} (p_sf={c['exact_sign_flip_p_two_sided']:.4f})", flush=True)

    total_wall = float(time.perf_counter() - t0)
    receipt = {
        "schema": "fixation_oglo_stage3_blind_screen_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_STAGE3_RELENV_DIVNORM_V1.md",
        "frozen_reference_lineage": "B8_A_GainMatched_DualSign@2f8b1ac9",
        "stage0_baseline_sha": "e385ab34",
        "stage1_baseline_sha": "94ec3342",
        "stage2_baseline_sha": "bed7f955",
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
        "block_counts": {"n_hab": 120, "n_main": 120, "n_ctrl_warmup": 120, "n_ctrl": 120},
        "total_wall_clock_s": total_wall,
        "theorem_oglo2_check": thm2,
        "spiking_arms": arms_out,
        "paired_contrasts": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote receipt: {OUT_JSON} ({total_wall:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
