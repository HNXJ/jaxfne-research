#!/usr/bin/env python3
"""Fixation-OGLO Stage 0 Blind Omission Screen Runner (OGLO_DEV_SEEDS_8 only).

Spec: docs/programme/SPEC_FIXATION_OGLO_STAGE0_1_BLIND_OMISSION_V1.md
Firewall: empirical_omission_data_accessed = False (zero access to /mnt/f/nwb-omission
          or /mnt/f/passiveGLO_new).
Seeds: OGLO_DEV_SEEDS_8 = [3018..3025] ONLY. OGLO_CONF_SEEDS_8 [3027..3034] and all
       Fixation-GLO seeds [2018..2042] are strictly blocked.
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
    OGLO_STAGE0_ARMS,
    run_oglo_analytical_screen,
    run_oglo_arm_full288,
    validate_oglo_dev_seeds,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_W  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_stage0_blind_screen_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    validate_oglo_dev_seeds(OGLO_DEV_SEEDS_8)

    print("=== Fixation-OGLO Stage 0 Blind Omission Screen ===", flush=True)
    print(f"Seeds (dev only, n={len(OGLO_DEV_SEEDS_8)}): {OGLO_DEV_SEEDS_8}", flush=True)
    print(f"Reserved confirmation seeds (NOT executed): {OGLO_CONF_SEEDS_8}", flush=True)

    # 1. Pure-NumPy analytical pre-screen (no spiking)
    analytical = run_oglo_analytical_screen(dt_s=0.002)
    print("\n--- Analytical Screen (9-slot AAAX) ---", flush=True)
    for arm in OGLO_STAGE0_ARMS:
        a = analytical[arm]
        print(
            f"  {arm:22s}: delay_gate={a['delay_mean_gate_neg']:.3f} | "
            f"omit_p4_gate={a['omit_p4_gate_neg']:.3f} | "
            f"sel={a['selectivity_p4_minus_delay']:+.3f}",
            flush=True,
        )

    # 2. Full-288 spiking blind screen on frozen B8_A weights
    print("\n--- Full-288 Spiking Screen (12-cond OGLO, 120/120/120/120) ---", flush=True)
    w_dict = build_b5_weights(OGLO_DEV_SEEDS_8, **B8_A_W)
    arms_out: dict[str, Any] = {}
    for arm in OGLO_STAGE0_ARMS:
        arms_out[arm] = run_oglo_arm_full288(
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

    total_wall = float(time.perf_counter() - t0)
    receipt = {
        "schema": "fixation_oglo_stage0_blind_screen_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_STAGE0_1_BLIND_OMISSION_V1.md",
        "frozen_reference_lineage": "B8_A_GainMatched_DualSign@2f8b1ac9",
        "empirical_omission_data_accessed": False,
        "oglo_dev_seeds_8": list(OGLO_DEV_SEEDS_8),
        "oglo_conf_seeds_executed": False,
        "oglo_conf_seeds_reserved": list(OGLO_CONF_SEEDS_8),
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "block_counts": {"n_hab": 120, "n_main": 120, "n_ctrl_warmup": 120, "n_ctrl": 120},
        "total_wall_clock_s": total_wall,
        "analytical_screen": analytical,
        "spiking_arms": arms_out,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote receipt: {OUT_JSON} ({total_wall:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
