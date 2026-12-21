#!/usr/bin/env python3
"""Fixation-OGLO Stage 1 Blind Omission Screen Runner (OGLO_DEV_SEEDS_8 only).

Spec: docs/programme/SPEC_FIXATION_OGLO_STAGE1_CONVEX_QUENCH_V1.md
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
    OGLO_STAGE1_ARM_NAMES,
    compute_stage1_contrasts,
    run_oglo_stage1_analytical_screen,
    run_oglo_stage1_arm_full288,
    validate_oglo_dev_seeds,
    verify_theorem_oglo1_convexity_np,
)
from run_fixation_glo_block5_screen import build_b5_weights  # noqa: E402
from run_fixation_glo_block8_screen import B8_A_W  # noqa: E402

OUT_JSON = ROOT / "results" / "fixation_oglo" / "fixation_oglo_stage1_blind_screen_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    validate_oglo_dev_seeds(OGLO_DEV_SEEDS_8)

    print("=== Fixation-OGLO Stage 1 Blind Screen (Convex PE + ITI Quench + Ablation) ===", flush=True)
    print(f"Seeds (dev only, n={len(OGLO_DEV_SEEDS_8)}): {OGLO_DEV_SEEDS_8}", flush=True)
    print(f"Reserved confirmation seeds (NOT executed): {OGLO_CONF_SEEDS_8}", flush=True)

    thm = verify_theorem_oglo1_convexity_np()
    print("\n--- Theorem OGLO-1 Analytical Check (r_bar=0.60, std_ratio=0.90) ---", flush=True)
    for nl, row in thm["by_nonlinearity"].items():
        print(
            f"  {nl:8s}: det_matched={row['det_matched']:.4f} | det_std={row['det_std']:.4f} | "
            f"unif={row['unif']:.4f} | diff_std={row['diff_std']:+.4f}",
            flush=True,
        )

    analytical = run_oglo_stage1_analytical_screen(dt_s=0.002, n_trials=3, iti_s=2.0)
    print("\n--- Multi-Trial Analytical Screen (3 trials, ITI=2.0s) ---", flush=True)
    for arm in OGLO_STAGE1_ARM_NAMES:
        a = analytical[arm]
        print(
            f"  {arm:22s}: fx_post_iti={a['fx_post_iti_mean_gate_neg']:.3f} | "
            f"delay={a['delay_mean_gate_neg']:.3f} | omit_p4={a['omit_p4_gate_neg']:.3f} | "
            f"sel={a['selectivity_p4_minus_delay']:+.3f}",
            flush=True,
        )

    print("\n--- Full-288 Spiking Screen (6 arms, 120/120/120/120) ---", flush=True)
    w_dict = build_b5_weights(OGLO_DEV_SEEDS_8, **B8_A_W)
    arms_out: dict[str, Any] = {}
    for arm in OGLO_STAGE1_ARM_NAMES:
        arms_out[arm] = run_oglo_stage1_arm_full288(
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

    contrasts = compute_stage1_contrasts(arms_out)
    print("\n--- Pre-Registered Paired Contrasts (n=8, exact two-sided p_sf) ---", flush=True)
    for k, c in contrasts.items():
        print(f"  {k:36s}: {c['mean']:+.4f} (p_sf={c['exact_sign_flip_p_two_sided']:.4f})", flush=True)

    total_wall = float(time.perf_counter() - t0)
    receipt = {
        "schema": "fixation_oglo_stage1_blind_screen_v1",
        "spec": "docs/programme/SPEC_FIXATION_OGLO_STAGE1_CONVEX_QUENCH_V1.md",
        "frozen_reference_lineage": "B8_A_GainMatched_DualSign@2f8b1ac9",
        "stage0_baseline_sha": "e385ab34",
        "empirical_omission_data_accessed": False,
        "oglo_dev_seeds_8": list(OGLO_DEV_SEEDS_8),
        "oglo_conf_seeds_executed": False,
        "oglo_conf_seeds_reserved": list(OGLO_CONF_SEEDS_8),
        "seed_2026_executed": False,
        "use_is_stim_flag": False,
        "continuous_prev_ev_iti_decay": True,
        "v4_direct_bypass": 0.0,
        "zero_u_ab_oracle_in_pfc": True,
        "k_v": 0.0,
        "block_counts": {"n_hab": 120, "n_main": 120, "n_ctrl_warmup": 120, "n_ctrl": 120},
        "total_wall_clock_s": total_wall,
        "theorem_oglo1_check": thm,
        "analytical_screen": analytical,
        "spiking_arms": arms_out,
        "paired_contrasts": contrasts,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote receipt: {OUT_JSON} ({total_wall:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
