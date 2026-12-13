#!/usr/bin/env python3
"""Fast (<10 s) CPU verification demo for Programme Phase 4 (G-LANSA + G-FIXATION-GLO)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_fixation_glo_phase4_unified import _compute_stability_boundaries  # noqa: E402

LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase4_v1.json"
FIX_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase4_2025_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    lansa = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    fix = json.loads(FIX_JSON.read_text(encoding="utf-8"))

    # 1. Verify LANSA Phase 4 invariants
    assert lansa["cached_jit_bit_identical"] is True
    assert lansa["part2_quadratic_kappa_D_derivation"]["max_quad_closure_rel_err"] < 1e-12
    froz = lansa["part3_physiological_realizations"]["frozen_H3_realizations"]
    for name, row in froz.items():
        assert row["max_kirchhoff_err"] < 1e-12, f"Kirchhoff violation in {name}"
    p5 = lansa["part3_physiological_realizations"]["P5_live_deep_slow_rec"]
    assert p5["D_over_S_ab_herrera"]["mean"] > 1.0 and p5["P0_V1_r_ab"]["mean"] > 0.25

    # 2. Verify Fixation-GLO Phase 4 invariants & recompute stability boundaries (<1 s)
    assert fix["held_out_seed_2026_untouched"] is True
    assert fix["seed_2026_executed"] is False
    assert fix["oglo_omission_firewall_intact"] is True
    assert fix["zero_omissions_verified"] is True
    assert fix["k_v_neural_arms"] == 0.0
    assert 2026 not in fix["dev_seeds_8"]

    sb = _compute_stability_boundaries()
    assert sb["tau_crit_ms_T2_ON_OFF_beta0.15"] > sb["tau_crit_ms_P_only_beta0.15"]

    pa = fix["partA_stability_and_T2_adaptive"]["plant_agnostic_T2_vs_baselines"]
    assert pa["beta0.50_m1.0_d0ms"]["T2_ON_OFF_Adaptive"]["valid_reward_rate"] >= 0.70
    assert pa["beta0.05_m1.0_d0ms"]["T2_minus_P_delta"] > 0.0
    assert pa["beta0.10_m2.0_d0ms"]["T2_minus_P_delta"] > 0.0

    pb = fix["partB_continuous_unsignaled_reversal"]["Intact_Continuous_Stream"]
    assert pb["reversal_crossover_lag_trials"] > 0
    assert pb["matched_history_control"]["H_seq"]["pooled_matched_history"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert pb["matched_history_control"]["H_err"]["pooled_matched_history"]["exact_sign_flip_p_two_sided"] <= 0.01

    pc = fix["partC_unified_960r_closed_loop"]
    assert pc["total_valid_rewards"] == 960
    assert pc["total_conservation_err"] == 0
    assert pc["Block_A_480r"]["H_err_odd_minus_std_hz"] > 0.0
    assert pc["Block_B_480r"]["H_err_odd_minus_std_hz"] > 0.0

    dt = time.perf_counter() - t0
    assert dt < 10.0, f"Demo exceeded 10s budget: {dt:.2f}s"
    print(f"Phase 4 CPU verification complete in {dt:.2f}s", flush=True)
    print("DEMO_PASS", flush=True)


if __name__ == "__main__":
    main()
