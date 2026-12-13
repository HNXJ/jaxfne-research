#!/usr/bin/env python3
"""Fast (<10 s) CPU verification demo for Programme Phase 5 (Priorities 1, 2, 4)."""
from __future__ import annotations

import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LANSA_JSON = ROOT / "results" / "lansa_divergence" / "lansa_herrera_phase5_p5_decomp_v1.json"
FIX_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase5_2025_v1.json"


def main() -> None:
    t0 = time.perf_counter()
    lansa = json.loads(LANSA_JSON.read_text(encoding="utf-8"))
    fix = json.loads(FIX_JSON.read_text(encoding="utf-8"))

    # 1. LANSA P5 8-seed decomposition
    assert lansa["cached_jit_bit_identical"] is True
    assert lansa["max_kirchhoff_err"] < 1e-12
    assert len(lansa["seeds"]) == 8
    arms = lansa["arms"]
    assert arms["F11_full_P5_rehomeo"]["metrics"]["D_over_S_ab_herrera"]["mean"] > 1.0
    assert arms["F11_no_rehomeo_fixed_ext"]["metrics"]["D_over_S_ab_herrera"]["mean"] < 1.0
    assert arms["F11_deep_only_tauAMPA_D"]["metrics"]["D_over_S_ab_herrera"]["mean"] > 1.5
    assert lansa["factorial_contrasts_8seed"]["P0_V1_r_ab"]["main_effect_tau_AMPA_colwide"]["exact_sign_flip_p_two_sided"] <= 0.01

    # 2. Fixation Phase 5 firewalls + Part A + Part B
    assert fix["held_out_seed_2026_untouched"] is True
    assert fix["seed_2026_executed"] is False
    assert fix["oglo_omission_firewall_intact"] is True
    assert fix["zero_omissions_verified"] is True
    assert fix["k_v_neural_arms"] == 0.0
    assert 2026 not in fix["dev_seeds_8"]

    reg = fix["partA_adaptation_diagnosis_and_stopping_rule"]["regimes"]
    for rk in ("beta0.50_m1.0_d0ms", "beta0.00_m1.0_d0ms", "beta0.10_m2.0_d0ms", "beta0.15_m1.0_d40ms"):
        assert reg[rk]["A4_PerformanceGated_Consolidation"]["valid_reward_rate"] >= reg[rk]["A0_Frozen_ZeroShot"]["valid_reward_rate"]

    pb = fix["partB_learned_vs_assigned_context"]
    assert pb["M2_Unassigned_Plastic_RNN"]["matched_history_cv_readout"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert pb["M2_minus_M3_cv_readout"]["exact_sign_flip_p_two_sided"] <= 0.01
    assert pb["M2_minus_M3_cv_readout"]["n_seeds_positive"] == 8

    dt = time.perf_counter() - t0
    assert dt < 10.0, f"Demo exceeded 10s budget: {dt:.2f}s"
    print(f"Phase 5 CPU verification complete in {dt:.2f}s", flush=True)
    print("DEMO_PASS", flush=True)


if __name__ == "__main__":
    main()
