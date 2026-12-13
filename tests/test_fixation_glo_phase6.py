"""Read-only verification tests for Fixation-GLO Phase 6 controls, trajectories, and causal context."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "fixation_boat" / "fixation_glo_phase6_2025_v1.json"


def _load() -> dict:
    assert JSON_PATH.exists(), f"Missing {JSON_PATH}"
    return json.loads(JSON_PATH.read_text(encoding="utf-8"))


def test_firewall_and_velocity_constraints() -> None:
    d = _load()
    assert d["seed_2026_locked"] is True
    assert 2026 not in d["dev_seeds_8"]
    assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert d["omissions_excluded"] is True
    assert d["k_v_neural_arms"] == 0.0


def test_partA_six_controller_ladder_and_960r_trajectories() -> None:
    d = _load()
    pa = d["partA_controls_stability_and_trajectories"]
    lad = pa["six_controller_ladder_5regimes"]
    for reg in (
        "beta0.50_m1.0_d0ms",
        "beta0.05_m1.0_d0ms",
        "beta0.00_m1.0_d0ms",
        "beta0.10_m2.0_d0ms",
        "beta0.15_m1.0_d40ms",
    ):
        assert lad[reg]["C2_Causal_Filtered_PD"]["valid_reward_rate"] == 1.0
        assert lad[reg]["C1_Exact_Velocity_PD_Oracle"]["valid_reward_rate"] == 1.0
    assert lad["beta0.00_m1.0_d0ms"]["C0_Position_only_P"]["valid_reward_rate"] == 0.0

    trj = pa["unified_960r_trajectories_and_block_bootstrap"]
    assert trj["Block_A"]["rewards"] == 480
    assert trj["Block_B"]["rewards"] == 480
    assert abs(trj["Block_A"]["sample_acf"]["lag_1"]) < 0.1
    assert abs(trj["Block_B"]["sample_acf"]["lag_1"]) < 0.1


def test_partB_operating_point_controls_and_causal_context() -> None:
    d = _load()
    pb = d["partB_operating_point_and_causal_context"]
    b1 = pb["partB1_operating_point_matched_controls"]
    c_1v3c = b1["paired_contrasts_8seed"]["M2_minus_M3c_pop_mean"]
    assert c_1v3c["mean"] > 1.0 and c_1v3c["exact_sign_flip_p_two_sided"] < 0.05

    b2 = pb["partB2_causal_context_utilization"]
    arms = b2["arms"]
    assert arms["U2_Learned_Plastic_M2_Causal"]["valid_rate"]["mean"] > arms["U3_Shuffled_Context_Control"]["valid_rate"]["mean"]
    c_u2u3 = b2["paired_contrasts_8seed"]["U2_valid_rate_gain_vs_U3"]
    assert c_u2u3["mean"] > 0.05 and c_u2u3["exact_sign_flip_p_two_sided"] < 0.05
