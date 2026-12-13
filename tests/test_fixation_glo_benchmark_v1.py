"""Strictly read-only tests for G-FIXATION-GLO Phase 1 (960-reward closed-loop GLO benchmark)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/fixation_boat/fixation_glo_benchmark_2025_v1.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_fixation_glo_guards_and_960_rewards() -> None:
    d = _load()
    assert d["schema_version"] == "fixation_glo_benchmark_2025_v1"
    assert d["seed"] == 2025
    assert d["held_out_seed_2026_untouched"] is True
    assert d["seed_2026_executed"] is False
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["paradigm_slot_durations_ms"]["p1"] == 531.0
    assert d["paradigm_slot_durations_ms"]["d1"] == 500.0

    beh = d["behavioral_accounting"]
    assert beh["target_rewards"] == 960
    assert beh["rewards_acquired"] == 960
    assert beh["target_reached"] is True
    assert beh["trials_attempted"] >= 960
    assert 0.0 < beh["reward_rate"] <= 1.0
    assert math.isfinite(float(beh["total_weight_drift_across_960_rewards"]))
    assert len(beh["block_learning_curve_120r_bins"]) == 8


def test_fixation_glo_neural_and_motor_controls() -> None:
    d = _load()
    glo = d["glo_neural_analysis"]
    for k in (
        "local_oddball_p4_AAAB_BBBA_vs_AAAA_BBBB",
        "repetition_suppression_p1_vs_p3",
        "global_oddball_AAAA_BBBB_vs_RRRR_repeat",
        "motor_confound_p4_radius_AAAB_vs_AAAA",
    ):
        assert math.isfinite(float(glo[k]["diff"])), k
        assert math.isfinite(float(glo[k]["p_value"])), k
    assert "AAAB" in d["sample_trial_traces"]
    assert "AAAA" in d["sample_trial_traces"]
