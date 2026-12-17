"""Tests for Fixation-GLO GO uncertainty decomposition and temporal RF overlap / jitter sweep."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_uncertainty_and_rf_tradeoff_v1.json"


def test_seed_2026_locked() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)


def test_fixation_glo_uncertainty_and_rf_tradeoff_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_uncertainty_and_rf_tradeoff_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_uncertainty_and_rf_tradeoff_v1"
    assert d["dev_seeds_8"] == [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    assert 2026 not in d["dev_seeds_8"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["zero_per_dt_retuning"] is True

    # Part 1: 8-seed x 2-realization GO uncertainty decomposition
    vd = d["part1_go_uncertainty_dt05_dt025"]["variance_decomposition"]
    for ar in ("PFC", "V4", "V1"):
        row = vd[ar]
        assert row["dt_0.50ms_pooled_mean_hz"] > 0.0
        assert row["dt_0.25ms_pooled_mean_hz"] > 0.0
        assert math.isfinite(row["paired_discretization_t_stat"])
        assert row["within_seed_finite_trial_sd_05_hz"] > 0.0
        assert row["stochastic_realization_sd_05_hz"] > 0.0
        assert row["circuit_seed_sd_05_hz"] > 0.0
    assert abs(vd["PFC"]["paired_discretization_t_stat"]) < 1.5

    # Part 2: causal RF width x timing jitter sweep
    p2 = d["part2_temporal_rf_overlap_and_jitter"]
    ts = p2["tradeoff_summary"]
    assert set(ts.keys()) == {"sigma_0.015", "sigma_0.025", "sigma_0.040", "sigma_0.080"}
    # Original sigma=0.040 result preserved
    assert math.isclose(ts["sigma_0.040"]["p3_PFC_elevation_at_0ms_hz"], 2.89, abs_tol=0.1)
    assert ts["sigma_0.040"]["AAAA_p4_minus_p3_GO_at_0ms_hz"] < 0.0
    # Narrowing sigma monotonically reduces p3 prediction interference magnitude
    assert abs(ts["sigma_0.015"]["p3_pred_chA_interference_at_0ms"]) < abs(
        ts["sigma_0.040"]["p3_pred_chA_interference_at_0ms"]
    )
    assert ts["sigma_0.015"]["p3_PFC_elevation_at_0ms_hz"] < ts["sigma_0.025"]["p3_PFC_elevation_at_0ms_hz"] < ts["sigma_0.040"]["p3_PFC_elevation_at_0ms_hz"]
