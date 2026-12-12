"""Strictly read-only tests for LANSA v2.12 (mode-selective AdEx sweep & ephaptic sweep)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/lansa_divergence/mode_selective_and_ephaptic_sweep_v1.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_lansa_mode_selective_sweep_schema_and_bounds() -> None:
    d = _load()
    assert d["schema_version"] == "lansa_mode_selective_and_ephaptic_sweep_v1"
    p1 = d["part1_mode_selective_sweep_MS0_to_MS4"]
    expected = (
        "MS0_baseline",
        "MS1_laminar_selective_rec",
        "MS2_pop_specific_kinetics",
        "MS3_structured_adaptation",
        "MS4_combined_mode_selective",
    )
    assert tuple(p1.keys()) == expected
    for cname in expected:
        row = p1[cname]
        lin = row["linear_L_analysis"]
        assert "NOT a complete Nyquist stability certificate" in lin["unstructured_sv_margin_note"]
        assert math.isfinite(float(lin["min_sigma_min_I_minus_L"]))
        assert math.isfinite(float(lin["det_min_mod"]))
        assert len(row["seed_rows"]) == 2
        for sr in row["seed_rows"]:
            assert sr["all_finite"] is True
            assert math.isfinite(float(sr["V1_r_ab"]))
            assert math.isfinite(float(sr["V1_r_gm40"]))
            assert float(sr["u1_D_over_S_loading_ab"]) > 0.0
            assert float(sr["u1_S_over_D_loading_gm40"]) > 0.0


def test_lansa_ephaptic_sweep_5_points_and_10x() -> None:
    d = _load()
    p2 = d["part2_ephaptic_sweep"]
    assert p2["g_eph_grid"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(p2["linear_acute_Gmax05"]) == 5
    assert len(p2["linear_reoptimized_Gmax05"]) == 5
    assert len(p2["spiking_AdEx_MS4_acute_seed0"]) == 5
    assert p2["linear_acute_10x_sensitivity"]["g_eph"] == 10.0

    for row in p2["linear_acute_Gmax05"] + p2["linear_reoptimized_Gmax05"]:
        assert math.isfinite(float(row["V1_r_ab"]))
        assert math.isfinite(float(row["V1_r_gm40"]))
        assert math.isfinite(float(row["max_re_eig_dc"]))

    for sr in p2["spiking_AdEx_MS4_acute_seed0"]:
        assert sr["all_finite"] is True
        assert math.isfinite(float(sr["V1_r_ab"]))
        assert math.isfinite(float(sr["V1_r_gm40"]))
