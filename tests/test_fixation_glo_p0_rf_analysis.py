"""Tests for Fixation-GLO P0 existing-receipt RF geometry, paired jitter deltas, and dt CIs."""
from __future__ import annotations

import json
import math
import pathlib

from jomission.fixation_boat.glo_p0_rf_analysis import compute_rf_geometry_and_drive

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p0_rf_analysis_v1.json"


def test_rf_geometry_and_drive_analytic() -> None:
    geom = compute_rf_geometry_and_drive()
    bs = geom["by_sigma"]
    # Amplitude confound: mean integrated sum(h_pre) increases monotonically with sigma_h
    assert (
        bs["sigma_0.015"]["mean_integrated_sum_h_over_range"]
        < bs["sigma_0.025"]["mean_integrated_sum_h_over_range"]
        < bs["sigma_0.040"]["mean_integrated_sum_h_over_range"]
        < bs["sigma_0.080"]["mean_integrated_sum_h_over_range"]
    )
    assert bs["sigma_0.080"]["drive_ratio_vs_sigma0040"] > 1.8
    assert bs["sigma_0.015"]["drive_ratio_vs_sigma0040"] < 0.45


def test_p0_rf_analysis_receipt() -> None:
    assert OUT_JSON.exists(), "fixation_glo_p0_rf_analysis_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p0_rf_analysis_v1"
    assert d["new_simulations_executed"] is False
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True

    # P0.2: finite paired deltas and 95% CIs (no unstable ratios)
    pj = d["p0_2_paired_jitter_absolute_differences"]
    for sk in ("sigma_0.015", "sigma_0.025", "sigma_0.040", "sigma_0.080"):
        for ar in ("PFC", "V4", "V1"):
            for mk in ("AAAA_p4_only_hz", "AAAA_p4_minus_p3_GO_hz", "AAAB_p4_only_hz", "AAAB_p4_minus_p3_GO_hz"):
                d80 = pj[sk][ar][mk]["delta_80_minus_0"]
                assert math.isfinite(d80["mean"]) and d80["ci95_low"] <= d80["mean"] <= d80["ci95_high"]

    # P0.3: qualified dt robustness CIs
    qdt = d["p0_3_qualified_dt_robustness_cis"]
    for ar in ("PFC", "V4", "V1"):
        assert qdt[ar]["qualitative_robustness_established"] is True
        assert qdt[ar]["quantitative_equivalence_established"] is False
        assert qdt[ar]["ci95_low_hz"] < qdt[ar]["paired_diff_hz"] < qdt[ar]["ci95_high_hz"]
