"""Schema and invariant tests for SCZ-H0..H3 healthy stimulus-induced gamma pilot."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCZ_H_JSON = ROOT / "results" / "lansa_scz" / "scz_h0_h3_healthy_gamma_v1.json"
SCZ_H_FIG = ROOT / "results" / "lansa_scz" / "fig_scz_h0_h3_healthy_gamma.png"


def test_scz_h0_h3_healthy_gamma_receipt() -> None:
    assert SCZ_H_JSON.exists(), f"Missing SCZ-H0-H3 receipt: {SCZ_H_JSON}"
    assert SCZ_H_FIG.exists() and SCZ_H_FIG.stat().st_size > 20_000
    d = json.loads(SCZ_H_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "lansa_scz.h0_h3_healthy_gamma.v1"
    assert d["smoke_mode"] is False
    assert d["seeds"] == [1001, 1002, 1003]
    assert d["jaxfne_version"] == "0.5.8"
    assert d["jax_backend"] == "gpu"
    assert d["operator"] == "O1_LSA_excl0.030"
    assert float(d["kirchhoff_err"]) < 1e-12

    h0h2 = d["stages_h0_h2"]
    expected_h0h2 = (
        "H0_Spontaneous",
        "H1_DC_Step",
        "H1_Poisson_Shot",
        "H1_Poisson_Shot_Indep",
        "H1_SlowEnv_1Hz",
        "H1_MatchedRate_Bg",
    )
    comp_keys = ("AMPA_local", "AMPA_S2D", "PV", "SST_VIP", "cross_component")
    for arm in expected_h0h2:
        assert arm in h0h2
        row = h0h2[arm]
        assert math.isfinite(row["sup_gamma_raw"]["mean"])
        assert math.isfinite(row["sup_f_cross_gamma"]["mean"])
        assert math.isfinite(row["sup_deep_gamma_ratio"]["mean"])
        assert 0.0 <= row["ssim_100"]["mean"] <= 1.0
        comp_sum = sum(float(row["sup_gamma_components"][ck]["mean"]) for ck in comp_keys)
        assert abs(comp_sum - float(row["sup_gamma_raw"]["mean"])) / max(float(row["sup_gamma_raw"]["mean"]), 1e-12) < 1e-6

    assert "contrast_shared_vs_indep" in d
    assert len(d["contrast_shared_vs_indep"]["r_gm40"]["ci95"]) == 2
    assert math.isfinite(d["contrast_shared_vs_indep"]["sup_gamma_raw"]["mean_delta"])

    # Pure tonic DC / 1 Hz / matched-background arms must inject zero narrowband 30-90 Hz peak
    assert h0h2["H0_Spontaneous"]["input_audit"]["input_gamma_peak_db"] == 0.0
    assert h0h2["H1_DC_Step"]["input_audit"]["input_gamma_peak_db"] == 0.0
    assert h0h2["H1_MatchedRate_Bg"]["input_audit"]["input_gamma_peak_db"] == 0.0
    assert h0h2["H1_SlowEnv_1Hz"]["input_audit"]["input_gamma_peak_db"] < 1.0
    assert h0h2["H1_Poisson_Shot_Indep"]["input_audit"]["input_pop_mean_std_pA"] < 0.25 * h0h2["H1_Poisson_Shot"]["input_audit"]["input_std_pA"]

    # Circular-shift control must strongly attenuate coherent cross-cell power fraction
    for arm in ("H0_Spontaneous", "H1_DC_Step", "H1_Poisson_Shot", "H1_Poisson_Shot_Indep", "H1_MatchedRate_Bg"):
        assert h0h2[arm]["sup_f_cross_gamma"]["mean"] > 0.80
        assert h0h2[arm]["circular_shift_mean"]["sup_f_cross_gamma"] < 0.15

    h3 = d["stage_h3_perturbations"]
    for var in (
        "H3_Healthy",
        "H3_Red_S_PV_50",
        "H3_Red_S_PV_50_RateMatched",
        "H3_Red_S_SST_50",
        "H3_Red_S_SST_50_RateMatched",
        "H3_Red_S_PV_SST_50",
        "H3_PV_Tau_8ms",
    ):
        assert var in h3
        for st in ("spontaneous", "stim_dc"):
            row = h3[var][st]
            assert math.isfinite(row["sup_gamma_raw"]["mean"])
            assert math.isfinite(row["sup_deep_gamma_ratio"]["mean"])
            assert 0.0 <= row["ssim_100"]["mean"] <= 1.0
            comp_sum = sum(float(row["sup_gamma_components"][ck]["mean"]) for ck in comp_keys)
            assert abs(comp_sum - float(row["sup_gamma_raw"]["mean"])) / max(float(row["sup_gamma_raw"]["mean"]), 1e-12) < 1e-6

    assert "contrast_rate_matched_vs_unmatched" in d
    for pair_key in ("H3_Red_S_PV_50_RateMatched_vs_H3_Red_S_PV_50", "H3_Red_S_SST_50_RateMatched_vs_H3_Red_S_SST_50"):
        assert pair_key in d["contrast_rate_matched_vs_unmatched"]
        for st in ("spontaneous", "stim_dc"):
            assert len(d["contrast_rate_matched_vs_unmatched"][pair_key][st]["r_gm40"]["ci95"]) == 2
