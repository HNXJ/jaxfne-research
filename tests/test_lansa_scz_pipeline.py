"""Unit tests for prospective LANSA-SCZ pipeline using synthetic fixtures (zero Mulvey data)."""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from jomission.lansa_scz import (
    POP_NAMES_12,
    StudyRecord,
    evaluate_pfc_scz_arms,
    fit_hierarchical_lrr,
    load_mulvey_spreadsheet,
    load_pfc_healthy_reference,
)


def test_anti_fabrication_guard_missing_mulvey_xlsx(tmp_path: pathlib.Path) -> None:
    missing = tmp_path / "media-2.xlsx"
    with pytest.raises(FileNotFoundError, match="reCAPTCHA"):
        load_mulvey_spreadsheet(missing)


def test_hierarchical_lrr_recovery_and_cohort_clustering() -> None:
    # Synthetic fixture: two records from cohort C1 (mean ratio 0.80) + one from C2 (mean ratio 0.80)
    records = [
        StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=1.5, hc_n=20, scz_mean=8.0, scz_sd=1.4, scz_n=20),
        StudyRecord("C1", "PV", "S", hc_mean=12.0, hc_sd=1.8, hc_n=20, scz_mean=9.6, scz_sd=1.6, scz_n=20),
        StudyRecord("C2", "PV", "S", hc_mean=15.0, hc_sd=2.0, hc_n=25, scz_mean=12.0, scz_sd=1.8, scz_n=25),
    ]
    res = fit_hierarchical_lrr(records)
    assert res["n_records"] == 3
    assert res["n_clusters"] == 2
    assert math.isclose(res["ratio"], 0.80, rel_tol=1e-6)
    assert math.isclose(res["pooled_lrr"], math.log(0.80), rel_tol=1e-6)
    assert res["se"] > 0.0
    assert res["ci95_low"] < res["pooled_lrr"] < res["ci95_high"]


def test_pfc_seven_arm_identities_and_spatial_control_conservation() -> None:
    ref = load_pfc_healthy_reference()
    d_syn = {p: 1.0 for p in POP_NAMES_12}
    d_syn["S_PV"] = 0.70  # synthetic superficial PV density reduction
    s_syn = {p: 1.0 for p in POP_NAMES_12}
    s_syn["S_PV"] = 0.65  # synthetic functional impairment
    s_syn["S_SST"] = 0.75

    res_prop = evaluate_pfc_scz_arms(d_syn, s_syn, degree_mode="proportional", ref_bundle=ref)
    res_comp = evaluate_pfc_scz_arms(d_syn, s_syn, degree_mode="compensated", ref_bundle=ref)

    arms = res_prop["arms"]
    assert set(arms.keys()) == {
        "Healthy",
        "SCZ-D",
        "SCZ-F",
        "SCZ-DF",
        "Spatial-Control",
        "Rescue-D",
        "Rescue-F",
    }

    # Spatial-Control must conserve exact total inhibitory cell count vs SCZ-D
    assert arms["Spatial-Control"]["total_inhibitory"] == arms["SCZ-D"]["total_inhibitory"]
    assert arms["Spatial-Control"]["counts"]["S_PV"] != arms["SCZ-D"]["counts"]["S_PV"]

    # Rescue identities: Rescue-D == SCZ-F, Rescue-F == SCZ-D
    assert np.allclose(arms["Rescue-D"]["P_abs"], arms["SCZ-F"]["P_abs"], rtol=1e-12, atol=1e-12)
    assert np.allclose(arms["Rescue-F"]["P_abs"], arms["SCZ-D"]["P_abs"], rtol=1e-12, atol=1e-12)

    # Healthy delta_P_vs_Healthy is identically zero
    assert np.allclose(arms["Healthy"]["delta_P_vs_Healthy"], 0.0, atol=1e-12)

    # Proportional vs compensated degree_mode must differ when S_PV density is reduced
    assert not np.allclose(
        arms["SCZ-D"]["P_abs"],
        res_comp["arms"]["SCZ-D"]["P_abs"],
        rtol=1e-6,
    )
    assert not math.isclose(
        arms["SCZ-D"]["scores"]["ds_ab"],
        res_comp["arms"]["SCZ-D"]["scores"]["ds_ab"],
        rel_tol=1e-6,
    )


def test_healthy_arm_invariant_across_degree_modes() -> None:
    """Healthy PFC baseline must be identical between proportional and compensated modes."""
    ref = load_pfc_healthy_reference()
    ones = {p: 1.0 for p in POP_NAMES_12}
    res_prop = evaluate_pfc_scz_arms(ones, ones, degree_mode="proportional", ref_bundle=ref)
    res_comp = evaluate_pfc_scz_arms(ones, ones, degree_mode="compensated", ref_bundle=ref)
    assert np.allclose(
        res_prop["arms"]["Healthy"]["P_abs"],
        res_comp["arms"]["Healthy"]["P_abs"],
        rtol=1e-12,
        atol=1e-12,
    )


def test_spatial_control_conserves_exact_counts_for_small_and_extreme_deficits() -> None:
    """Spatial-Control must conserve total inhibitory cell count exactly even for small counts."""
    from jomission.lansa_scz import _build_spatial_control_counts

    cases = [
        (
            {"S_PV": 2, "M_PV": 2, "D_PV": 2, "S_SST": 4, "M_SST": 4, "D_SST": 4, "S_VIP": 3, "M_VIP": 3, "D_VIP": 3},
            {"S_PV": 1, "M_PV": 1, "D_PV": 1, "S_SST": 2, "M_SST": 3, "D_SST": 4, "S_VIP": 1, "M_VIP": 1, "D_VIP": 2},
        ),
        (
            {"S_PV": 10, "M_PV": 3, "D_PV": 3, "S_SST": 5, "M_SST": 5, "D_SST": 5, "S_VIP": 6, "M_VIP": 2, "D_VIP": 2},
            {"S_PV": 1, "M_PV": 1, "D_PV": 1, "S_SST": 2, "M_SST": 2, "D_SST": 1, "S_VIP": 1, "M_VIP": 1, "D_VIP": 1},
        ),
    ]
    for hc, scz_d in cases:
        ctrl = _build_spatial_control_counts(hc, scz_d)
        for ct in ("PV", "SST", "VIP"):
            scz_tot = sum(scz_d[f"{lay}_{ct}"] for lay in ("S", "M", "D"))
            ctrl_tot = sum(ctrl[f"{lay}_{ct}"] for lay in ("S", "M", "D"))
            assert ctrl_tot == scz_tot
            assert all(ctrl[f"{lay}_{ct}"] >= 1 for lay in ("S", "M", "D"))


def test_hierarchical_lrr_validation_and_hksj_diagnostics() -> None:
    """Negative SDs must raise ValueError and small-k meta-analysis must report truncated HKSJ CIs."""
    bad = [StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=-1.0, hc_n=10, scz_mean=8.0, scz_sd=1.0, scz_n=10)]
    with pytest.raises(ValueError, match="non-negative"):
        fit_hierarchical_lrr(bad)

    # Heterogeneous k=3 fixture where HKSJ t_{2} widens interval relative to normal DL.
    records = [
        StudyRecord("C1", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=6.0, scz_sd=0.7, scz_n=30),
        StudyRecord("C2", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=8.0, scz_sd=0.8, scz_n=30),
        StudyRecord("C3", "PV", "S", hc_mean=10.0, hc_sd=0.8, hc_n=30, scz_mean=9.5, scz_sd=0.9, scz_n=30),
    ]
    res = fit_hierarchical_lrr(records)
    assert res["tau2"] > 0.0
    assert res["i2"] > 0.5
    assert res["q_stat"] > res["df"] == 2
    assert res["hksj_se"] >= res["se"]
    assert res["hksj_ci95_low"] < res["ci95_low"]
    assert res["hksj_ci95_high"] > res["ci95_high"]
    assert res["hksj_ratio_ci95_low"] < res["ratio_ci95_low"]
    assert res["hksj_ratio_ci95_high"] > res["ratio_ci95_high"]


def test_propagate_scz_uncertainty_matches_scz_df_and_validates_inputs() -> None:
    """Deterministic propagate_scz_uncertainty (zero SE, point s) must match evaluate_pfc_scz_arms."""
    from jomission.lansa_scz import propagate_scz_uncertainty

    ref = load_pfc_healthy_reference()
    lrr = {p: (math.log(0.75) if p == "S_PV" else 0.0, 0.0) for p in POP_NAMES_12}
    s_bounds = {p: ((0.7, 0.7) if p == "S_PV" else (1.0, 1.0)) for p in POP_NAMES_12}
    mc = propagate_scz_uncertainty(lrr, s_bounds, n_draws=3, seed=42, degree_mode="compensated", ref_bundle=ref)

    d_exact = {p: (0.75 if p == "S_PV" else 1.0) for p in POP_NAMES_12}
    s_exact = {p: (0.7 if p == "S_PV" else 1.0) for p in POP_NAMES_12}
    single = evaluate_pfc_scz_arms(d_exact, s_exact, degree_mode="compensated", ref_bundle=ref)["arms"]["SCZ-DF"]["scores"]
    assert math.isclose(mc["ssim_100_median"], single["ssim_100"], rel_tol=1e-12)
    assert math.isclose(mc["r_ab_median"], single["r_ab"], rel_tol=1e-12)
    assert math.isclose(mc["r_gm40_median"], single["r_gm40"], rel_tol=1e-12)

    with pytest.raises(ValueError, match="n_draws"):
        propagate_scz_uncertainty(lrr, s_bounds, n_draws=0, ref_bundle=ref)
    with pytest.raises(ValueError, match="bounds"):
        propagate_scz_uncertainty(lrr, {"S_PV": (0.9, 0.5)}, n_draws=2, ref_bundle=ref)
