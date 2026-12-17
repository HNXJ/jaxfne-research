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
