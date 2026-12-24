"""Unit tests for shared 7-area hierarchy, gain budgeting & LOSO control variates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jomission.fixation_hierarchy.gain_budget import (
    AREAS_7,
    compute_gain_budget_factors,
    crn_paired_contrast_with_control_variate,
    exact_sign_flip_p,
    holm_bonferroni,
    scale_hierarchy_weights_1_over_sqrt_n,
)
from jomission.fixation_hierarchy.hierarchy_7area import (
    GLO_7AREA_DEV_8,
    OGLO_7AREA_DEV_8,
    validate_glo7_dev_seeds,
    validate_oglo7_dev_seeds,
)

ROOT = Path(__file__).resolve().parents[1]


def test_seed_guards_disjoint() -> None:
    validate_glo7_dev_seeds(GLO_7AREA_DEV_8)
    validate_oglo7_dev_seeds(OGLO_7AREA_DEV_8)
    for bad in (1377, 2018, 2026, 2050, 3027, 4018, 4027, 4034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_glo7_dev_seeds([bad])
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_oglo7_dev_seeds([bad])


def test_gain_budget_keeps_pfc_bounded_across_depths() -> None:
    assert len(AREAS_7) == 7
    gb3 = compute_gain_budget_factors(3)
    gb5 = compute_gain_budget_factors(5)
    gb7 = compute_gain_budget_factors(7, v1_ms_scale=1.35, v1_ss_scale=1.60)
    for gb in (gb3, gb5, gb7):
        assert gb["converged"] is True
        assert gb["within_ceiling"] is True
        assert gb["predicted_pfc_hz"] <= 17.5 + 1e-6


def test_1_over_sqrt_n_scaling_and_stats() -> None:
    w = np.ones((4, 4))
    assert np.allclose(scale_hierarchy_weights_1_over_sqrt_n(w, 4.0), 0.5 * w)
    d = np.array([1.0, 2.0, 1.5, 1.8, 1.2, 2.1, 1.4, 1.6])
    assert exact_sign_flip_p(d) == pytest.approx(2.0 / 256.0)
    adj = holm_bonferroni({"a": 0.01, "b": 0.04})
    assert adj["a"] == pytest.approx(0.02)
    assert adj["b"] == pytest.approx(0.04)

    rng = np.random.default_rng(7)
    x = rng.normal(size=8)
    y_arm = 1.0 + 2.0 * x + 0.1 * rng.normal(size=8)
    y_ref = np.zeros(8)
    res = crn_paired_contrast_with_control_variate(y_arm, y_ref, x, np.zeros(8))
    assert "cv_adjusted" in res
    assert res["cv_adjusted"]["variance_reduction_factor"] > 2.0


def test_7area_receipts_if_present() -> None:
    p_glo = ROOT / "results" / "fixation_boat" / "fixation_glo_7area_wx_v2.json"
    if p_glo.exists():
        r = json.loads(p_glo.read_text(encoding="utf-8"))
        assert r["empirical_omission_data_accessed"] is False
        assert r["zero_omissions_verified"] is True
    p_oglo = ROOT / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6_v1.json"
    if p_oglo.exists():
        r = json.loads(p_oglo.read_text(encoding="utf-8"))
        assert r["empirical_omission_data_accessed"] is False
        assert r["use_is_stim_flag"] is False
