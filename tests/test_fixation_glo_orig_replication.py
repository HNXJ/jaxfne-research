"""Unit & receipt invariant tests for Westerberg-Xiong (PMC11741236) replication suite."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.fixation_boat.glo_replication_eval import (
    bivariate_granger_var,
    cluster_perm_1d_minlen,
    evaluate_glo_replication_battery,
    linear_hierarchy_slope,
    moving_mean_last,
    unit_prevalence_and_latency,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"


def test_moving_mean_preserves_length_and_constant() -> None:
    rng = np.random.default_rng(0)
    x = np.full((3, 50), 7.5)
    y = moving_mean_last(x, k=5)
    assert y.shape == x.shape
    assert np.allclose(y, 7.5)
    z = rng.normal(0.0, 1.0, size=(2, 4, 50))
    assert moving_mean_last(z, k=5).shape == z.shape


def test_cluster_perm_positive_vs_null() -> None:
    rng = np.random.default_rng(42)
    null_d = rng.normal(0.0, 1.0, size=(8, 50))
    res_null = cluster_perm_1d_minlen(null_d, n_perm=200, seed=1)
    assert res_null["sig"] is False

    pos_d = rng.normal(0.0, 0.5, size=(8, 50))
    pos_d[:, 10:25] += 4.0
    res_pos = cluster_perm_1d_minlen(pos_d, n_perm=200, seed=1)
    assert res_pos["sig"] is True
    assert res_pos["onset_ms"] is not None and 80.0 <= res_pos["onset_ms"] <= 130.0
    assert res_pos["dominant_sign"] == 1


def test_unit_prevalence_separates_polarity() -> None:
    rng = np.random.default_rng(7)
    main_d = rng.normal(0.0, 0.5, size=(40, 20, 50))
    ctrl_d = rng.normal(0.0, 0.5, size=(40, 20, 50))
    # First 5 units positive, next 3 negative, remaining 12 null
    main_d[:, :5, 10:20] += 3.0
    main_d[:, 5:8, 15:25] -= 3.0
    out = unit_prevalence_and_latency(main_d, ctrl_d, alpha=0.05, min_bins=3, n_perm=120, rng_seed=7)
    assert out["pct_pos"] == 25.0
    assert out["pct_neg"] == 15.0
    assert out["pct_any"] == 40.0
    assert out["median_onset_ms"] is not None


def test_unit_prevalence_null_fpr_controlled() -> None:
    rng = np.random.default_rng(11)
    # Correlated smoothed noise under exact null: must NOT trigger ~72% false positives!
    main_d = moving_mean_last(rng.normal(0.0, 1.0, size=(30, 40, 50)), k=5)
    ctrl_d = moving_mean_last(rng.normal(0.0, 1.0, size=(30, 40, 50)), k=5)
    out = unit_prevalence_and_latency(main_d, ctrl_d, alpha=0.05, min_bins=3, n_perm=120, rng_seed=11)
    assert out["pct_any"] <= 15.0, f"Null FPR too high: {out['pct_any']}%"


def test_bivariate_granger_detects_known_direction() -> None:
    rng = np.random.default_rng(99)
    n_tr, n_t = 80, 40
    x = rng.normal(0.0, 1.0, size=(n_tr, n_t))
    y = rng.normal(0.0, 0.5, size=(n_tr, n_t))
    # Inject strong directed coupling x(t-2) -> y(t)
    for t in range(2, n_t):
        y[:, t] += 0.9 * x[:, t - 2]
    f_xy = bivariate_granger_var(x, y, order=3)
    f_yx = bivariate_granger_var(y, x, order=3)
    assert f_xy > f_yx + 0.3


def test_linear_hierarchy_slope_exact() -> None:
    assert abs(linear_hierarchy_slope(70.0, 110.0, 150.0) - 40.0) < 1e-12
    assert abs(linear_hierarchy_slope(150.0, 120.0, 90.0) - (-30.0)) < 1e-12
    assert linear_hierarchy_slope(70.0, None, None) is None


def test_synthetic_end_to_end_evaluator_runs() -> None:
    rng = np.random.default_rng(123)
    S, Tm, Tc = 4, 20, 16
    mp3 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mp4 = rng.normal(5.0, 1.0, size=(S, Tm, 288, 50))
    mpre = rng.normal(5.0, 1.0, size=(S, Tm, 288, 10))
    cp3 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    cp4 = rng.normal(5.0, 1.0, size=(S, Tc, 288, 50))
    main_lo = np.tile(np.array([True] * 14 + [False] * 6), (S, 1))
    ctrl_lo = np.tile(np.array([True] * 8 + [False] * 8), (S, 1))
    plo = {a: {"100": [1.0] * S, "80": [1.0] * S, "12.5": [1.0] * S} for a in ("V1", "V4", "PFC")}
    out = evaluate_glo_replication_battery(
        main_p3=mp3,
        main_p4=mp4,
        main_pre4=mpre,
        main_is_lo=main_lo,
        ctrl_p3=cp3,
        ctrl_p4=cp4,
        ctrl_is_lo_ctrl=ctrl_lo,
        plo_means_hz=plo,
        n_perm=100,
    )
    assert set(out["proposition_grades"].keys()) == {f"P{i}" for i in range(1, 11)}
    for pid, gd in out["proposition_grades"].items():
        assert gd["grade"] in {"REPRODUCED", "PARTIAL", "FAILED", "INCONCLUSIVE", "UNASSESSABLE"}
