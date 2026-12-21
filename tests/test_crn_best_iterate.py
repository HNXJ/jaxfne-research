"""Unit tests for CRNBestIterateTracker and jacobian_fusion_gn defensive guards."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.crn_best_iterate import CRNBestIterateTracker
from jomission.jacobian_fusion_gn import compute_fusion_gain, rockafellar_al_value_and_grad


def test_crn_tracker_disjoint_seed_guard():
    tracker = CRNBestIterateTracker([9101, 9102])
    tracker.evaluate(np.array([0.0]), lambda p, s: float(s % 10))
    with pytest.raises(ValueError, match="disjoint"):
        tracker.finalize(lambda p, s: float(s % 10), [9102, 9201])


def test_crn_tracker_unbiased_reeval_on_flat_null():
    """On a flat-mean noisy objective, CRN best is optimistic while disjoint reeval recovers true mean."""
    rng_map: dict[int, float] = {}

    def _noisy(params: np.ndarray, seed: int) -> float:
        key = (round(float(params[0]), 6), seed)
        if key not in rng_map:
            rng = np.random.default_rng(hash(key) & 0xFFFFFFFF)
            rng_map[key] = 10.0 + float(rng.normal(0.0, 1.0))
        return rng_map[key]

    crn_seeds = list(range(9101, 9105))
    reeval_seeds = list(range(9201, 9217))
    tracker = CRNBestIterateTracker(crn_seeds)
    for k in range(30):
        tracker.evaluate(np.array([float(k) * 0.1]), _noisy)
    res = tracker.finalize(_noisy, reeval_seeds)
    assert res.best_crn_score < 10.0
    assert abs(res.reevaluated_mean - 10.0) < 0.8
    assert res.selection_optimism_gap > 0.0


def test_crn_reduces_pairwise_comparison_variance():
    """Paired CRN evaluations eliminate shared additive seed noise in candidate differences."""
    true_f = lambda p: float((p[0] - 1.0) ** 2)
    def _eval(p, s):
        seed_offset = float(np.random.default_rng(s).normal(0.0, 5.0))
        return true_f(p) + seed_offset

    p_a, p_b = np.array([0.8]), np.array([1.5])
    diffs_crn = [_eval(p_a, s) - _eval(p_b, s) for s in range(9101, 9121)]
    diffs_ind = [_eval(p_a, s) - _eval(p_b, s + 1000) for s in range(9101, 9121)]
    assert np.var(diffs_crn) < 1e-12
    assert np.var(diffs_ind) > 10.0


def test_jf_gn_defensive_guards():
    with pytest.raises(ValueError, match="lam > 0"):
        rockafellar_al_value_and_grad(np.array([0.1]), np.array([[1.0]]), np.array([0.0]), lam=0.0)
    K, J_hat = compute_fusion_gain(
        np.ones((2, 2)),
        np.full((2, 2), -1e-15),  # tiny negative fp noise
        np.ones((2, 2)),
        mode="adaptive",
    )
    assert np.all(np.isfinite(K)) and np.all((K >= 0.0) & (K <= 1.0))
    assert np.all(np.isfinite(J_hat))
