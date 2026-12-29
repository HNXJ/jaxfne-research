"""Unit tests for Tier 1 Lite Rung 6 Endogenous Event-Gated Memory (EGM).

Author: HN
"""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.lite_r6_egm import (
    EGMParams,
    EGMState,
    build_variable_schedule,
    egm_step,
    validate_egm_dev_seeds,
)


def test_egm_nostim_zero_fixed_point() -> None:
    params = EGMParams()
    state = EGMState.zeros(params)
    for _ in range(200):
        phi, y_hat, e_pos, e_neg = egm_step(state, np.zeros(4), params=params)
        assert float(np.max(np.abs(phi))) == 0.0
        assert float(np.max(np.abs(y_hat))) == 0.0
        assert float(np.max(np.abs(e_pos))) == 0.0
        assert float(np.max(np.abs(e_neg))) == 0.0
    assert state.g_seq == 0.0
    assert float(np.max(np.abs(state.c_rep))) == 0.0
    assert float(np.max(np.abs(state.T_mat))) == 0.0
    assert float(np.max(np.abs(state.e_prev))) == 0.0


def test_egm_channel_permutation_equivariance() -> None:
    params = EGMParams()
    perm = np.array([2, 3, 1, 0], dtype=np.int32)
    rng = np.random.default_rng(7)
    inputs = rng.uniform(0.0, 22.0, size=(120, 4))

    s1 = EGMState.zeros(params)
    s2 = EGMState.zeros(params)
    for t in range(inputs.shape[0]):
        p1, yh1, ep1, en1 = egm_step(s1, inputs[t], params=params)
        p2, yh2, ep2, en2 = egm_step(s2, inputs[t, perm], params=params)
        np.testing.assert_allclose(p2, p1[perm], atol=1e-12)
        np.testing.assert_allclose(yh2, yh1[perm], atol=1e-12)
        np.testing.assert_allclose(ep2, ep1[perm], atol=1e-12)
        np.testing.assert_allclose(en2, en1[perm], atol=1e-12)
    np.testing.assert_allclose(s2.T_mat, s1.T_mat[np.ix_(perm, perm)], atol=1e-12)
    np.testing.assert_allclose(s2.c_rep, s1.c_rep[perm], atol=1e-12)


def test_egm_variable_soa_and_gap_jitter_p2_p3_separation() -> None:
    params = EGMParams()
    for soa_steps, gaps in (
        (20, [65, 65, 65, 65]),   # SOA = 0.40 s
        (25, [65, 65, 65, 65]),   # SOA = 0.50 s
        (30, [65, 65, 65, 65]),   # SOA = 0.60 s
        (25, [50, 75, 55, 80]),   # Gap jitter [1.00, 1.50, 1.10, 1.60] s
    ):
        seqs = ["AAAB"] * 5
        sched, onsets, n_active = build_variable_schedule(seqs, soa_steps=soa_steps, gap_steps_list=gaps)
        state = EGMState.zeros(params)
        yh_hist = np.zeros(n_active)
        en_hist = np.zeros(n_active)
        tok_map = {"A": 0, "B": 1, "C": 2, "D": 3}
        for t in range(n_active):
            r = np.zeros(4)
            for seq_o in onsets:
                for p_i, ot in enumerate(seq_o):
                    if ot <= t < ot + 8:
                        ch = 0 if p_i < 3 else 1
                        r[ch] = 30.0
            _, yh, _, en = egm_step(state, r, params=params)
            yh_hist[t] = float(np.max(yh))
            en_hist[t] = float(np.sum(en))
        p4_t0 = onsets[-1][3]
        p3_max = max(float(np.max(en_hist[onsets[s_i][2] : onsets[s_i][2] + 12])) for s_i in range(1, 5))
        assert p3_max <= 0.05, f"soa={soa_steps}, gaps={gaps}: premature P3 e_neg={p3_max}"
        assert yh_hist[p4_t0 - 1] >= 0.30, f"soa={soa_steps}, gaps={gaps}: weak pre_p4_yhat={yh_hist[p4_t0 - 1]}"


def test_egm_forbids_omissions_and_reserved_qualification_seeds() -> None:
    with pytest.raises(RuntimeError, match="Omission"):
        build_variable_schedule(["AAAX"])
    with pytest.raises(RuntimeError, match="Omission"):
        build_variable_schedule(["AAA_"])
    with pytest.raises(RuntimeError, match="reserved"):
        validate_egm_dev_seeds([14401])
    with pytest.raises(RuntimeError, match="reserved"):
        validate_egm_dev_seeds([14420])
    assert validate_egm_dev_seeds([14393, 14400]) == [14393, 14400]
