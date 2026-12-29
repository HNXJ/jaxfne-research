"""Unit tests for Tier 1 Lite Rung 6 Endogenous Event-Gated Memory (EGM).

Author: HN
"""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r6_egm import (
    EGM_DEV_SEEDS_8,
    EGMParams,
    EGMState,
    LITE_R6_V4_DEV_SEEDS_20,
    build_variable_schedule,
    egm_step,
    run_adexeph_fourglo_egm_trial,
    run_lite_r6_v4_qualification,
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


def test_v4_seeds_disjoint_and_owner_auth_guard() -> None:
    validate_techtree_seeds(LITE_R6_V4_DEV_SEEDS_20, "lite")
    assert len(LITE_R6_V4_DEV_SEEDS_20) == 20
    assert LITE_R6_V4_DEV_SEEDS_20 == list(range(14401, 14421))
    s_v4 = set(LITE_R6_V4_DEV_SEEDS_20)
    assert not (s_v4 & set(range(14101, 14321)))   # R1-R5 + pilots + locked confirmatory
    assert not (s_v4 & set(range(14321, 14381)))   # R6 v1-v3
    assert not (s_v4 & set(range(14381, 14393)))   # Fundaid v1-v2
    assert not (s_v4 & set(EGM_DEV_SEEDS_8))       # EGM dev check
    with pytest.raises(RuntimeError, match="owner_authorized_v4"):
        run_lite_r6_v4_qualification(owner_authorized_v4=False)


def test_egm_closed_loop_repeat_determinism_and_dt005() -> None:
    net = build_adexeph_network("lite")
    r_a = run_adexeph_fourglo_egm_trial(net, seed=14135, probe_seq="AAAB", record_trace=True)
    r_b = run_adexeph_fourglo_egm_trial(net, seed=14135, probe_seq="AAAB")
    assert r_a["completed"] and r_a["aborts"] == 0 and r_a["all_finite"]
    assert r_a["T_mat"] == r_b["T_mat"]
    assert r_a["ev"] == r_b["ev"]
    assert r_a["err"] == r_b["err"]
    assert r_a["yhat_ev_mean"] == r_b["yhat_ev_mean"]
    assert set(r_a["trace"].keys()) == {"spike_chunks_20ms", "traj_r", "yhat_trace", "eprev_trace"}

    r_005 = run_adexeph_fourglo_egm_trial(net, seed=14135, probe_seq="AAAB", dt_ms_override=0.05)
    assert r_005["completed"] and r_005["aborts"] == 0 and r_005["all_finite"]


def test_r6_v4_receipt_schema_if_present() -> None:
    import json
    from pathlib import Path
    from jomission.omission_techtree.lite_r6_fourglo import FOURGLO_COND_NAMES

    root = Path(__file__).resolve().parents[1]
    rp = root / "works/fixation-oglo/data/techtree_lite_r6_fourglo_v4.json"
    if not rp.exists():
        pytest.skip("R6 v4 receipt not yet generated")
    data = json.loads(rp.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lite_r6_fourglo_v4"
    assert data["zero_omissions_verified"] is True
    assert data["empirical_omission_data_accessed"] is False
    assert data["ctx_source"] == "v1_m"
    assert data["seeds"] == LITE_R6_V4_DEV_SEEDS_20
    assert data["dt005_seeds"] == LITE_R6_V4_DEV_SEEDS_20[:6]
    assert set(data["summaries"].keys()) == set(FOURGLO_COND_NAMES)
    assert len(data["gates"]) == 6
    assert data["passed"] == all(data["gates"].values())
    assert data["passed"] is True
