"""Tests for Tier 1 Lite Rung 4 (fixation glo) AdexEph + sSTD + Hebbian T[m,n].

Author: HN
"""
from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params, build_jitted_adexeph_sstd_stepper, run_adexeph_lthab_trial
from jomission.omission_techtree.lite_r4_glo import (
    LITE_R4_DEV_SEEDS_10,
    LITE_R4_V2_DEV_SEEDS_10,
    LiteR4Params,
    compute_hebbian_transition_step,
    run_adexeph_glo_trial,
)

ROOT = Path(__file__).resolve().parents[1]
V1_RECEIPT_PATH = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r4_glo_v1.json"
RECEIPT_PATH = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r4_glo_v2.json"


def test_r4_seed_firewall_disjoint():
    validated = validate_techtree_seeds(LITE_R4_V2_DEV_SEEDS_10, tier="lite")
    assert len(validated) == 10
    s_set = set(validated)
    assert s_set.isdisjoint(range(14101, 14111))  # R1
    assert s_set.isdisjoint(range(14111, 14121))  # R2
    assert s_set.isdisjoint(range(14127, 14135))  # locked confirmatory
    assert s_set.isdisjoint(range(14135, 14137))  # pilot
    assert s_set.isdisjoint(range(14141, 14151))  # R3
    assert s_set.isdisjoint(LITE_R4_DEV_SEEDS_10)  # R4 v1 negative lineage


def test_r4_hebbian_baaa_sequence_order_negative_control():
    """BAAA must NOT charge T[A->B] because phi[A] == 0 at P1 = B."""
    p = LiteR4Params()
    dt = p.r3.r1.dt_ctrl_s
    sched = {}
    for s_idx in range(4):
        t0 = 20 + s_idx * p.seq_period_steps
        for pos, ch in enumerate("BAAA"):
            for k in range(p.stim_dur_steps):
                sched[t0 + pos * p.soa_steps + k] = ch
    T = np.zeros((2, 2), dtype=np.float64)
    c_rep = np.zeros(2, dtype=np.float64)
    y_env = np.zeros(2, dtype=np.float64)
    buf = [np.zeros(2, dtype=np.float64) for _ in range(p.onset_lag_steps)]
    for t in range(20 + 4 * p.seq_period_steps):
        yt = np.zeros(2, dtype=np.float64)
        if t in sched:
            yt[0 if sched[t] == "A" else 1] = 0.85
        _, _, _, T, c_rep, packed = compute_hebbian_transition_step(
            T, c_rep, y_env, buf, yt, dt_ctrl_s=dt, params=p, update_T=True
        )
        y_env = packed[0]
        buf = packed[1:]
    assert float(T[0, 1]) < 0.05, f"BAAA falsely charged T[A->B]={T[0, 1]:.4f}"


def test_r4_gctx0_bitwise_parity_with_r3():
    """True cross-path bitwise parity: R4(g_ctx_pA=0, stim_pA=0) == R3(flash_pA=0) on identical timeline."""
    net = build_adexeph_network("lite")
    p4 = LiteR4Params(n_hab_seqs=0, seq_start_step=40, tail_steps=5)
    p3 = LiteR3Params(active_duration_s=p4.active_duration_s, max_total_s=p4.max_total_s)
    r3 = run_adexeph_lthab_trial(net, seed=14161, alpha=0.02, flash_pA=0.0, u_dep=p4.r3.u_dep, params=p3)
    r4 = run_adexeph_glo_trial(net, seed=14161, alpha=0.02, stim_pA=0.0, u_dep=p4.r3.u_dep, g_ctx_pA=0.0, g_fb=0.0, params=p4)
    assert r4["mean_active_error"] == r3["mean_active_error"]
    assert r4["mean_e_rate_hz"] == r3["mean_e_rate_hz"]
    assert r4["mean_pv_rate_hz"] == r3["mean_pv_rate_hz"]
    assert r4["v_pairwise_corr"] == r3["v_pairwise_corr"]


def test_r4_pre_p4_zero_future_stimulus_leakage():
    net = build_adexeph_network("lite")
    p = LiteR4Params(n_hab_seqs=1, seq_start_step=20, tail_steps=8)
    r_as = run_adexeph_glo_trial(net, seed=14151, hab_pattern="AAAA", probe_pattern="AAAA", params=p)
    r_ad = run_adexeph_glo_trial(net, seed=14151, hab_pattern="AAAA", probe_pattern="AAAB", params=p)
    for a in net.areas:
        assert r_as["pre_p4_hz"][a] == r_ad["pre_p4_hz"][a]
    assert r_as["yhat_p4"] == r_ad["yhat_p4"]


@pytest.mark.skipif(not RECEIPT_PATH.exists(), reason="Lite R4 v2 receipt not yet generated")
def test_r4_receipt_and_visuals():
    v1 = json.loads(V1_RECEIPT_PATH.read_text(encoding="utf-8"))
    assert v1["passed"] is False  # preserved negative lineage
    data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "techtree_lite_r4_glo_v2"
    assert data["passed"] is True
    assert data["empirical_omission_data_accessed"] is False
    assert data["total_aborts"] == 0
    assert data["max_pre_p4_leak_hz"] == 0.0
    assert data["repeat_run_check"]["max_rel_diff"] <= 0.01
    for gname, gval in data["gates"].items():
        assert gval is True, f"Gate failed: {gname}"
    vis = data["visualization"]
    assert set(vis.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in vis.items():
        assert not Path(rel).is_absolute(), f"{key} path must be repo-relative: {rel}"
        assert (ROOT / rel).exists(), f"Missing {key} figure: {ROOT / rel}"
