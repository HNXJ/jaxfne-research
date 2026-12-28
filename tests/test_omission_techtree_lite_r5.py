"""Unit & receipt tests for Tier 1 Lite Rung 5 (fixation oglo).

Author: HN
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_V1_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json"
RECEIPT_V2_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json"
RECEIPT_V3_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json"
RECEIPT_V4_PATH = ROOT / "works/fixation-oglo/data/techtree_lite_r5_oglo_v4.json"

from jomission.omission_techtree.adexeph_tfne import (
    LOCKED_CONFIRMATORY_RANGES,
    build_adexeph_network,
)
from jomission.omission_techtree.lite_r4_glo import (
    LITE_R4_DEV_SEEDS_10,
    LITE_R4_V2_DEV_SEEDS_10,
    run_adexeph_glo_trial,
)
from jomission.omission_techtree.lite_r1_fixation import _exact_sign_flip_p
from jomission.omission_techtree.lite_r5_oglo import (
    LITE_R5_DEV_SEEDS_10,
    LITE_R5_V2_DEV_SEEDS_10,
    LITE_R5_V3_DEV_SEEDS_10,
    LITE_R5_V4_DEV_SEEDS_20,
    LiteR5Params,
    _exact_sign_flip_p_fast,
    build_oglo_schedule,
    run_adexeph_oglo_trial,
)


def test_r5_seed_firewall_and_disjointness() -> None:
    s1 = set(LITE_R5_DEV_SEEDS_10)
    s2 = set(LITE_R5_V2_DEV_SEEDS_10)
    s3 = set(LITE_R5_V3_DEV_SEEDS_10)
    s4 = set(LITE_R5_V4_DEV_SEEDS_20)
    assert len(s1) == 10 and len(s2) == 10 and len(s3) == 10 and len(s4) == 20
    assert LITE_R5_DEV_SEEDS_10 == list(range(14171, 14181))
    assert LITE_R5_V2_DEV_SEEDS_10 == list(range(14181, 14191))
    assert LITE_R5_V3_DEV_SEEDS_10 == list(range(14191, 14201))
    assert LITE_R5_V4_DEV_SEEDS_20 == list(range(14201, 14221))
    for a, b in ((s1, s2), (s1, s3), (s1, s4), (s2, s3), (s2, s4), (s3, s4)):
        assert a.isdisjoint(b)
    for lo, hi in LOCKED_CONFIRMATORY_RANGES:
        for sx in (s1, s2, s3, s4):
            assert sx.isdisjoint(range(lo, hi + 1))
    prior = (
        set(range(14101, 14111))
        | set(range(14111, 14121))
        | set(range(14141, 14151))
        | set(LITE_R4_DEV_SEEDS_10)
        | set(LITE_R4_V2_DEV_SEEDS_10)
        | {14135, 14136, 14137, 14138}
    )
    for sx in (s1, s2, s3, s4):
        assert sx.isdisjoint(prior)


def test_r5_exact_sign_flip_fast_matches_reference() -> None:
    rng = np.random.default_rng(14201)
    for _ in range(5):
        d = rng.normal(loc=0.6, scale=1.1, size=10)
        assert _exact_sign_flip_p_fast(d) == _exact_sign_flip_p(d)
    assert np.isnan(_exact_sign_flip_p_fast(np.array([1.0, float("nan"), 2.0])))


def test_r5_schedule_pre_p4_identical_for_omit_and_std() -> None:
    params = LiteR5Params()
    p4_step = params.r4.probe_p4_step
    s_omit = build_oglo_schedule(params, "AAAA", "AAA_", jitter=False)
    s_std = build_oglo_schedule(params, "AAAA", "AAAA", jitter=False)
    pre_omit = {k: v for k, v in s_omit.items() if k < p4_step}
    pre_std = {k: v for k, v in s_std.items() if k < p4_step}
    assert pre_omit == pre_std
    assert p4_step not in s_omit
    assert s_std[p4_step] == "A"


def test_r5_gom0_cross_path_bitwise_parity_with_r4() -> None:
    net = build_adexeph_network("lite")
    params = LiteR5Params()
    p4 = params.r4
    r4_res = run_adexeph_glo_trial(
        net,
        seed=14137,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        alpha=0.02,
        stim_pA=0.0,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        params=p4,
    )
    r5_res = run_adexeph_oglo_trial(
        net,
        seed=14137,
        hab_pattern="AAAA",
        probe_pattern="AAAA",
        jitter=False,
        alpha=0.02,
        stim_pA=0.0,
        u_dep=p4.r3.u_dep,
        g_ctx_pA=p4.g_ctx_pA,
        g_fb=p4.g_fb,
        g_om_pA=0.0,
        params=params,
    )
    assert r5_res["mean_e_rate_hz"] == r4_res["mean_e_rate_hz"]
    assert r5_res["mean_pv_rate_hz"] == r4_res["mean_pv_rate_hz"]
    assert r5_res["v_pairwise_corr"] == r4_res["v_pairwise_corr"]
    assert r5_res["mean_active_error"] == r4_res["mean_active_error"]
    assert np.array_equal(r5_res["yhat_p4"], r4_res["yhat_p4"])
    assert np.array_equal(r5_res["T_final"], r4_res["T_final"])
    assert np.array_equal(r5_res["e_p4_mean"], r4_res["e_p4_mean"])


def test_r5_pre_p4_zero_leakage_omit_vs_std() -> None:
    net = build_adexeph_network("lite")
    params = LiteR5Params()
    p4 = params.r4
    r_omit = run_adexeph_oglo_trial(
        net, seed=14137, hab_pattern="AAAA", probe_pattern="AAA_", jitter=False,
        alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params,
    )
    r_std = run_adexeph_oglo_trial(
        net, seed=14137, hab_pattern="AAAA", probe_pattern="AAAA", jitter=False,
        alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=params.g_om_pA, params=params,
    )
    for area in net.areas:
        assert r_omit["pre_p4_hz"][area] == r_std["pre_p4_hz"][area]


def test_r5_c0_noctx_automatic_zero_eom() -> None:
    net = build_adexeph_network("lite")
    params = LiteR5Params()
    p4 = params.r4
    r_c0 = run_adexeph_oglo_trial(
        net, seed=14137, hab_pattern="AAAA", probe_pattern="AAA_", jitter=False,
        alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=0.0, g_fb=0.0, g_om_pA=params.g_om_pA, params=params,
    )
    assert r_c0["e_om_mean"] == [0.0, 0.0]
    assert r_c0["i_om_realized_mean_pA"] == [0.0, 0.0]
    assert r_c0["max_yhat"] == 0.0


def test_r5_v1_to_v3_negatives_preserved() -> None:
    for path, schema in (
        (RECEIPT_V1_PATH, "techtree_lite_r5_oglo_v1"),
        (RECEIPT_V2_PATH, "techtree_lite_r5_oglo_v2"),
        (RECEIPT_V3_PATH, "techtree_lite_r5_oglo_v3"),
    ):
        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema"] == schema
        assert data["empirical_omission_data_accessed"] is False
        assert data["passed"] is False


def test_r5_v4_receipt_and_v0_to_v3_figures() -> None:
    assert RECEIPT_V4_PATH.exists()
    data = json.loads(RECEIPT_V4_PATH.read_text(encoding="utf-8"))
    assert data["schema"] == "techtree_lite_r5_oglo_v4"
    assert data["parent_negative_receipts"] == [
        "works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json",
        "works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json",
        "works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json",
    ]
    assert data["seeds"] == LITE_R5_V4_DEV_SEEDS_20
    assert data["empirical_omission_data_accessed"] is False
    # Honest observed truth: sole failed sub-check is NoStim p_temp_om_mean = 0.0606 vs < 0.05 (e_om == 0.0)
    assert data["passed"] is False
    gates = data["gates"]
    for key in (
        "R5-G1_parity_psth_aborts_and_zero_leak",
        "R5-G3_continuous_16s_fixation",
        "R5-G4b_omission_vs_controls_and_v1_silence",
        "R5-G4c_identity_flip_and_c0_collapse",
        "R5-G4d_r4_glo_backward_compat",
        "R5-G5_dt005_and_determinism",
        "R5-G6_visualizations_generated",
    ):
        assert gates[key] is True, f"Expected True for {key}"
    assert gates["R5-G2_admissibility_bounds_and_stationarity"] is False
    assert gates["R5-G4a_tempo_entrainment_specificity"] is False
    assert gates["R5-G4_oglo_dissociation_and_compat"] is False
    assert data["total_aborts"] == 0
    assert data["dt_005_check"]["all_completed"] is True
    assert data["dt_005_check"]["all_zero_aborts"] is True
    assert data["repeat_run_check"]["max_rel_diff"] == 0.0
    assert data["conditions"]["NoStim"]["e_om_mean"]["A"]["mean"] == 0.0
    assert data["conditions"]["NoStim"]["e_om_mean"]["B"]["mean"] == 0.0
    vis = data["visualization"]
    assert set(vis.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in vis.items():
        assert not rel.startswith("/"), f"{key} path must be repo-relative: {rel}"
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/tiny {key}: {p}"
