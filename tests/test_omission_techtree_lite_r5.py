"""Unit & receipt tests for Tier 1 Lite Rung 5 (fixation oglo).

Author: HN
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "works/fixation-oglo/data"
RECEIPT_PATHS = {
    f"v{i}": DATA_DIR / f"techtree_lite_r5_oglo_v{i}.json" for i in range(1, 10)
}

from jomission.omission_techtree.adexeph_tfne import (
    LOCKED_CONFIRMATORY_RANGES,
    build_adexeph_network,
)
from jomission.omission_techtree.lite_r1_fixation import _exact_sign_flip_p
from jomission.omission_techtree.lite_r4_glo import (
    LITE_R4_DEV_SEEDS_10,
    LITE_R4_V2_DEV_SEEDS_10,
    run_adexeph_glo_trial,
)
from jomission.omission_techtree.lite_r5_oglo import (
    LITE_R5_DEV_SEEDS_10,
    LITE_R5_V2_DEV_SEEDS_10,
    LITE_R5_V3_DEV_SEEDS_10,
    LITE_R5_V4_DEV_SEEDS_20,
    LITE_R5_V5_DEV_SEEDS_20,
    LITE_R5_V6_DEV_SEEDS_20,
    LITE_R5_V7_DEV_SEEDS_20,
    LITE_R5_V8_DEV_SEEDS_20,
    LITE_R5_V9_DEV_SEEDS_20,
    LiteR5Params,
    _exact_sign_flip_p_fast,
    build_oglo_schedule,
    run_adexeph_oglo_trial,
)


def test_r5_seed_firewall_and_disjointness() -> None:
    seed_lists = [
        LITE_R5_DEV_SEEDS_10,
        LITE_R5_V2_DEV_SEEDS_10,
        LITE_R5_V3_DEV_SEEDS_10,
        LITE_R5_V4_DEV_SEEDS_20,
        LITE_R5_V5_DEV_SEEDS_20,
        LITE_R5_V6_DEV_SEEDS_20,
        LITE_R5_V7_DEV_SEEDS_20,
        LITE_R5_V8_DEV_SEEDS_20,
        LITE_R5_V9_DEV_SEEDS_20,
    ]
    expected_lengths = [10, 10, 10, 20, 20, 20, 20, 20, 20]
    for sl, n in zip(seed_lists, expected_lengths):
        assert len(sl) == n
        assert len(set(sl)) == n
    assert LITE_R5_DEV_SEEDS_10 == list(range(14171, 14181))
    assert LITE_R5_V2_DEV_SEEDS_10 == list(range(14181, 14191))
    assert LITE_R5_V3_DEV_SEEDS_10 == list(range(14191, 14201))
    assert LITE_R5_V4_DEV_SEEDS_20 == list(range(14201, 14221))
    assert LITE_R5_V5_DEV_SEEDS_20 == list(range(14221, 14241))
    assert LITE_R5_V6_DEV_SEEDS_20 == list(range(14241, 14261))
    assert LITE_R5_V7_DEV_SEEDS_20 == list(range(14261, 14281))
    assert LITE_R5_V8_DEV_SEEDS_20 == list(range(14281, 14301))
    assert LITE_R5_V9_DEV_SEEDS_20 == list(range(14301, 14321))
    sets = [set(sl) for sl in seed_lists]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j])
    for lo, hi in LOCKED_CONFIRMATORY_RANGES:
        for sx in sets:
            assert sx.isdisjoint(range(lo, hi + 1))
    prior = (
        set(range(14101, 14111))
        | set(range(14111, 14121))
        | set(range(14141, 14151))
        | set(LITE_R4_DEV_SEEDS_10)
        | set(LITE_R4_V2_DEV_SEEDS_10)
        | {14135, 14136, 14137, 14138}
    )
    for sx in sets:
        assert sx.isdisjoint(prior)


def test_r5_exact_sign_flip_fast_matches_reference() -> None:
    rng = np.random.default_rng(14201)
    for _ in range(10):
        d = rng.normal(loc=0.4, scale=1.0, size=10)
        assert np.isclose(_exact_sign_flip_p_fast(d), _exact_sign_flip_p(d), atol=1e-12)
    assert np.isnan(_exact_sign_flip_p_fast(np.array([1.0, float("nan"), 2.0])))
    assert np.isnan(_exact_sign_flip_p_fast(np.array([])))


def test_r5_schedule_and_jitter_properties() -> None:
    params = LiteR5Params()
    ao = build_oglo_schedule(params, "AAAA", "AAA_", jitter=False)
    bo = build_oglo_schedule(params, "AAAB", "AAA_", jitter=False)
    co = build_oglo_schedule(params, "AAA_", "____", jitter=False)
    jit = build_oglo_schedule(params, "AAAA", "AAA_", jitter=True)
    ns = build_oglo_schedule(params, "____", "____", jitter=False)
    assert ns == {}
    assert len(ao) == 4 * 4 * 5 + 3 * 5
    assert len(bo) == len(ao)
    assert len(co) == 4 * 3 * 5
    assert len(jit) == len(ao)
    assert any(k not in ao for k in jit)


def test_r5_cent_and_sveto_formulas() -> None:
    params = LiteR5Params()
    n_osc = len(params.osc_periods_s)
    # Uniform tempo weights -> w_conc == 0 -> c_ent == 0.0
    w_unif = np.full(n_osc, 1.0 / n_osc)
    w_conc_u = float(np.max(w_unif)) - (1.0 / n_osc)
    c_ent_u = float(np.clip((w_conc_u - params.w_conc_thr) / params.w_conc_width, 0.0, 1.0))
    assert c_ent_u == 0.0
    # Entrained weights (max >= 0.30) -> c_ent == 1.0
    w_ent = np.array([0.10, 0.15, 0.45, 0.18, 0.12])
    w_conc_e = float(np.max(w_ent)) - (1.0 / n_osc)
    c_ent_e = float(np.clip((w_conc_e - params.w_conc_thr) / params.w_conc_width, 0.0, 1.0))
    assert c_ent_e == 1.0
    # Present-tone envelope (y_env sum > 0.25) -> s_veto == 0.0
    s_veto_present = float(np.clip(1.0 - params.veto_gain * 0.30, 0.0, 1.0))
    assert s_veto_present == 0.0
    # Omission gap (y_env sum ~ 0.005) -> s_veto >= 0.95
    s_veto_om = float(np.clip(1.0 - params.veto_gain * 0.005, 0.0, 1.0))
    assert s_veto_om >= 0.95


def test_r5_exact_bitwise_parity_vs_frozen_r4_v2() -> None:
    net = build_adexeph_network("lite")
    params = LiteR5Params()
    p4 = params.r4
    r4_res = run_adexeph_glo_trial(
        net, seed=14137, hab_pattern="AAAA", probe_pattern="AAAA",
        alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, params=p4,
    )
    r5_res = run_adexeph_oglo_trial(
        net, seed=14137, hab_pattern="AAAA", probe_pattern="AAAA", jitter=False,
        alpha=0.02, stim_pA=p4.stim_pA, u_dep=p4.r3.u_dep, g_ctx_pA=p4.g_ctx_pA, g_fb=p4.g_fb, g_om_pA=0.0, params=params,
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


def test_r5_v1_to_v8_negatives_preserved() -> None:
    for i in range(1, 9):
        path = RECEIPT_PATHS[f"v{i}"]
        assert path.exists(), f"Missing preserved negative receipt: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema"] == f"techtree_lite_r5_oglo_v{i}"
        assert data["empirical_omission_data_accessed"] is False
        assert data["passed"] is False


def test_r5_v9_receipt_and_v0_to_v3_figures() -> None:
    path = RECEIPT_PATHS["v9"]
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "techtree_lite_r5_oglo_v9"
    assert data["parent_negative_receipts"] == [
        f"works/fixation-oglo/data/techtree_lite_r5_oglo_v{i}.json" for i in range(1, 9)
    ]
    assert data["seeds"] == LITE_R5_V9_DEV_SEEDS_20
    assert data["empirical_omission_data_accessed"] is False
    assert data["passed"] is True
    assert len(data["gates"]) == 10
    assert all(v is True for v in data["gates"].values())
    assert data["total_aborts"] == 0
    assert data["all_psth_complete"] is True
    assert data["max_pre_p4_leak_hz"] == 0.0
    assert data["parity_g1"]["passed"] is True
    assert data["conditions"]["NoStim"]["p_temp_om_mean"]["mean"] < 0.05
    assert data["conditions"]["NoStim"]["e_om_mean"]["A"]["mean"] == 0.0
    assert data["conditions"]["NoStim"]["e_om_mean"]["B"]["mean"] == 0.0
    # Present-tone fake omission current suppressed well below genuine omission
    assert (
        data["conditions"]["AAAA_std"]["i_om_realized_mean_pA"]["A"]["mean"]
        < data["conditions"]["AAAA_omit"]["i_om_realized_mean_pA"]["A"]["mean"]
    )
    dt005 = data["dt_005_check"]
    assert len(dt005["seeds"]) == 6
    assert dt005["all_completed"] is True
    assert dt005["all_zero_aborts"] is True
    assert dt005["pfc_aaaa_omit_minus_nostim_hz"] > 0.0
    assert dt005["id_flip_aaaa_minus_aaab_hz"] > 0.0
    assert data["repeat_run_check"]["max_rel_diff"] == 0.0
    vis = data["visualization"]
    assert set(vis.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in vis.items():
        assert not rel.startswith("/"), f"{key} path must be repo-relative: {rel}"
        p = ROOT / rel
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/tiny {key}: {p}"
