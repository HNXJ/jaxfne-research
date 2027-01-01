"""Unit tests for Tier 4 Extra R5 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) fixation OGLO."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r4_glo import EXTRA_R4_V4_PARAMS
from jomission.omission_techtree.extra_r5_oglo import (
    EXTRA_R5_DEV_SEEDS_20,
    EXTRA_R5_KAPPA_OSC,
    EXTRA_R5_OM_LAG_STEPS,
    EXTRA_R5_OM_WIN_OFFSET_STEPS,
    EXTRA_R5_PARAMS,
    EXTRA_R5_V2_DEV_SEEDS_20,
    EXTRA_R5_V2_PARAMS,
    EXTRA_R5_V2_W_CONC_THR,
    _verify_extra_r4_cross_path_parity,
    generate_extra_r5_v0_to_v3_figures,
    run_extra_oglo_trial,
    run_extra_r5_qualification,
)
from jomission.omission_techtree.lite_r5_oglo import (
    OGLO_COND_NAMES,
    LiteR5Params,
    run_adexeph_oglo_trial,
)


def test_extra_r5_seeds_and_firewall() -> None:
    assert len(EXTRA_R5_DEV_SEEDS_20) == 20
    assert EXTRA_R5_DEV_SEEDS_20 == list(range(17391, 17411))
    assert validate_techtree_seeds(EXTRA_R5_DEV_SEEDS_20, tier="extra") == EXTRA_R5_DEV_SEEDS_20
    r5 = set(EXTRA_R5_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # reserved legacy R5-R8 block
        | set(range(17301, 17391))  # R1 v2, R3 v2-v3, R4 v2-v4
    )
    assert r5.isdisjoint(used_or_locked)


def test_extra_r5_params_single_delta() -> None:
    base = LiteR5Params()
    assert EXTRA_R5_OM_WIN_OFFSET_STEPS == 4
    assert EXTRA_R5_OM_LAG_STEPS == 2
    assert EXTRA_R5_KAPPA_OSC == 0.85
    assert EXTRA_R5_PARAMS == LiteR5Params(
        r4=EXTRA_R4_V4_PARAMS,
        om_win_offset_steps=4,
        om_lag_steps=2,
        kappa_osc=0.85,
    )
    assert EXTRA_R5_PARAMS.om_win_start == 809
    assert EXTRA_R5_PARAMS.om_win_end == 817
    assert EXTRA_R5_PARAMS.r4.r3.r1.kp_sens_pA == 320.0
    assert EXTRA_R5_PARAMS.r4.r3.r1.motor_gain == 0.20
    assert EXTRA_R5_PARAMS.r4.max_total_s == 30.6
    for field_name in base.__dataclass_fields__:
        if field_name in ("r4", "om_win_offset_steps", "om_lag_steps", "kappa_osc"):
            continue
        assert getattr(EXTRA_R5_PARAMS, field_name) == getattr(base, field_name)


def test_extra_r5_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_extra_r5_qualification(owner_authorized_extra_r5=False)


def test_enable_xla_cache_dict_contract(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False
    assert bool(info.get("enabled", False)) is False


def test_run_extra_oglo_trial_exact_parity_with_lite_r5() -> None:
    net = build_adexeph_network("lite")
    p_lite = LiteR5Params()
    ref = run_adexeph_oglo_trial(
        net,
        seed=14171,
        hab_pattern="AAAA",
        probe_pattern="AAA_",
        alpha=0.02,
        stim_pA=p_lite.r4.stim_pA,
        u_dep=p_lite.r4.r3.u_dep,
        g_ctx_pA=p_lite.r4.g_ctx_pA,
        g_fb=p_lite.r4.g_fb,
        g_om_pA=p_lite.g_om_pA,
        params=p_lite,
        active_duration_override_s=1.0,
    )
    got = run_extra_oglo_trial(
        net,
        seed=14171,
        hab_pattern="AAAA",
        probe_pattern="AAA_",
        alpha=0.02,
        stim_pA=p_lite.r4.stim_pA,
        u_dep=p_lite.r4.r3.u_dep,
        g_ctx_pA=p_lite.r4.g_ctx_pA,
        g_fb=p_lite.r4.g_fb,
        g_om_pA=p_lite.g_om_pA,
        params=p_lite,
        active_duration_override_s=1.0,
    )
    assert got["mean_e_rate_hz"] == ref["mean_e_rate_hz"]
    assert got["mean_pv_rate_hz"] == ref["mean_pv_rate_hz"]
    assert got["v_pairwise_corr"] == ref["v_pairwise_corr"]
    assert got["mean_active_error"] == ref["mean_active_error"]
    assert got["n_ctrl_steps"] == ref["n_ctrl_steps"]
    assert got["ev_r4_lag_hz"] == got["ev_r4_hz"]


def test_extra_r5_network_cross_path_parity() -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    assert list(net.areas) == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]
    parity = _verify_extra_r4_cross_path_parity(net, seed=17391, params=EXTRA_R5_PARAMS)
    assert parity["passed"] is True
    assert parity["max_rate_diff_hz"] == 0.0
    assert parity["max_v_corr_diff"] == 0.0
    assert parity["max_yhat_diff"] == 0.0
    assert parity["max_t_mat_diff"] == 0.0
    assert parity["max_e_prev_diff"] == 0.0


def test_extra_r5_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }

    def _fake_tr(n_ab: int = 0) -> dict:
        n_t = 40
        return {
            "n_aborted": n_ab,
            "trace": {
                "r": np.linspace(0.5, 0.2, n_t),
                "p_temp": np.linspace(0.0, 0.5, n_t),
                "e_om": np.zeros((n_t, 2), dtype=np.float64),
            },
        }

    cond_stub = {
        "p_temp_om_mean": {"mean": 0.4, "se": 0.05},
        "om_hz": {"PFC": {"mean": 5.0, "se": 0.5}, "V1": {"mean": 2.0, "se": 0.3}},
        "id_bias_om_hz": {"mean": 4.0, "se": 1.0},
    }
    receipt = {
        "seeds": EXTRA_R5_DEV_SEEDS_20,
        "passed": True,
        "conditions": {c: cond_stub for c in OGLO_COND_NAMES},
    }
    paths = generate_extra_r5_v0_to_v3_figures(
        net,
        EXTRA_R5_PARAMS,
        fig_dir,
        receipt,
        spont,
        _fake_tr(1),
        _fake_tr(0),
        _fake_tr(0),
        _fake_tr(0),
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for rel in paths.values():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/")
        assert (tmp_path / rel).stat().st_size > 1000


def test_extra_r5_v2_seeds_and_single_delta() -> None:
    assert len(EXTRA_R5_V2_DEV_SEEDS_20) == 20
    assert EXTRA_R5_V2_DEV_SEEDS_20 == list(range(17411, 17431))
    assert validate_techtree_seeds(EXTRA_R5_V2_DEV_SEEDS_20, tier="extra") == EXTRA_R5_V2_DEV_SEEDS_20
    v2 = set(EXTRA_R5_V2_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # reserved legacy R5-R8 block
        | set(range(17301, 17411))  # R1 v2, R3 v2-v3, R4 v2-v4, R5 v1
    )
    assert v2.isdisjoint(used_or_locked)
    assert EXTRA_R5_V2_W_CONC_THR == 0.10
    assert EXTRA_R5_V2_PARAMS.w_conc_thr == 0.10
    for field_name in LiteR5Params().__dataclass_fields__:
        if field_name == "w_conc_thr":
            continue
        assert getattr(EXTRA_R5_V2_PARAMS, field_name) == getattr(EXTRA_R5_PARAMS, field_name)
