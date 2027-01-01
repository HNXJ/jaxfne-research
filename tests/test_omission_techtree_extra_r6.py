"""Unit tests for Tier 4 Extra R6 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) FourGLO EGM."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r6_egm import (
    EXTRA_R6_ACQ_MARGIN_S,
    EXTRA_R6_BASE_PARAMS,
    EXTRA_R6_DEV_SEEDS_20,
    EXTRA_R6_DT005_SEEDS_6,
    EXTRA_R6_EGM_PARAMS,
    EXTRA_R6_KD_SENS_PA,
    EXTRA_R6_KP_SENS_PA,
    EXTRA_R6_MOTOR_GAIN,
    EXTRA_R6_V2_DEV_SEEDS_60,
    EXTRA_R6_V2_DT005_SEEDS_6,
    _extra_r6_pair_contrast,
    generate_extra_r6_v0_to_v3_figures,
    run_extra_fourglo_egm_trial,
    run_extra_r6_qualification,
)
from jomission.omission_techtree.lite_r6_egm import EGMParams, run_adexeph_fourglo_egm_trial
from jomission.omission_techtree.lite_r6_fourglo import AAAB_HAB, LiteR6Params, _pair_contrast


def test_extra_r6_seeds_and_firewall() -> None:
    assert len(EXTRA_R6_DEV_SEEDS_20) == 20
    assert EXTRA_R6_DEV_SEEDS_20 == list(range(17431, 17451))
    assert EXTRA_R6_DT005_SEEDS_6 == list(range(17431, 17437))
    assert validate_techtree_seeds(EXTRA_R6_DEV_SEEDS_20, tier="extra") == EXTRA_R6_DEV_SEEDS_20
    r6 = set(EXTRA_R6_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # legacy reserved
        | set(range(17301, 17431))  # R1 v2, R3 v2-v3, R4 v2-v4, R5 v1-v2
    )
    assert r6.isdisjoint(used_or_locked)


def test_extra_r6_frozen_egm_and_controller() -> None:
    assert EXTRA_R6_EGM_PARAMS == EGMParams()
    assert EXTRA_R6_EGM_PARAMS.g_om_pA == 0.0
    assert EXTRA_R6_EGM_PARAMS.g_ctx_pA == 240.0
    assert EXTRA_R6_EGM_PARAMS.g_fb == 0.0
    assert EXTRA_R6_KP_SENS_PA == 320.0
    assert EXTRA_R6_MOTOR_GAIN == 0.24
    assert EXTRA_R6_KD_SENS_PA == 70.0
    assert EXTRA_R6_ACQ_MARGIN_S == 14.0
    assert EXTRA_R6_BASE_PARAMS.r4.max_total_s == 30.6

    base = LiteR6Params()
    for f in base.__dataclass_fields__:
        if f != "r4":
            assert getattr(EXTRA_R6_BASE_PARAMS, f) == getattr(base, f)
    for f in base.r4.r3.r1.__dataclass_fields__:
        if f in ("kp_sens_pA", "motor_gain", "kd_sens_pA"):
            continue
        assert getattr(EXTRA_R6_BASE_PARAMS.r4.r3.r1, f) == getattr(base.r4.r3.r1, f)


def test_extra_r6_guards_and_pair_contrast(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_extra_r6_qualification(owner_authorized_extra_r6=False)
    with pytest.raises(RuntimeError):
        run_extra_r6_qualification(
            owner_authorized_extra_r6=True,
            egm_params=EGMParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False

    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    b = [0.5, 1.0, 1.5, 2.0, 2.5]
    assert _extra_r6_pair_contrast(a, b) == _pair_contrast(a, b)


def test_extra_r6_exact_parity_with_lite_r6_egm() -> None:
    net = build_adexeph_network("lite")
    ref = run_adexeph_fourglo_egm_trial(
        net, seed=14181, hab_seqs=AAAB_HAB, probe_seq="AAAB",
        egm_params=EGMParams(), base_params=LiteR6Params(),
    )
    got = run_extra_fourglo_egm_trial(
        net, seed=14181, hab_seqs=AAAB_HAB, probe_seq="AAAB",
        egm_params=EGMParams(), base_params=LiteR6Params(),
    )
    assert got["completed"] == ref["completed"]
    assert got["aborts"] == ref["aborts"]
    assert got["err"] == ref["err"]
    assert got["v1_ch"] == ref["v1_ch"]
    assert got["pfc_s"] == ref["pfc_s"]
    assert got["T_mat"] == ref["T_mat"]
    assert got["ev"] == ref["ev"]
    assert got["ev_lag"] == got["ev"]


def test_extra_r6_network_and_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    assert list(net.areas) == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]

    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }
    demo = {
        "aborts": 1,
        "trace": {
            "spike_chunks_20ms": np.zeros((830, net.n_neurons), dtype=np.float32),
            "traj_r": np.linspace(0.5, 0.2, 830),
            "yhat_trace": np.zeros((830, 4), dtype=np.float64),
            "eprev_trace": np.zeros((830, 4), dtype=np.float64),
        },
    }
    receipt = {
        "seeds": EXTRA_R6_DEV_SEEDS_20,
        "passed": True,
        "r1_kp_sens_pA": 320.0,
        "r1_motor_gain": 0.24,
        "r1_kd_sens_pA": 70.0,
        "contrasts": {
            k: {"mean": 2.0}
            for k in (
                "expch_lo_v1_ch",
                "pure_ssa_v1_ch",
                "expch_lo_v1_matched",
                "rep_go_pfc",
                "rep_go_pfc_noctx",
                "nov_go_pfc",
                "nov_go_pfc_noctx",
            )
        },
        "summaries": {
            "AAAB_std": {"T_row0_mean": [0.05, 0.70, 0.05, 0.05]},
            "NoStim": {"T_row0_mean": [0.0, 0.0, 0.0, 0.0]},
        },
    }
    paths = generate_extra_r6_v0_to_v3_figures(
        net, EXTRA_R6_BASE_PARAMS, fig_dir, receipt, spont, demo
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for rel in paths.values():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/")
        assert (tmp_path / rel).stat().st_size > 1000


def test_extra_r6_v2_seeds_and_mc_sign_flip_n60() -> None:
    assert len(EXTRA_R6_V2_DEV_SEEDS_60) == 60
    assert EXTRA_R6_V2_DEV_SEEDS_60 == list(range(17451, 17511))
    assert EXTRA_R6_V2_DT005_SEEDS_6 == list(range(17451, 17457))
    assert validate_techtree_seeds(EXTRA_R6_V2_DEV_SEEDS_60, tier="extra") == EXTRA_R6_V2_DEV_SEEDS_60
    v2 = set(EXTRA_R6_V2_DEV_SEEDS_60)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # legacy reserved
        | set(range(17301, 17451))  # R1 v2, R3 v2-v3, R4 v2-v4, R5 v1-v2, R6 v1
    )
    assert v2.isdisjoint(used_or_locked)

    rng = np.random.default_rng(7)
    a = rng.normal(1.9, 5.0, size=60).tolist()
    b = np.zeros(60).tolist()
    r1 = _extra_r6_pair_contrast(a, b)
    r2 = _extra_r6_pair_contrast(a, b)
    assert r1 == r2
    assert r1["n"] == 60
    assert r1["p_sf_method"] == "mc_sign_flip_100000_seed20270101"
    assert 0.0 < r1["p_sf_two_sided"] <= 1.0
    z = _extra_r6_pair_contrast([0.0] * 60, [0.0] * 60)
    assert z["p_sf_two_sided"] == 1.0
    assert z["p_sf_method"] == "mc_sign_flip_100000_seed20270101"
