"""Unit tests for Tier 4 Extra R8 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) GDMS."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r6_egm import EXTRA_R6_BASE_PARAMS
from jomission.omission_techtree.extra_r7_dms import EXTRA_R7_BASE_PARAMS
from jomission.omission_techtree.extra_r8_gdms import (
    EXTRA_R8_BASE_PARAMS,
    EXTRA_R8_DEV_SEEDS_20,
    EXTRA_R8_DT005_SEEDS_6,
    EXTRA_R8_PARAMS,
    generate_extra_r8_v0_to_v3_figures,
    run_extra_gdms_trial,
    run_extra_r8_qualification,
)
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params
from jomission.omission_techtree.lite_r8_gdms import (
    GDMSParams,
    _mix_cd,
    run_adexeph_gdms_trial,
)


def test_extra_r8_seeds_and_firewall() -> None:
    assert len(EXTRA_R8_DEV_SEEDS_20) == 20
    assert EXTRA_R8_DEV_SEEDS_20 == list(range(17531, 17551))
    assert EXTRA_R8_DT005_SEEDS_6 == list(range(17531, 17537))
    assert validate_techtree_seeds(EXTRA_R8_DEV_SEEDS_20, tier="extra") == EXTRA_R8_DEV_SEEDS_20
    r8 = set(EXTRA_R8_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # legacy reserved
        | set(range(17301, 17531))  # R1 v2, R3 v2-v3, R4 v2-v4, R5 v1-v2, R6 v1-v2, R7 v1
    )
    assert r8.isdisjoint(used_or_locked)


def test_extra_r8_zero_shot_frozen_params() -> None:
    assert EXTRA_R8_PARAMS == GDMSParams()
    assert EXTRA_R8_PARAMS.g_wm_pA == 45.0
    assert EXTRA_R8_PARAMS.g_choice_pA == 160.0
    assert EXTRA_R8_PARAMS.g_om_pA == 0.0
    assert EXTRA_R8_BASE_PARAMS == EXTRA_R6_BASE_PARAMS
    assert EXTRA_R8_BASE_PARAMS == EXTRA_R7_BASE_PARAMS
    assert EXTRA_R8_BASE_PARAMS.r4.r3.r1.kp_sens_pA == 320.0
    assert EXTRA_R8_BASE_PARAMS.r4.r3.r1.motor_gain == 0.24
    assert EXTRA_R8_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0
    assert EXTRA_R8_BASE_PARAMS.r4.max_total_s - EXTRA_R8_BASE_PARAMS.r4.active_duration_s == 14.0


def test_extra_r8_guards(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_extra_r8_qualification(owner_authorized_extra_r8=False)
    with pytest.raises(RuntimeError):
        run_extra_r8_qualification(
            owner_authorized_extra_r8=True,
            gdms_params=GDMSParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert info.get("enabled") is False


def test_extra_r8_exact_parity_with_lite_r8_gdms() -> None:
    net = build_adexeph_network("lite")
    ref = run_adexeph_gdms_trial(
        net, seed=14461, sample_mix={"C": 1.0}, test_mix=_mix_cd(0.5), delay_steps=50,
        gdms_params=GDMSParams(), base_params=LiteR6Params(),
    )
    got = run_extra_gdms_trial(
        net, seed=14461, sample_mix={"C": 1.0}, test_mix=_mix_cd(0.5), delay_steps=50,
        gdms_params=GDMSParams(), base_params=LiteR6Params(),
    )
    for k in (
        "completed",
        "aborts",
        "err",
        "delay_m_l2",
        "delay_cos_ret",
        "test_d_match",
        "test_d_nonmatch",
        "test_d_diff",
        "test_pfc_s_choice",
        "delta_px",
    ):
        assert got[k] == ref[k]


def test_extra_r8_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820

    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }
    meta = {"sample_on": 20, "test_on": 80}
    demo = {
        "aborts": 0,
        "trace": {
            "spike_chunks_20ms": np.zeros((150, net.n_neurons), dtype=np.float32),
            "m_wm_trace": np.zeros((150, 4), dtype=np.float64),
            "dm_trace": np.zeros(150, dtype=np.float64),
            "dn_trace": np.zeros(150, dtype=np.float64),
            "pos_trace": np.zeros((150, 2), dtype=np.float64),
            "meta": meta,
        },
    }
    receipt = {
        "seeds": EXTRA_R8_DEV_SEEDS_20,
        "passed": True,
        "params": {"g_wm_pA": 45.0, "g_choice_pA": 160.0},
        "psychometric_lams": [0.0, 0.25, 0.5, 0.75, 1.0],
        "psychometric_d_diff": [-0.5, -0.2, 0.1, 0.5, 0.7],
        "psychometric_dpx": [-0.02, -0.01, 0.01, 0.03, 0.04],
        "spearman_d_diff": 1.0,
        "spearman_dpx": 1.0,
        "summaries": {
            "AC_AC": {"test_d_diff_mean": -0.5, "delay_cos_ret_mean": 0.97},
            "AC_C": {"test_d_diff_mean": 0.03},
            "AC_BD": {"test_d_diff_mean": 0.8},
        },
        "contrasts": {
            k: {"mean": 0.03, "se": 0.005, "ci95_high": 0.0398}
            for k in (
                "delta_px_nm_minus_m_y_d100",
                "delta_px_nm_minus_m_y_nowm",
                "delta_px_nm_minus_m_y_nocomp",
                "delta_px_nm_minus_m_y_alpha0",
            )
        },
    }
    paths = generate_extra_r8_v0_to_v3_figures(
        net, EXTRA_R8_BASE_PARAMS, fig_dir, receipt, spont, demo, demo, demo
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for rel in paths.values():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/")
        assert (tmp_path / rel).stat().st_size > 1000
