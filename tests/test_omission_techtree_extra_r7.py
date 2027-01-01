"""Unit tests for Tier 4 Extra R7 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) DMS."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r6_egm import EXTRA_R6_BASE_PARAMS
from jomission.omission_techtree.extra_r7_dms import (
    EXTRA_R7_BASE_PARAMS,
    EXTRA_R7_DEV_SEEDS_20,
    EXTRA_R7_DT005_SEEDS_6,
    EXTRA_R7_PARAMS,
    _single_trial_bacc,
    generate_extra_r7_v0_to_v3_figures,
    run_extra_dms_trial,
    run_extra_r7_qualification,
)
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params
from jomission.omission_techtree.lite_r7_dms import (
    DMS_V3_PARAMS,
    DMSParams,
    run_adexeph_dms_trial,
)


def test_extra_r7_seeds_and_firewall() -> None:
    assert len(EXTRA_R7_DEV_SEEDS_20) == 20
    assert EXTRA_R7_DEV_SEEDS_20 == list(range(17511, 17531))
    assert EXTRA_R7_DT005_SEEDS_6 == list(range(17511, 17517))
    assert validate_techtree_seeds(EXTRA_R7_DEV_SEEDS_20, tier="extra") == EXTRA_R7_DEV_SEEDS_20
    r7 = set(EXTRA_R7_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # Extra R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17171, 17211))  # legacy reserved
        | set(range(17301, 17511))  # R1 v2, R3 v2-v3, R4 v2-v4, R5 v1-v2, R6 v1-v2
    )
    assert r7.isdisjoint(used_or_locked)


def test_extra_r7_zero_shot_frozen_params() -> None:
    assert EXTRA_R7_PARAMS == DMS_V3_PARAMS
    assert EXTRA_R7_PARAMS.g_wm_pA == 45.0
    assert EXTRA_R7_PARAMS.g_choice_pA == 160.0
    assert EXTRA_R7_PARAMS.g_om_pA == 0.0
    assert EXTRA_R7_BASE_PARAMS == EXTRA_R6_BASE_PARAMS
    assert EXTRA_R7_BASE_PARAMS.r4.r3.r1.kp_sens_pA == 320.0
    assert EXTRA_R7_BASE_PARAMS.r4.r3.r1.motor_gain == 0.24
    assert EXTRA_R7_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0
    assert EXTRA_R7_BASE_PARAMS.r4.max_total_s - EXTRA_R7_BASE_PARAMS.r4.active_duration_s == 14.0


def test_extra_r7_guards_and_single_trial_bacc(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_extra_r7_qualification(owner_authorized_extra_r7=False)
    with pytest.raises(RuntimeError):
        run_extra_r7_qualification(
            owner_authorized_extra_r7=True,
            dms_params=DMSParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert info.get("enabled") is False

    by_seed = {
        1: {"CC": {"delta_px": -0.02}, "CD": {"delta_px": 0.03}},
        2: {"CC": {"delta_px": 0.01}, "CD": {"delta_px": 0.04}},
    }
    res = _single_trial_bacc(by_seed, [1, 2], ["CC"], ["CD"], metric="delta_px", threshold=0.0)
    assert res["tnr"] == 0.5
    assert res["tpr"] == 1.0
    assert res["balanced_acc"] == 0.75
    assert res["n_match"] == 2
    assert res["n_nonmatch"] == 2
    by_seed_nan = {
        1: {"CC": {"delta_px": float("nan")}, "CD": {"delta_px": 0.03}},
        2: {"CC": {"delta_px": -0.01}, "CD": {"delta_px": float("inf")}},
    }
    res_nan = _single_trial_bacc(by_seed_nan, [1, 2], ["CC"], ["CD"], metric="delta_px", threshold=0.0)
    assert res_nan["tnr"] == 0.5
    assert res_nan["tpr"] == 0.5
    assert res_nan["balanced_acc"] == 0.5


def test_extra_r7_exact_parity_with_lite_r7_dms() -> None:
    net = build_adexeph_network("lite")
    ref = run_adexeph_dms_trial(
        net, seed=14441, sample_tok="C", test_tok="D", delay_steps=50,
        dms_params=DMS_V3_PARAMS, base_params=LiteR6Params(),
    )
    got = run_extra_dms_trial(
        net, seed=14441, sample_tok="C", test_tok="D", delay_steps=50,
        dms_params=DMS_V3_PARAMS, base_params=LiteR6Params(),
    )
    for k in (
        "completed",
        "aborts",
        "err",
        "delay_m_wm_sel",
        "test_d_match",
        "test_d_nonmatch",
        "test_pfc_s_choice",
        "delta_px",
    ):
        assert got[k] == ref[k]


def test_extra_r7_plotter_contract(tmp_path) -> None:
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
        "seeds": EXTRA_R7_DEV_SEEDS_20,
        "passed": True,
        "params": {"g_wm_pA": 45.0, "g_choice_pA": 160.0},
        "summaries": {
            k: {"delay_m_wm_s_mean": 0.85 if k != "NoStim" else 0.0}
            for k in (
                "CC_D060", "DD_D060", "CD_D060", "DC_D060",
                "CC_D100", "DD_D100", "CD_D100", "DC_D100",
                "CC_D180", "DD_D180", "CD_D180", "DC_D180",
                "CAC_dist", "CAD_dist", "NoStim",
            )
        },
        "contrasts": {
            k: {"mean": 0.5, "se": 0.05, "ci95_high": 0.598}
            for k in (
                "comp_match_d100",
                "comp_nonmatch_d100",
                "delta_px_nm_minus_m_y_d100",
                "delta_px_nm_minus_m_y_nowm",
                "delta_px_nm_minus_m_y_nocomp",
                "delta_px_nm_minus_m_y_alpha0",
            )
        },
    }
    paths = generate_extra_r7_v0_to_v3_figures(
        net, EXTRA_R7_BASE_PARAMS, fig_dir, receipt, spont, demo, demo
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for rel in paths.values():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/")
        assert (tmp_path / rel).stat().st_size > 1000
