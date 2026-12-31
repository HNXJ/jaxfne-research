"""Unit tests for Tier 3 Large R7 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) DMS."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.large_r6_egm import LARGE_R6_V4_BASE_PARAMS
from jomission.omission_techtree.large_r7_dms import (
    LARGE_R7_BASE_PARAMS,
    LARGE_R7_DEV_SEEDS_20,
    LARGE_R7_DT005_SEEDS_6,
    LARGE_R7_PARAMS,
    generate_large_r7_v0_to_v3_figures,
    run_large_r7_qualification,
)
from jomission.omission_techtree.lite_r7_dms import DMSParams
from jomission.omission_techtree.mid_r7_dms import MID_R7_V2_PARAMS


def test_large_r7_seeds_and_firewall() -> None:
    assert len(LARGE_R7_DEV_SEEDS_20) == 20
    assert LARGE_R7_DEV_SEEDS_20 == list(range(16261, 16281))
    assert LARGE_R7_DT005_SEEDS_6 == list(range(16261, 16267))
    assert validate_techtree_seeds(LARGE_R7_DEV_SEEDS_20, tier="large") == LARGE_R7_DEV_SEEDS_20
    r7 = set(LARGE_R7_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16261))  # Large R1-R6 v1, locked [16127..16134], diag [16135..16138]
        | set(range(16281, 16301))  # reserved R8
        | set(range(16301, 16471))  # R3 v4-v6, R4 v2, R6 v2-v5
    )
    assert r7.isdisjoint(used_or_reserved)


def test_large_r7_frozen_carryover_params() -> None:
    assert LARGE_R7_PARAMS == MID_R7_V2_PARAMS
    assert LARGE_R7_PARAMS.g_wm_pA == 25.0
    assert LARGE_R7_PARAMS.g_choice_pA == 160.0
    assert LARGE_R7_PARAMS.g_om_pA == 0.0
    assert LARGE_R7_PARAMS.onset_mode == "schmitt"
    assert LARGE_R7_PARAMS.dwell_steps == 2

    assert LARGE_R7_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS
    assert LARGE_R7_BASE_PARAMS.r4.r3.r1.motor_gain == 0.32
    assert LARGE_R7_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0


def test_large_r7_guards_and_xla_cache_contract(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_large_r7_qualification(owner_authorized_large_r7=False)
    with pytest.raises(RuntimeError):
        run_large_r7_qualification(
            owner_authorized_large_r7=True,
            dms_params=DMSParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False


def test_large_r7_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


def test_large_r7_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("large")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 13.0,
        "V_mV_corr": 0.02,
    }
    n_t = 160
    base_trace = {
        "spike_chunks_20ms": np.zeros((n_t, net.n_neurons), dtype=np.float32),
        "m_wm_trace": np.full((n_t, 4), 0.5, dtype=np.float64),
        "dm_trace": np.zeros(n_t, dtype=np.float64),
        "dn_trace": np.zeros(n_t, dtype=np.float64),
        "pos_trace": np.zeros((n_t, 2), dtype=np.float64),
        "meta": {"sample_on": 20, "test_on": 80},
    }
    demo_m = {"trace": dict(base_trace)}
    demo_nm = {"trace": dict(base_trace)}
    summary_keys = [
        "CC_D060", "DD_D060", "CD_D060", "DC_D060",
        "CC_D100", "DD_D100", "CD_D100", "DC_D100",
        "CC_D180", "DD_D180", "CD_D180", "DC_D180",
        "CAC_dist", "CAD_dist", "NoStim",
    ]
    receipt = {
        "seeds": LARGE_R7_DEV_SEEDS_20,
        "passed": True,
        "params": {"g_wm_pA": 25.0, "g_choice_pA": 160.0},
        "contrasts": {
            "comp_match_d100": {"mean": 0.65, "se": 0.02},
            "comp_nonmatch_d100": {"mean": 0.70, "se": 0.02},
            "delta_px_nm_minus_m_y_d100": {"mean": 0.065, "se": 0.005},
            "delta_px_nm_minus_m_y_nowm": {"mean": 0.001, "se": 0.003},
            "delta_px_nm_minus_m_y_nocomp": {"mean": -0.001, "se": 0.003},
            "delta_px_nm_minus_m_y_alpha0": {"mean": 0.067, "se": 0.005},
        },
        "summaries": {k: {"delay_m_wm_s_mean": 0.0 if k == "NoStim" else 0.85} for k in summary_keys},
    }
    paths = generate_large_r7_v0_to_v3_figures(
        net, LARGE_R7_BASE_PARAMS, fig_dir, receipt, spont, demo_m, demo_nm
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r7_v1_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"
