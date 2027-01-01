"""Unit tests for Tier 4 Extra R1 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) fixation."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r1_fixation import (
    EXTRA_R1_DEV_SEEDS_10,
    EXTRA_R1_V2_DEV_SEEDS_10,
    EXTRA_R1_V2_PARAMS,
    generate_extra_r1_v0_to_v3_figures,
    run_extra_r1_qualification,
)
from jomission.omission_techtree.lite_r1_fixation import LiteR1Params


def test_extra_r1_seeds_and_firewall() -> None:
    assert len(EXTRA_R1_DEV_SEEDS_10) == 10
    assert EXTRA_R1_DEV_SEEDS_10 == list(range(17101, 17111))
    assert validate_techtree_seeds(EXTRA_R1_DEV_SEEDS_10, tier="extra") == EXTRA_R1_DEV_SEEDS_10
    s = set(EXTRA_R1_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(17127, 17135)))  # locked confirmatory
    assert s.isdisjoint(set(range(17135, 17139)))  # diagnostic
    with pytest.raises(RuntimeError):
        validate_techtree_seeds([17127], tier="extra")


def test_extra_r1_auth_guard_and_xla_cache_contract(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_extra_r1_qualification(owner_authorized_extra_r1=False)
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False


def test_extra_r1_network_shape() -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    assert list(net.areas) == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]


def test_extra_r1_frozen_params() -> None:
    p = LiteR1Params()
    assert p.dt_ms == 0.1
    assert p.alpha_eph == 0.02
    assert p.motor_gain == 0.45
    assert p.kp_sens_pA == 180.0
    assert p.kd_sens_pA == 55.0


def test_extra_r1_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 14.0,
        "V_mV_corr": 0.02,
    }
    trial_v2 = {
        "_trace": {
            "spikes_1ms": np.zeros((2000, net.n_neurons), dtype=np.float32),
            "traj_p": np.zeros((100, 2), dtype=np.float64),
            "traj_r": np.linspace(3.0, 0.4, 100),
        }
    }
    arm_stat = {"mean": 0.42, "ci95_low": 0.39, "ci95_high": 0.45}
    receipt = {
        "seeds": EXTRA_R1_DEV_SEEDS_10,
        "arms": {
            k: {"active_err": dict(arm_stat)}
            for k in ("adexeph_alpha002", "adexeph_alpha000", "case2_pd_ref", "zero_action", "shuffled_case2")
        },
        "area_rates_alpha002": {
            a: {"E": {"mean": 7.0}, "PV": {"mean": 9.0}} for a in net.areas
        },
    }
    paths = generate_extra_r1_v0_to_v3_figures(net, spont, trial_v2, receipt, fig_dir)
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/extra_r1_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"


def test_extra_r1_v2_seeds_and_single_delta() -> None:
    assert len(EXTRA_R1_V2_DEV_SEEDS_10) == 10
    assert EXTRA_R1_V2_DEV_SEEDS_10 == list(range(17301, 17311))
    assert validate_techtree_seeds(EXTRA_R1_V2_DEV_SEEDS_10, tier="extra") == EXTRA_R1_V2_DEV_SEEDS_10
    s2 = set(EXTRA_R1_V2_DEV_SEEDS_10)
    assert s2.isdisjoint(set(range(17101, 17111)))  # v1
    assert s2.isdisjoint(set(range(17127, 17135)))  # locked confirmatory
    assert s2.isdisjoint(set(range(17135, 17139)))  # diagnostic

    d0 = asdict(LiteR1Params())
    d2 = asdict(EXTRA_R1_V2_PARAMS)
    assert [k for k in d0 if d0[k] != d2[k]] == ["kp_sens_pA"]
    assert d0["kp_sens_pA"] == 180.0
    assert d2["kp_sens_pA"] == 320.0
    assert d2["max_sens_pA"] == 340.0
    assert d2["alpha_eph"] == 0.02


def test_extra_r1_v2_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 14.0,
        "V_mV_corr": 0.02,
    }
    trial_v2 = {
        "_trace": {
            "spikes_1ms": np.zeros((2000, net.n_neurons), dtype=np.float32),
            "traj_p": np.zeros((100, 2), dtype=np.float64),
            "traj_r": np.linspace(3.0, 0.4, 100),
        }
    }
    arm_stat = {"mean": 0.38, "ci95_low": 0.34, "ci95_high": 0.42}
    receipt = {
        "seeds": EXTRA_R1_V2_DEV_SEEDS_10,
        "arms": {
            k: {"active_err": dict(arm_stat)}
            for k in ("adexeph_alpha002", "adexeph_alpha000", "case2_pd_ref", "zero_action", "shuffled_case2")
        },
        "area_rates_alpha002": {
            a: {"E": {"mean": 7.0}, "PV": {"mean": 9.0}} for a in net.areas
        },
    }
    paths = generate_extra_r1_v0_to_v3_figures(
        net, spont, trial_v2, receipt, fig_dir, fig_prefix="extra_r1_v2", label_prefix="Extra R1 v2"
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/extra_r1_v2_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"
