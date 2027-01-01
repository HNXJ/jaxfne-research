"""Unit tests for Tier 4 Extra R2 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) flash."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.extra_r1_fixation import EXTRA_R1_V2_PARAMS
from jomission.omission_techtree.extra_r2_flash import (
    EXTRA_AREA_COLORS,
    EXTRA_R2_DEV_SEEDS_10,
    EXTRA_R2_PARAMS,
    generate_extra_r2_v0_to_v3_figures,
    run_extra_r2_qualification,
)


def test_extra_r2_seeds_and_firewall() -> None:
    assert len(EXTRA_R2_DEV_SEEDS_10) == 10
    assert EXTRA_R2_DEV_SEEDS_10 == list(range(17111, 17121))
    assert validate_techtree_seeds(EXTRA_R2_DEV_SEEDS_10, tier="extra") == EXTRA_R2_DEV_SEEDS_10
    s = set(EXTRA_R2_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(17101, 17111)))  # R1 v1
    assert s.isdisjoint(set(range(17301, 17311)))  # R1 v2
    assert s.isdisjoint(set(range(17127, 17135)))  # locked confirmatory
    assert s.isdisjoint(set(range(17135, 17139)))  # diagnostic
    with pytest.raises(RuntimeError):
        validate_techtree_seeds([17127], tier="extra")


def test_extra_r2_params_carryover() -> None:
    assert EXTRA_R2_PARAMS.r1 == EXTRA_R1_V2_PARAMS
    assert EXTRA_R2_PARAMS.r1.kp_sens_pA == 320.0
    assert EXTRA_R2_PARAMS.flash_duration_steps == 3
    assert EXTRA_R2_PARAMS.evoked_window_ms == 120


def test_extra_r2_auth_guard_and_xla_cache_contract(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_extra_r2_qualification(owner_authorized_extra_r2=False)
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False


def test_extra_r2_network_shape() -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    areas = list(net.areas)
    assert areas == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]
    assert set(EXTRA_AREA_COLORS.keys()) == set(areas)


def test_extra_r2_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("extra")
    areas = list(net.areas)
    spont = {"spikes": np.zeros((10000, net.n_neurons), dtype=np.float32)}
    trial = {
        "_trace": {
            "spikes_1ms": np.zeros((100, net.n_neurons), dtype=np.float32),
            "traj_p": np.zeros((5, 2), dtype=np.float64),
            "traj_r": np.linspace(3.5, 0.5, 5),
            "traj_flash_on": np.array([False, True, True, True, False]),
        }
    }

    def _mk_metrics(base_ev: float) -> dict:
        return {
            "areas": {
                a: {
                    "evoked_e_hz": {"mean": base_ev, "ci95_low": base_ev - 0.5, "ci95_high": base_ev + 0.5},
                    "t20_all_finite": True,
                    "t20_ms": {"mean": 10.0 + 9.0 * i, "ci95_low": 9.0 + 9.0 * i, "ci95_high": 11.0 + 9.0 * i},
                }
                for i, a in enumerate(areas)
            },
            "_grand_causal_hz": {a: np.zeros(600, dtype=np.float64) for a in areas},
        }

    receipt = {"seeds": [17111]}
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    paths = generate_extra_r2_v0_to_v3_figures(
        net, spont, trial, _mk_metrics(10.0), _mk_metrics(4.0), receipt, fig_dir
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/extra_r2_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {k}: {rel}"
