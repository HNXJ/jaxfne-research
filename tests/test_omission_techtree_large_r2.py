"""Unit tests for Tier 3 Large R2 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) flash."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.large_r2_flash import (
    LARGE_R2_DEV_SEEDS_10,
    LARGE_R2_PARAMS,
    run_large_r2_qualification,
)
from jomission.omission_techtree.mid_r2_flash import MID_R2_V2_PARAMS


def test_large_r2_seeds_and_params() -> None:
    assert LARGE_R2_DEV_SEEDS_10 == list(range(16111, 16121))
    assert LARGE_R2_PARAMS == MID_R2_V2_PARAMS
    assert LARGE_R2_PARAMS.flash_duration_steps == 3
    s = set(LARGE_R2_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(16101, 16111)))
    assert s.isdisjoint(set(range(16127, 16135)))
    assert s.isdisjoint({16135, 16136})


def test_large_r2_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r2_qualification(owner_authorized_large_r2=False)


def test_large_r2_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


def test_large_r2_plotter_contract(tmp_path) -> None:
    import numpy as np

    from jomission.omission_techtree.large_r2_flash import generate_large_r2_v0_to_v3_figures

    net = build_adexeph_network("large")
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
    receipt = {"seeds": [16111]}
    paths = generate_large_r2_v0_to_v3_figures(
        net, spont, trial, _mk_metrics(10.0), _mk_metrics(4.0), receipt, tmp_path / "docs/subprojects/omission-techtree/figures",
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r2_")
        assert (tmp_path / rel).is_file(), f"missing {k}: {rel}"
