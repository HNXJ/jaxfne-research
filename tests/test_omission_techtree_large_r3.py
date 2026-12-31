"""Unit tests for Tier 3 Large R3 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) habituation."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.large_r3_lthab import (
    LARGE_R3_AREA_LAG_STEPS,
    LARGE_R3_DEV_SEEDS_10,
    LARGE_R3_PARAMS,
    generate_large_r3_v0_to_v3_figures,
    run_large_r3_qualification,
)
from jomission.omission_techtree.lite_r3_lthab import FLASH_LABELS, LiteR3Params


def test_large_r3_seeds_and_params() -> None:
    assert LARGE_R3_DEV_SEEDS_10 == list(range(16141, 16151))
    assert LARGE_R3_PARAMS == LiteR3Params()
    assert LARGE_R3_AREA_LAG_STEPS == {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}
    s = set(LARGE_R3_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(16101, 16121)))
    assert s.isdisjoint(set(range(16127, 16135)))
    assert s.isdisjoint({16135, 16136})


def test_large_r3_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r3_qualification(owner_authorized_large_r3=False)


def test_large_r3_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


def test_large_r3_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("large")
    areas = list(net.areas)
    spont = {"spikes": np.zeros((10000, net.n_neurons), dtype=np.float32)}
    trial = {
        "_trace": {
            "spikes_10ms": np.zeros((1600, net.n_neurons), dtype=np.float32),
            "traj_r": np.linspace(3.5, 0.3, 800),
            "traj_x_area": np.tile(np.linspace(1.0, 0.6, 800)[:, None], (1, len(areas))),
            "flash_on_ms": [2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0, 12000.0],
        }
    }

    def _mk_m(hd: float, rec: float) -> dict:
        return {
            "areas": {
                a: {
                    "flashes_evoked_e_hz": {lbl: {"mean": 12.0 - 0.5 * i} for i, lbl in enumerate(FLASH_LABELS)},
                    "h_drop_hz": {"mean": hd, "ci95_low": hd - 0.5, "ci95_high": hd + 0.5},
                    "rec_hz": {"mean": rec, "ci95_low": rec - 0.5, "ci95_high": rec + 0.5},
                }
                for a in areas
            }
        }

    receipt = {"seeds": [16141, 16150], "passed": True}
    paths = generate_large_r3_v0_to_v3_figures(
        net, spont, trial, _mk_m(3.5, 5.5), _mk_m(-1.0, 0.2), receipt,
        tmp_path / "docs/subprojects/omission-techtree/figures",
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r3_")
        assert (tmp_path / rel).is_file(), f"missing {k}: {rel}"
