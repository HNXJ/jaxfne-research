"""Unit tests for Tier 2 Mid R7 (5-area V1->V4->TEO->FEF->PFC, N=225) DMS."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r7_dms import DMS_V3_PARAMS
from jomission.omission_techtree.mid_r7_dms import (
    MID_R7_DEV_SEEDS_20,
    MID_R7_DT005_SEEDS_6,
    MID_R7_PARAMS,
    run_mid_r7_qualification,
)


def test_mid_r7_seeds_and_frozen_params() -> None:
    assert MID_R7_DEV_SEEDS_20 == list(range(15261, 15281))
    assert MID_R7_DT005_SEEDS_6 == list(range(15261, 15267))
    assert MID_R7_PARAMS == DMS_V3_PARAMS
    assert MID_R7_PARAMS.onset_mode == "schmitt"
    assert MID_R7_PARAMS.dwell_steps == 2
    assert MID_R7_PARAMS.g_om_pA == 0.0


def test_mid_r7_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_mid_r7_qualification(owner_authorized_mid_r7=False)


def test_mid_r7_seed_firewall() -> None:
    r7 = set(MID_R7_DEV_SEEDS_20)
    used = (
        set(range(15101, 15181))
        | set(range(15201, 15231))
        | set(range(15241, 15261))
        | {15135, 15136, 15191, 15192}
    )
    assert r7.isdisjoint(used)


def test_mid_r7_network_shape() -> None:
    net = build_adexeph_network("mid")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V4", "TEO", "FEF", "PFC"]
