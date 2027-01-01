"""Unit tests for Tier 2 Mid R8 (5-area V1->V4->TEO->FEF->PFC, N=225) GDMS."""
from __future__ import annotations

from dataclasses import asdict

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r8_gdms import GDMSParams
from jomission.omission_techtree.mid_r8_gdms import (
    MID_R8_DEV_SEEDS_20,
    MID_R8_DT005_SEEDS_6,
    MID_R8_PARAMS,
    run_mid_r8_qualification,
)


def test_mid_r8_seeds_and_frozen_params() -> None:
    assert MID_R8_DEV_SEEDS_20 == list(range(15281, 15301))
    assert MID_R8_DT005_SEEDS_6 == list(range(15281, 15287))
    d0 = asdict(GDMSParams())
    d8 = asdict(MID_R8_PARAMS)
    assert [k for k in d0 if d0[k] != d8[k]] == ["g_wm_pA"]
    assert d0["g_wm_pA"] == 45.0
    assert d8["g_wm_pA"] == 25.0
    assert d8["g_choice_pA"] == 160.0
    assert d8["dwell_steps"] == 2
    assert d8["g_om_pA"] == 0.0


def test_mid_r8_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_mid_r8_qualification(owner_authorized_mid_r8=False)


def test_mid_r8_seed_firewall() -> None:
    r8 = set(MID_R8_DEV_SEEDS_20)
    used = (
        set(range(15101, 15181))
        | set(range(15201, 15231))
        | set(range(15241, 15281))
        | set(range(15301, 15321))
        | {15135, 15136, 15191, 15192}
        | set(range(15127, 15135))
    )
    assert r8.isdisjoint(used)


def test_mid_r8_network_shape() -> None:
    net = build_adexeph_network("mid")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V4", "TEO", "FEF", "PFC"]
