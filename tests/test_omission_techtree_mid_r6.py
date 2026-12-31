"""Unit tests for Tier 2 Mid R6 (5-area V1->V4->TEO->FEF->PFC, N=225) FourGLO EGM."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r6_egm import EGMParams
from jomission.omission_techtree.mid_r6_egm import (
    MID_R6_DEV_SEEDS_20,
    MID_R6_DT005_SEEDS_6,
    MID_R6_EGM_PARAMS,
    run_mid_r6_qualification,
)


def test_mid_r6_seeds_and_frozen_params() -> None:
    assert MID_R6_DEV_SEEDS_20 == list(range(15241, 15261))
    assert MID_R6_DT005_SEEDS_6 == list(range(15241, 15247))
    assert MID_R6_EGM_PARAMS == EGMParams()
    assert MID_R6_EGM_PARAMS.g_om_pA == 0.0
    assert MID_R6_EGM_PARAMS.g_ctx_pA == 240.0
    assert MID_R6_EGM_PARAMS.g_fb == 0.0


def test_mid_r6_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_mid_r6_qualification(owner_authorized_mid_r6=False)


def test_mid_r6_seed_firewall() -> None:
    r6 = set(MID_R6_DEV_SEEDS_20)
    used = (
        set(range(15101, 15181))
        | set(range(15201, 15231))
        | {15135, 15136, 15191, 15192}
    )
    assert r6.isdisjoint(used)


def test_mid_r6_network_shape() -> None:
    net = build_adexeph_network("mid")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V4", "TEO", "FEF", "PFC"]
