"""Unit tests for Tier 2 Mid R5 (5-area V1->V4->TEO->FEF->PFC, N=225) fixation OGLO."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.lite_r5_oglo import LiteR5Params
from jomission.omission_techtree.mid_r5_oglo import (
    MID_R5_DEV_SEEDS_10,
    MID_R5_PARAMS,
    MID_R5_V2_DEV_SEEDS_20,
    run_mid_r5_qualification,
)


def test_mid_r5_seeds_and_frozen_params() -> None:
    assert MID_R5_DEV_SEEDS_10 == list(range(15201, 15211))
    assert MID_R5_PARAMS == LiteR5Params()
    assert MID_R5_PARAMS.g_om_pA == 600.0
    assert MID_R5_PARAMS.veto_gain == 4.0
    assert MID_R5_PARAMS.e_om_thr == 0.05
    assert MID_R5_PARAMS.w_conc_thr == 0.05
    assert MID_R5_PARAMS.w_conc_width == 0.05


def test_mid_r5_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_mid_r5_qualification(owner_authorized_mid_r5=False)


def test_mid_r5_seed_firewall() -> None:
    mid_r5 = set(MID_R5_DEV_SEEDS_10)
    used = (
        set(range(15101, 15111))  # Mid R1
        | set(range(15111, 15121))  # Mid R2 v1
        | set(range(15121, 15127))
        | set(range(15137, 15141))  # Mid R2 v2
        | set(range(15141, 15151))  # Mid R3 v1
        | set(range(15151, 15161))  # Mid R4
        | set(range(15161, 15171))  # Mid R3 v2
        | set(range(15171, 15181))  # Mid R3 v3
        | set(range(15127, 15135))  # locked confirmatory
        | {15135, 15136, 15191, 15192}  # diagnostic
    )
    assert mid_r5.isdisjoint(used)


def test_mid_r5_v2_seeds_disjoint() -> None:
    mid_r5_v2 = set(MID_R5_V2_DEV_SEEDS_20)
    assert len(mid_r5_v2) == 20
    assert MID_R5_V2_DEV_SEEDS_20 == list(range(15211, 15231))
    prior = set(MID_R5_DEV_SEEDS_10) | set(range(15101, 15181)) | {15191, 15192}
    assert mid_r5_v2.isdisjoint(prior)


def test_mid_r5_network_shape() -> None:
    net = build_adexeph_network("mid")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V4", "TEO", "FEF", "PFC"]
