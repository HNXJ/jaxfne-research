"""Unit tests for Tier 2 Mid R4 (5-area V1->V4->TEO->FEF->PFC, N=225) fixation GLO."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, verify_alpha0_bitwise_parity
from jomission.omission_techtree.lite_r4_glo import LiteR4Params
from jomission.omission_techtree.mid_r3_lthab import verify_mid_sstd_wscale1_parity
from jomission.omission_techtree.mid_r4_glo import (
    MID_R4_DEV_SEEDS_10,
    MID_R4_PARAMS,
    run_mid_r4_qualification,
)


def test_mid_r4_seeds_and_frozen_params() -> None:
    assert MID_R4_DEV_SEEDS_10 == list(range(15151, 15161))
    assert MID_R4_PARAMS == LiteR4Params()
    assert MID_R4_PARAMS.g_ctx_pA == 640.0
    assert MID_R4_PARAMS.g_fb == 0.25
    assert MID_R4_PARAMS.r3.u_dep == 1.20
    assert MID_R4_PARAMS.evoked_window_steps == 8


def test_mid_r4_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_mid_r4_qualification(owner_authorized_mid_r4=False)


def test_mid_r4_seed_firewall() -> None:
    mid_r4 = set(MID_R4_DEV_SEEDS_10)
    used = (
        set(range(15101, 15111))  # Mid R1
        | set(range(15111, 15121))  # Mid R2 v1
        | set(range(15121, 15127))
        | set(range(15137, 15141))  # Mid R2 v2
        | set(range(15141, 15151))  # Mid R3 v1
        | set(range(15161, 15171))  # Mid R3 v2
        | set(range(15171, 15181))  # Mid R3 v3
        | set(range(15127, 15135))  # locked confirmatory
        | {15135, 15136, 15191, 15192}  # diagnostic
    )
    assert mid_r4.isdisjoint(used)


def test_mid_r4_network_parity() -> None:
    net = build_adexeph_network("mid")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V4", "TEO", "FEF", "PFC"]
    p0 = verify_alpha0_bitwise_parity(net, seed=15151, dt_ms=0.1, n_steps=200)
    p1 = verify_mid_sstd_wscale1_parity(net, seed=15151, dt_ms=0.1, n_steps=200)
    assert p0["passed"] is True
    assert p1["passed"] is True
