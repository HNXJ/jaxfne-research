"""Unit tests for Tier 3 Large R1 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) fixation."""
from __future__ import annotations

import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network
from jomission.omission_techtree.large_r1_fixation import (
    LARGE_R1_DEV_SEEDS_10,
    run_large_r1_qualification,
)


def test_large_r1_seeds_and_firewall() -> None:
    assert LARGE_R1_DEV_SEEDS_10 == list(range(16101, 16111))
    s = set(LARGE_R1_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(16127, 16135)))
    assert s.isdisjoint({16135, 16136})


def test_large_r1_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r1_qualification(owner_authorized_large_r1=False)


def test_large_r1_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]
