"""Unit tests for Tier 3 Large R3 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) habituation."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.large_r3_lthab import (
    LARGE_R3_AREA_LAG_STEPS,
    LARGE_R3_DEV_SEEDS_10,
    LARGE_R3_PARAMS,
    LARGE_R3_V2_DEV_SEEDS_20,
    LARGE_R3_V3_DEV_SEEDS_20,
    LARGE_R3_V3_PARAMS,
    LARGE_R3_V4_DEV_SEEDS_20,
    LARGE_R3_V4_PARAMS,
    LARGE_R3_V5_DEV_SEEDS_20,
    LARGE_R3_V5_PARAMS,
    LARGE_R3_V6_DEV_SEEDS_20,
    LARGE_R3_V6_PARAMS,
    generate_large_r3_v0_to_v3_figures,
    run_large_r3_qualification,
)
from jomission.omission_techtree.lite_r1_fixation import LiteR1Params, _exact_sign_flip_p
from jomission.omission_techtree.lite_r3_lthab import FLASH_LABELS, LiteR3Params
from jomission.omission_techtree.lite_r5_oglo import _exact_sign_flip_p_fast


def test_large_r3_seeds_and_params() -> None:
    assert LARGE_R3_DEV_SEEDS_10 == list(range(16141, 16151))
    assert LARGE_R3_PARAMS == LiteR3Params()
    assert LARGE_R3_AREA_LAG_STEPS == {"V1": 0, "V2": 0, "V4": 1, "TEO": 1, "LIP": 2, "FEF": 2, "PFC": 3}
    s = set(LARGE_R3_DEV_SEEDS_10)
    assert s.isdisjoint(set(range(16101, 16121)))
    assert s.isdisjoint(set(range(16127, 16135)))
    assert s.isdisjoint({16135, 16136})


def test_large_r3_v2_seeds_and_fast_p_parity() -> None:
    assert LARGE_R3_V2_DEV_SEEDS_20 == list(range(16161, 16181))
    v2 = set(LARGE_R3_V2_DEV_SEEDS_20)
    used = (
        set(range(16101, 16121))
        | set(range(16141, 16161))
        | set(range(16127, 16135))
        | {16135, 16136}
    )
    assert v2.isdisjoint(used)
    vec = np.array([2.5, -1.2, 3.8, 0.4, 4.1, 1.9, -0.7, 3.3, 2.2, 5.0], dtype=np.float64)
    assert _exact_sign_flip_p_fast(vec) == _exact_sign_flip_p(vec)
    # Also exercise chunked branch (12 < n <= 20) used by v2 (n=20)
    vec14 = np.array([2.5, -1.2, 3.8, 0.4, 4.1, 1.9, -0.7, 3.3, 2.2, 5.0, 1.1, 2.9, -0.3, 3.6], dtype=np.float64)
    assert _exact_sign_flip_p_fast(vec14) == _exact_sign_flip_p(vec14)


def test_large_r3_v3_seeds_and_single_delta() -> None:
    assert LARGE_R3_V3_DEV_SEEDS_20 == list(range(16181, 16201))
    v3 = set(LARGE_R3_V3_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | {16135, 16136}  # diagnostic
        | set(range(16141, 16181))  # R3 v1, reserved R4, R3 v2
        | set(range(16201, 16301))  # reserved R5-R8
    )
    assert v3.isdisjoint(used_or_reserved)
    # Single principal delta: r_set_hz 14.0 -> 11.5 Hz only
    assert LARGE_R3_V3_PARAMS == LiteR3Params(r_set_hz=11.5)
    assert LARGE_R3_V3_PARAMS.r_set_hz == 11.5
    assert LARGE_R3_PARAMS.r_set_hz == 14.0
    for field_name in LARGE_R3_PARAMS.__dataclass_fields__:
        if field_name == "r_set_hz":
            assert getattr(LARGE_R3_V3_PARAMS, field_name) != getattr(LARGE_R3_PARAMS, field_name)
        else:
            assert getattr(LARGE_R3_V3_PARAMS, field_name) == getattr(LARGE_R3_PARAMS, field_name)


def test_large_r3_v4_seeds_and_single_delta() -> None:
    assert LARGE_R3_V4_DEV_SEEDS_20 == list(range(16301, 16321))
    v4 = set(LARGE_R3_V4_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | {16135, 16136}  # diagnostic
        | set(range(16141, 16201))  # R3 v1, reserved R4, R3 v2, R3 v3
        | set(range(16201, 16301))  # reserved R5-R8
    )
    assert v4.isdisjoint(used_or_reserved)
    # Single principal delta relative to v2 (LARGE_R3_PARAMS): r1.motor_gain 0.45 -> 0.35 only
    assert LARGE_R3_V4_PARAMS == LiteR3Params(r1=LiteR1Params(motor_gain=0.35))
    assert LARGE_R3_V4_PARAMS.r1.motor_gain == 0.35
    assert LARGE_R3_PARAMS.r1.motor_gain == 0.45
    for field_name in LARGE_R3_PARAMS.__dataclass_fields__:
        if field_name == "r1":
            continue
        assert getattr(LARGE_R3_V4_PARAMS, field_name) == getattr(LARGE_R3_PARAMS, field_name)
    for r1_field in LARGE_R3_PARAMS.r1.__dataclass_fields__:
        if r1_field == "motor_gain":
            assert getattr(LARGE_R3_V4_PARAMS.r1, r1_field) != getattr(LARGE_R3_PARAMS.r1, r1_field)
        else:
            assert getattr(LARGE_R3_V4_PARAMS.r1, r1_field) == getattr(LARGE_R3_PARAMS.r1, r1_field)


def test_large_r3_v5_seeds_and_single_delta() -> None:
    assert LARGE_R3_V5_DEV_SEEDS_20 == list(range(16321, 16341))
    assert validate_techtree_seeds(LARGE_R3_V5_DEV_SEEDS_20, tier="large") == LARGE_R3_V5_DEV_SEEDS_20
    v5 = set(LARGE_R3_V5_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | {16135, 16136}  # diagnostic
        | set(range(16141, 16201))  # R3 v1, reserved R4, R3 v2, R3 v3
        | set(range(16201, 16321))  # reserved R5-R8, R3 v4
    )
    assert v5.isdisjoint(used_or_reserved)
    # Single principal delta relative to v4: flash_pA 180.0 -> 250.0 pA only
    assert LARGE_R3_V5_PARAMS == LiteR3Params(r1=LiteR1Params(motor_gain=0.35), flash_pA=250.0)
    assert LARGE_R3_V5_PARAMS.flash_pA == 250.0
    assert LARGE_R3_V4_PARAMS.flash_pA == 180.0
    assert LARGE_R3_V5_PARAMS.r1 == LARGE_R3_V4_PARAMS.r1
    for field_name in LARGE_R3_V4_PARAMS.__dataclass_fields__:
        if field_name == "flash_pA":
            assert getattr(LARGE_R3_V5_PARAMS, field_name) != getattr(LARGE_R3_V4_PARAMS, field_name)
        else:
            assert getattr(LARGE_R3_V5_PARAMS, field_name) == getattr(LARGE_R3_V4_PARAMS, field_name)


def test_large_r3_v6_seeds_and_single_delta() -> None:
    assert LARGE_R3_V6_DEV_SEEDS_20 == list(range(16341, 16361))
    assert validate_techtree_seeds(LARGE_R3_V6_DEV_SEEDS_20, tier="large") == LARGE_R3_V6_DEV_SEEDS_20
    v6 = set(LARGE_R3_V6_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | {16135, 16136}  # diagnostic
        | set(range(16141, 16201))  # R3 v1, reserved R4, R3 v2, R3 v3
        | set(range(16201, 16341))  # reserved R5-R8, R3 v4, R3 v5
    )
    assert v6.isdisjoint(used_or_reserved)
    # Single principal delta relative to v5: r1.motor_gain 0.35 -> 0.30 only
    assert LARGE_R3_V6_PARAMS == LiteR3Params(r1=LiteR1Params(motor_gain=0.30), flash_pA=250.0)
    assert LARGE_R3_V6_PARAMS.r1.motor_gain == 0.30
    assert LARGE_R3_V5_PARAMS.r1.motor_gain == 0.35
    assert LARGE_R3_V6_PARAMS.flash_pA == LARGE_R3_V5_PARAMS.flash_pA == 250.0
    for field_name in LARGE_R3_V5_PARAMS.__dataclass_fields__:
        if field_name == "r1":
            continue
        assert getattr(LARGE_R3_V6_PARAMS, field_name) == getattr(LARGE_R3_V5_PARAMS, field_name)
    for r1_field in LARGE_R3_V5_PARAMS.r1.__dataclass_fields__:
        if r1_field == "motor_gain":
            assert getattr(LARGE_R3_V6_PARAMS.r1, r1_field) != getattr(LARGE_R3_V5_PARAMS.r1, r1_field)
        else:
            assert getattr(LARGE_R3_V6_PARAMS.r1, r1_field) == getattr(LARGE_R3_V5_PARAMS.r1, r1_field)


def test_large_r3_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r3_qualification(owner_authorized_large_r3=False)


def test_large_r3_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


@pytest.mark.parametrize("fig_prefix", ["large_r3", "large_r3_v2", "large_r3_v3", "large_r3_v4", "large_r3_v5", "large_r3_v6"])
def test_large_r3_plotter_contract(tmp_path, fig_prefix: str) -> None:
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

    if fig_prefix.endswith("v6"):
        receipt = {
            "seeds": [16341, 16360],
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "flash_pA": 250.0, "r1": {"motor_gain": 0.30}},
        }
    elif fig_prefix.endswith("v5"):
        receipt = {
            "seeds": [16321, 16340],
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "flash_pA": 250.0, "r1": {"motor_gain": 0.35}},
        }
    elif fig_prefix.endswith("v4"):
        receipt = {
            "seeds": [16301, 16320],
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "r1": {"motor_gain": 0.35}},
        }
    elif fig_prefix.endswith("v3"):
        receipt = {
            "seeds": [16181, 16200],
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 11.5},
        }
    elif fig_prefix.endswith("v2"):
        receipt = {"seeds": [16161, 16180], "passed": True}
    else:
        receipt = {"seeds": [16141, 16150], "passed": True}
    paths = generate_large_r3_v0_to_v3_figures(
        net, spont, trial, _mk_m(3.5, 5.5), _mk_m(-1.0, 0.2), receipt,
        tmp_path / "docs/subprojects/omission-techtree/figures",
        fig_prefix=fig_prefix,
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith(f"docs/subprojects/omission-techtree/figures/{fig_prefix}_")
        assert (tmp_path / rel).is_file(), f"missing {k}: {rel}"
