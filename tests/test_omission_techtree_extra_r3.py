"""Unit tests for Tier 4 Extra R3 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) habituation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.extra_r1_fixation import EXTRA_R1_V2_PARAMS
from jomission.omission_techtree.extra_r3_lthab import (
    EXTRA_R3_AREA_COLORS,
    EXTRA_R3_AREA_LAG_STEPS,
    EXTRA_R3_DEV_SEEDS_20,
    EXTRA_R3_PARAMS,
    EXTRA_R3_V2_DEV_SEEDS_20,
    EXTRA_R3_V2_PARAMS,
    EXTRA_R3_V3_DEV_SEEDS_20,
    EXTRA_R3_V3_PARAMS,
    generate_extra_r3_v0_to_v3_figures,
    run_extra_r3_qualification,
)
from jomission.omission_techtree.lite_r1_fixation import LiteR1Params
from jomission.omission_techtree.lite_r3_lthab import FLASH_LABELS, LiteR3Params

ROOT = Path(__file__).resolve().parents[1]


def test_extra_r3_seeds_disjoint_and_locked_rejected() -> None:
    assert EXTRA_R3_DEV_SEEDS_20 == list(range(17141, 17161))
    assert validate_techtree_seeds(EXTRA_R3_DEV_SEEDS_20, tier="extra") == EXTRA_R3_DEV_SEEDS_20
    s = set(EXTRA_R3_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17301, 17311))  # R1 v2 overflow
    )
    assert s.isdisjoint(used_or_locked)
    with pytest.raises(RuntimeError):
        validate_techtree_seeds([17127, 17141], tier="extra")


def test_extra_r3_params_lags_and_colors() -> None:
    assert EXTRA_R3_PARAMS == LiteR3Params(
        r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.30),
        flash_pA=250.0,
    )
    assert EXTRA_R3_PARAMS.r1.kp_sens_pA == EXTRA_R1_V2_PARAMS.kp_sens_pA == 320.0
    assert EXTRA_R3_PARAMS.r1.motor_gain == 0.30
    assert EXTRA_R3_PARAMS.flash_pA == 250.0
    assert EXTRA_R3_PARAMS.u_dep == 1.20
    assert EXTRA_R3_PARAMS.r_set_hz == 14.0
    assert EXTRA_R3_PARAMS.evoked_window_steps == 6
    assert EXTRA_R3_AREA_LAG_STEPS == {
        "V1": 0, "V2": 0, "V4": 1, "MT": 1, "TEO": 2,
        "TE": 2, "LIP": 3, "7A": 3, "FEF": 4, "PFC": 4,
    }
    assert EXTRA_R3_AREA_COLORS["TE"] == "#882255"
    assert len(set(EXTRA_R3_AREA_COLORS.values())) == 10


def test_extra_r3_v2_seeds_and_single_delta() -> None:
    assert EXTRA_R3_V2_DEV_SEEDS_20 == list(range(17311, 17331))
    assert validate_techtree_seeds(EXTRA_R3_V2_DEV_SEEDS_20, tier="extra") == EXTRA_R3_V2_DEV_SEEDS_20
    v2 = set(EXTRA_R3_V2_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17161))  # R3 v1
        | set(range(17301, 17311))  # R1 v2 overflow
    )
    assert v2.isdisjoint(used_or_locked)
    # Single principal delta vs v1: r1.motor_gain 0.30 -> 0.25 only
    assert EXTRA_R3_V2_PARAMS == LiteR3Params(
        r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.25),
        flash_pA=250.0,
    )
    for field_name in EXTRA_R3_PARAMS.__dataclass_fields__:
        if field_name == "r1":
            continue
        assert getattr(EXTRA_R3_V2_PARAMS, field_name) == getattr(EXTRA_R3_PARAMS, field_name)
    for r1_field in EXTRA_R3_PARAMS.r1.__dataclass_fields__:
        if r1_field == "motor_gain":
            assert getattr(EXTRA_R3_V2_PARAMS.r1, r1_field) != getattr(EXTRA_R3_PARAMS.r1, r1_field)
        else:
            assert getattr(EXTRA_R3_V2_PARAMS.r1, r1_field) == getattr(EXTRA_R3_PARAMS.r1, r1_field)


def test_extra_r3_v3_seeds_and_single_delta() -> None:
    assert EXTRA_R3_V3_DEV_SEEDS_20 == list(range(17331, 17351))
    assert validate_techtree_seeds(EXTRA_R3_V3_DEV_SEEDS_20, tier="extra") == EXTRA_R3_V3_DEV_SEEDS_20
    v3 = set(EXTRA_R3_V3_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17161))  # R3 v1
        | set(range(17301, 17311))  # R1 v2 overflow
        | set(range(17311, 17331))  # R3 v2
    )
    assert v3.isdisjoint(used_or_locked)
    # Single principal delta vs v2: r1.motor_gain 0.25 -> 0.20 only
    assert EXTRA_R3_V3_PARAMS == LiteR3Params(
        r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20),
        flash_pA=250.0,
    )
    for field_name in EXTRA_R3_V2_PARAMS.__dataclass_fields__:
        if field_name == "r1":
            continue
        assert getattr(EXTRA_R3_V3_PARAMS, field_name) == getattr(EXTRA_R3_V2_PARAMS, field_name)
    for r1_field in EXTRA_R3_V2_PARAMS.r1.__dataclass_fields__:
        if r1_field == "motor_gain":
            assert getattr(EXTRA_R3_V3_PARAMS.r1, r1_field) != getattr(EXTRA_R3_V2_PARAMS.r1, r1_field)
        else:
            assert getattr(EXTRA_R3_V3_PARAMS.r1, r1_field) == getattr(EXTRA_R3_V2_PARAMS.r1, r1_field)


def test_extra_r3_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_extra_r3_qualification(owner_authorized_extra_r3=False)


def test_extra_r3_network_shape() -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    assert list(net.areas) == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]


def test_extra_r3_runner_enables_cache_before_import() -> None:
    runner_path = ROOT / "works" / "fixation-oglo" / "info" / "run_techtree_extra_r3_lthab.py"
    src = runner_path.read_text(encoding="utf-8")
    assert src.index("enable_xla_cache()") < src.index("from jomission.omission_techtree.extra_r3_lthab import")


@pytest.mark.parametrize("fig_prefix", ["extra_r3", "extra_r3_v2", "extra_r3_v3"])
def test_extra_r3_plotter_contract(tmp_path: Path, fig_prefix: str) -> None:
    net = build_adexeph_network("extra")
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

    if fig_prefix.endswith("v3"):
        receipt = {
            "seeds": list(EXTRA_R3_V3_DEV_SEEDS_20),
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "flash_pA": 250.0, "r1": {"kp_sens_pA": 320.0, "motor_gain": 0.20}},
        }
    elif fig_prefix.endswith("v2"):
        receipt = {
            "seeds": list(EXTRA_R3_V2_DEV_SEEDS_20),
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "flash_pA": 250.0, "r1": {"kp_sens_pA": 320.0, "motor_gain": 0.25}},
        }
    else:
        receipt = {
            "seeds": list(EXTRA_R3_DEV_SEEDS_20),
            "passed": True,
            "params": {"u_dep": 1.20, "r_set_hz": 14.0, "flash_pA": 250.0, "r1": {"kp_sens_pA": 320.0, "motor_gain": 0.30}},
        }
    fig_dir = tmp_path / "docs/subprojects/omission-techtree/figures"
    paths = generate_extra_r3_v0_to_v3_figures(
        net, spont, trial, _mk_m(5.0, 5.2), _mk_m(-0.2, 0.1), receipt, fig_dir, fig_prefix=fig_prefix
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith(f"docs/subprojects/omission-techtree/figures/{fig_prefix}_")
        p = tmp_path / rel
        assert p.is_file(), f"missing {k}: {rel}"
        assert p.stat().st_size > 1000, f"tiny {k}: {p.stat().st_size}"
