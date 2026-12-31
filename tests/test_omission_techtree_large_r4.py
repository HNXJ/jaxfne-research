"""Unit tests for Tier 3 Large R4 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) fixation GLO."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.large_r4_glo import (
    LARGE_R4_DEV_SEEDS_10,
    LARGE_R4_PARAMS,
    generate_large_r4_v0_to_v3_figures,
    run_large_r4_qualification,
)
from jomission.omission_techtree.lite_r1_fixation import LiteR1Params
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import GLO_COND_NAMES, LiteR4Params
from jomission.omission_techtree.mid_r3_lthab import verify_mid_sstd_wscale1_parity


def test_large_r4_seeds_and_params() -> None:
    assert LARGE_R4_DEV_SEEDS_10 == list(range(16151, 16161))
    assert validate_techtree_seeds(LARGE_R4_DEV_SEEDS_10, tier="large") == LARGE_R4_DEV_SEEDS_10
    large_r4 = set(LARGE_R4_DEV_SEEDS_10)
    used_or_reserved = (
        set(range(16101, 16121))  # R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16151))  # R3 v1
        | set(range(16161, 16201))  # R3 v2, R3 v3
        | set(range(16201, 16301))  # reserved R5-R8
        | set(range(16301, 16361))  # R3 v4, R3 v5, R3 v6
    )
    assert large_r4.isdisjoint(used_or_reserved)

    base = LiteR4Params()
    assert LARGE_R4_PARAMS == LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(motor_gain=0.30)))
    assert LARGE_R4_PARAMS.r3.r1.motor_gain == 0.30
    for field_name in base.__dataclass_fields__:
        if field_name == "r3":
            continue
        assert getattr(LARGE_R4_PARAMS, field_name) == getattr(base, field_name)
    for r3_field in base.r3.__dataclass_fields__:
        if r3_field == "r1":
            continue
        assert getattr(LARGE_R4_PARAMS.r3, r3_field) == getattr(base.r3, r3_field)
    for r1_field in base.r3.r1.__dataclass_fields__:
        if r1_field == "motor_gain":
            assert getattr(LARGE_R4_PARAMS.r3.r1, r1_field) != getattr(base.r3.r1, r1_field)
        else:
            assert getattr(LARGE_R4_PARAMS.r3.r1, r1_field) == getattr(base.r3.r1, r1_field)


def test_large_r4_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r4_qualification(owner_authorized_large_r4=False)


def test_large_r4_network_parity() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]
    p0 = verify_alpha0_bitwise_parity(net, seed=16151, dt_ms=0.1, n_steps=200)
    p1 = verify_mid_sstd_wscale1_parity(net, seed=16151, dt_ms=0.1, n_steps=200)
    assert p0["passed"] is True
    assert p1["passed"] is True


def test_large_r4_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("large")
    areas = list(net.areas)
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }
    tr = {
        "n_aborted": 0,
        "trace": {
            "r": np.linspace(3.5, 0.3, 830),
            "yhat": np.zeros((830, 2), dtype=np.float64),
            "t_mat": np.zeros((830, 4), dtype=np.float64),
        },
    }

    def _mk_arm(lo_v: float, go_v: float) -> dict:
        return {
            "conditions": {
                c: {
                    "yhat_p4": {
                        "A": {"mean": 0.6 if c.startswith("AAAA") else 0.1, "se": 0.04},
                        "B": {"mean": 0.6 if c.startswith("AAAB") else 0.1, "se": 0.04},
                    }
                }
                for c in GLO_COND_NAMES
            },
            "contrasts": {
                a: {
                    "LO_mean": {"mean": lo_v, "se": 0.25},
                    "GO_mean": {"mean": go_v if a == "PFC" else 0.3, "se": 0.30},
                }
                for a in areas
            },
        }

    receipt = {
        "seeds": [16151, 16160],
        "passed": True,
        "arms": {
            "full": _mk_arm(1.4, 3.0),
            "no_std": _mk_arm(0.0, 2.5),
            "c0_no_ctx": _mk_arm(1.2, 0.8),
            "no_fb": _mk_arm(1.3, 2.9),
        },
    }
    paths = generate_large_r4_v0_to_v3_figures(
        net,
        LARGE_R4_PARAMS,
        tmp_path / "docs/subprojects/omission-techtree/figures",
        receipt,
        spont,
        tr,
        tr,
        fig_prefix="large_r4",
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r4_")
        assert (tmp_path / rel).is_file(), f"missing {k}: {rel}"
