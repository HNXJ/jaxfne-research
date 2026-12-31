"""Unit tests for Tier 3 Large R6 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) FourGLO EGM."""
from __future__ import annotations

import math

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.large_r6_egm import (
    LARGE_R6_BASE_PARAMS,
    LARGE_R6_DEV_SEEDS_20,
    LARGE_R6_DT005_SEEDS_6,
    LARGE_R6_EGM_PARAMS,
    LARGE_R6_MOTOR_GAIN,
    LARGE_R6_V2_BASE_PARAMS,
    LARGE_R6_V2_DEV_SEEDS_20,
    LARGE_R6_V2_DT005_SEEDS_6,
    LARGE_R6_V2_KD_SENS_PA,
    LARGE_R6_V3_BASE_PARAMS,
    LARGE_R6_V3_DEV_SEEDS_20,
    LARGE_R6_V3_DT005_SEEDS_6,
    LARGE_R6_V3_KD_SENS_PA,
    LARGE_R6_MC_SIGN_FLIP_B,
    LARGE_R6_V4_BASE_PARAMS,
    LARGE_R6_V4_DEV_SEEDS_20,
    LARGE_R6_V4_DT005_SEEDS_6,
    LARGE_R6_V4_MOTOR_GAIN,
    LARGE_R6_V5_BASE_PARAMS,
    LARGE_R6_V5_DEV_SEEDS_40,
    LARGE_R6_V5_DT005_SEEDS_6,
    _large_r6_pair_contrast,
    generate_large_r6_v0_to_v3_figures,
    run_large_r6_qualification,
)
from jomission.omission_techtree.lite_r6_egm import EGMParams
from jomission.omission_techtree.lite_r6_fourglo import LiteR6Params, _pair_contrast


def test_large_r6_seeds_and_firewall() -> None:
    assert len(LARGE_R6_DEV_SEEDS_20) == 20
    assert LARGE_R6_DEV_SEEDS_20 == list(range(16241, 16261))
    assert LARGE_R6_DT005_SEEDS_6 == list(range(16241, 16247))
    assert validate_techtree_seeds(LARGE_R6_DEV_SEEDS_20, tier="large") == LARGE_R6_DEV_SEEDS_20
    r6 = set(LARGE_R6_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16201))  # R3 v1, R4 v1, R3 v2-v3
        | set(range(16201, 16221))  # Large R5
        | set(range(16261, 16301))  # reserved R7-R8
        | set(range(16301, 16371))  # R3 v4-v6, R4 v2
    )
    assert r6.isdisjoint(used_or_reserved)


def test_large_r6_frozen_egm_and_single_mg_delta() -> None:
    assert LARGE_R6_EGM_PARAMS == EGMParams()
    assert LARGE_R6_EGM_PARAMS.g_om_pA == 0.0
    assert LARGE_R6_EGM_PARAMS.g_ctx_pA == 240.0
    assert LARGE_R6_EGM_PARAMS.g_fb == 0.0

    base = LiteR6Params()
    assert LARGE_R6_MOTOR_GAIN == 0.40
    assert LARGE_R6_BASE_PARAMS.r4.r3.r1.motor_gain == 0.40
    for f in base.__dataclass_fields__:
        if f != "r4":
            assert getattr(LARGE_R6_BASE_PARAMS, f) == getattr(base, f)
    for f in base.r4.__dataclass_fields__:
        if f != "r3":
            assert getattr(LARGE_R6_BASE_PARAMS.r4, f) == getattr(base.r4, f)
    for f in base.r4.r3.__dataclass_fields__:
        if f != "r1":
            assert getattr(LARGE_R6_BASE_PARAMS.r4.r3, f) == getattr(base.r4.r3, f)
    for f in base.r4.r3.r1.__dataclass_fields__:
        if f == "motor_gain":
            assert getattr(LARGE_R6_BASE_PARAMS.r4.r3.r1, f) != getattr(base.r4.r3.r1, f)
        else:
            assert getattr(LARGE_R6_BASE_PARAMS.r4.r3.r1, f) == getattr(base.r4.r3.r1, f)


def test_large_r6_guards_and_xla_cache_contract(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_large_r6_qualification(owner_authorized_large_r6=False)
    with pytest.raises(RuntimeError):
        run_large_r6_qualification(
            owner_authorized_large_r6=True,
            egm_params=EGMParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False


def test_large_r6_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


def test_large_r6_v2_seeds_and_single_delta() -> None:
    assert len(LARGE_R6_V2_DEV_SEEDS_20) == 20
    assert LARGE_R6_V2_DEV_SEEDS_20 == list(range(16371, 16391))
    assert LARGE_R6_V2_DT005_SEEDS_6 == list(range(16371, 16377))
    assert validate_techtree_seeds(LARGE_R6_V2_DEV_SEEDS_20, tier="large") == LARGE_R6_V2_DEV_SEEDS_20
    v2 = set(LARGE_R6_V2_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16201))  # R3 v1, R4 v1, R3 v2-v3
        | set(range(16201, 16221))  # Large R5
        | set(range(16241, 16261))  # Large R6 v1
        | set(range(16261, 16301))  # reserved R7-R8
        | set(range(16301, 16371))  # R3 v4-v6, R4 v2
    )
    assert v2.isdisjoint(used_or_reserved)

    assert LARGE_R6_EGM_PARAMS == EGMParams()
    assert LARGE_R6_V2_KD_SENS_PA == 95.0
    assert LARGE_R6_V2_BASE_PARAMS.r4.r3.r1.motor_gain == 0.40
    assert LARGE_R6_V2_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 95.0
    v1_b = LARGE_R6_BASE_PARAMS
    v2_b = LARGE_R6_V2_BASE_PARAMS
    for f in v1_b.__dataclass_fields__:
        if f != "r4":
            assert getattr(v2_b, f) == getattr(v1_b, f)
    for f in v1_b.r4.__dataclass_fields__:
        if f != "r3":
            assert getattr(v2_b.r4, f) == getattr(v1_b.r4, f)
    for f in v1_b.r4.r3.__dataclass_fields__:
        if f != "r1":
            assert getattr(v2_b.r4.r3, f) == getattr(v1_b.r4.r3, f)
    for f in v1_b.r4.r3.r1.__dataclass_fields__:
        if f == "kd_sens_pA":
            assert getattr(v2_b.r4.r3.r1, f) != getattr(v1_b.r4.r3.r1, f)
        else:
            assert getattr(v2_b.r4.r3.r1, f) == getattr(v1_b.r4.r3.r1, f)


def test_large_r6_v3_seeds_and_single_delta() -> None:
    assert len(LARGE_R6_V3_DEV_SEEDS_20) == 20
    assert LARGE_R6_V3_DEV_SEEDS_20 == list(range(16391, 16411))
    assert LARGE_R6_V3_DT005_SEEDS_6 == list(range(16391, 16397))
    assert validate_techtree_seeds(LARGE_R6_V3_DEV_SEEDS_20, tier="large") == LARGE_R6_V3_DEV_SEEDS_20
    v3 = set(LARGE_R6_V3_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16201))  # R3 v1, R4 v1, R3 v2-v3
        | set(range(16201, 16221))  # Large R5
        | set(range(16241, 16261))  # Large R6 v1
        | set(range(16261, 16301))  # reserved R7-R8
        | set(range(16301, 16391))  # R3 v4-v6, R4 v2, R6 v2
    )
    assert v3.isdisjoint(used_or_reserved)

    assert LARGE_R6_EGM_PARAMS == EGMParams()
    assert LARGE_R6_V3_KD_SENS_PA == 70.0
    assert LARGE_R6_V3_BASE_PARAMS.r4.r3.r1.motor_gain == 0.40
    assert LARGE_R6_V3_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0
    v2_b = LARGE_R6_V2_BASE_PARAMS
    v3_b = LARGE_R6_V3_BASE_PARAMS
    for f in v2_b.__dataclass_fields__:
        if f != "r4":
            assert getattr(v3_b, f) == getattr(v2_b, f)
    for f in v2_b.r4.__dataclass_fields__:
        if f != "r3":
            assert getattr(v3_b.r4, f) == getattr(v2_b.r4, f)
    for f in v2_b.r4.r3.__dataclass_fields__:
        if f != "r1":
            assert getattr(v3_b.r4.r3, f) == getattr(v2_b.r4.r3, f)
    for f in v2_b.r4.r3.r1.__dataclass_fields__:
        if f == "kd_sens_pA":
            assert getattr(v3_b.r4.r3.r1, f) != getattr(v2_b.r4.r3.r1, f)
        else:
            assert getattr(v3_b.r4.r3.r1, f) == getattr(v2_b.r4.r3.r1, f)


def test_large_r6_v4_seeds_and_single_delta() -> None:
    assert len(LARGE_R6_V4_DEV_SEEDS_20) == 20
    assert LARGE_R6_V4_DEV_SEEDS_20 == list(range(16411, 16431))
    assert LARGE_R6_V4_DT005_SEEDS_6 == list(range(16411, 16417))
    assert validate_techtree_seeds(LARGE_R6_V4_DEV_SEEDS_20, tier="large") == LARGE_R6_V4_DEV_SEEDS_20
    v4 = set(LARGE_R6_V4_DEV_SEEDS_20)
    used_or_reserved = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16221))  # R3 v1, R4 v1, R3 v2-v3, Large R5
        | set(range(16241, 16261))  # Large R6 v1
        | set(range(16261, 16301))  # reserved R7-R8
        | set(range(16301, 16411))  # R3 v4-v6, R4 v2, R6 v2, R6 v3
    )
    assert v4.isdisjoint(used_or_reserved)

    assert LARGE_R6_EGM_PARAMS == EGMParams()
    assert LARGE_R6_V4_MOTOR_GAIN == 0.32
    assert LARGE_R6_V4_BASE_PARAMS.r4.r3.r1.motor_gain == 0.32
    assert LARGE_R6_V4_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0
    v3_b = LARGE_R6_V3_BASE_PARAMS
    v4_b = LARGE_R6_V4_BASE_PARAMS
    for f in v3_b.__dataclass_fields__:
        if f != "r4":
            assert getattr(v4_b, f) == getattr(v3_b, f)
    for f in v3_b.r4.__dataclass_fields__:
        if f != "r3":
            assert getattr(v4_b.r4, f) == getattr(v3_b.r4, f)
    for f in v3_b.r4.r3.__dataclass_fields__:
        if f != "r1":
            assert getattr(v4_b.r4.r3, f) == getattr(v3_b.r4.r3, f)
    for f in v3_b.r4.r3.r1.__dataclass_fields__:
        if f == "motor_gain":
            assert getattr(v4_b.r4.r3.r1, f) != getattr(v3_b.r4.r3.r1, f)
        else:
            assert getattr(v4_b.r4.r3.r1, f) == getattr(v3_b.r4.r3.r1, f)


def test_large_r6_v5_seeds_and_zero_param_delta() -> None:
    assert len(LARGE_R6_V5_DEV_SEEDS_40) == 40
    assert LARGE_R6_V5_DEV_SEEDS_40 == list(range(16431, 16471))
    assert LARGE_R6_V5_DT005_SEEDS_6 == list(range(16431, 16437))
    assert validate_techtree_seeds(LARGE_R6_V5_DEV_SEEDS_40, tier="large") == LARGE_R6_V5_DEV_SEEDS_40
    v5 = set(LARGE_R6_V5_DEV_SEEDS_40)
    used_or_reserved = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16221))  # R3 v1, R4 v1, R3 v2-v3, Large R5
        | set(range(16241, 16261))  # Large R6 v1
        | set(range(16261, 16301))  # reserved R7-R8
        | set(range(16301, 16431))  # R3 v4-v6, R4 v2, R6 v2-v4
    )
    assert v5.isdisjoint(used_or_reserved)

    assert LARGE_R6_EGM_PARAMS == EGMParams()
    assert LARGE_R6_V5_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS


def test_large_r6_pair_contrast_exact_and_mc() -> None:
    # Exact path for n <= 20: bit-identical and no p_sf_method key
    a10 = [float(i % 4) for i in range(10)]
    b10 = [0.5] * 10
    r_exact = _pair_contrast(a10, b10)
    r_wrap = _large_r6_pair_contrast(a10, b10)
    assert r_wrap == r_exact
    assert "p_sf_method" not in r_wrap

    # Positive control (n = 40): deterministic, p < 0.001, respects Phipson-Smyth floor
    pos40 = [2.0 + 0.1 * (i % 5) for i in range(40)]
    z40 = [0.0] * 40
    r_pos1 = _large_r6_pair_contrast(pos40, z40)
    r_pos2 = _large_r6_pair_contrast(pos40, z40)
    assert r_pos1 == r_pos2
    assert r_pos1["n"] == 40
    assert r_pos1["p_sf_two_sided"] < 0.001
    assert r_pos1["p_sf_two_sided"] >= 1.0 / (LARGE_R6_MC_SIGN_FLIP_B + 1)
    assert r_pos1["p_sf_method"] == "mc_sign_flip_100000_seed20261231"

    # Null control (n = 40): exact zero mean -> p == 1.0; near-zero shift -> p > 0.20
    null40 = [1.0 if i % 2 == 0 else -1.0 for i in range(40)]
    assert _large_r6_pair_contrast(null40, z40)["p_sf_two_sided"] == 1.0
    near_null40 = [1.0] * 20 + [-0.99] * 20
    assert _large_r6_pair_contrast(near_null40, z40)["p_sf_two_sided"] > 0.20

    # NaN guard (n = 40)
    nan40 = [float("nan")] + [1.0] * 39
    assert math.isnan(_large_r6_pair_contrast(nan40, z40)["p_sf_two_sided"])


@pytest.mark.parametrize("fig_prefix", ["large_r6", "large_r6_v2", "large_r6_v3", "large_r6_v4", "large_r6_v5"])
def test_large_r6_plotter_contract(tmp_path, fig_prefix: str) -> None:
    net = build_adexeph_network("large")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }
    n_t = 40
    demo = {
        "aborts": 0,
        "trace": {
            "spike_chunks_20ms": np.zeros((n_t, net.n_neurons), dtype=np.float32),
            "traj_r": np.linspace(0.5, 0.2, n_t),
            "yhat_trace": np.zeros((n_t, 4), dtype=np.float64),
            "eprev_trace": np.full((n_t, 4), 0.4, dtype=np.float64),
        },
    }
    seed_map = {
        "large_r6": LARGE_R6_DEV_SEEDS_20,
        "large_r6_v2": LARGE_R6_V2_DEV_SEEDS_20,
        "large_r6_v3": LARGE_R6_V3_DEV_SEEDS_20,
        "large_r6_v4": LARGE_R6_V4_DEV_SEEDS_20,
        "large_r6_v5": LARGE_R6_V5_DEV_SEEDS_40,
    }
    param_map = {
        "large_r6": LARGE_R6_BASE_PARAMS,
        "large_r6_v2": LARGE_R6_V2_BASE_PARAMS,
        "large_r6_v3": LARGE_R6_V3_BASE_PARAMS,
        "large_r6_v4": LARGE_R6_V4_BASE_PARAMS,
        "large_r6_v5": LARGE_R6_V5_BASE_PARAMS,
    }
    receipt = {
        "seeds": seed_map[fig_prefix],
        "passed": True,
        "contrasts": {
            "expch_lo_v1_ch": {"mean": 2.0},
            "pure_ssa_v1_ch": {"mean": 4.0},
            "expch_lo_v1_matched": {"mean": -0.5},
            "rep_go_pfc": {"mean": 2.0},
            "rep_go_pfc_noctx": {"mean": -0.2},
            "nov_go_pfc": {"mean": 4.5},
            "nov_go_pfc_noctx": {"mean": 0.1},
        },
        "summaries": {
            "AAAB_std": {"T_row0_mean": [0.1, 0.6, 0.05, 0.05]},
            "NoStim": {"T_row0_mean": [0.0, 0.0, 0.0, 0.0]},
        },
    }
    bp = param_map[fig_prefix]
    paths = generate_large_r6_v0_to_v3_figures(
        net, bp, fig_dir, receipt, spont, demo, fig_prefix=fig_prefix
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith(f"docs/subprojects/omission-techtree/figures/{fig_prefix}_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"
