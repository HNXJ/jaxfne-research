"""Unit tests for Tier 3 Large R5 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) fixation OGLO."""
from __future__ import annotations

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.large_r4_glo import LARGE_R4_PARAMS
from jomission.omission_techtree.large_r5_oglo import (
    LARGE_R5_DEV_SEEDS_20,
    LARGE_R5_OM_LAG_STEPS,
    LARGE_R5_PARAMS,
    generate_large_r5_v0_to_v3_figures,
    run_large_r5_qualification,
)
from jomission.omission_techtree.lite_r5_oglo import (
    OGLO_COND_NAMES,
    LiteR5Params,
    _verify_r4_cross_path_parity,
)


def test_large_r5_seeds_and_firewall() -> None:
    assert len(LARGE_R5_DEV_SEEDS_20) == 20
    assert LARGE_R5_DEV_SEEDS_20 == list(range(16201, 16221))
    assert validate_techtree_seeds(LARGE_R5_DEV_SEEDS_20, tier="large") == LARGE_R5_DEV_SEEDS_20
    r5 = set(LARGE_R5_DEV_SEEDS_20)
    used_or_locked = (
        set(range(16101, 16121))  # Large R1, R2
        | set(range(16127, 16135))  # locked confirmatory
        | set(range(16135, 16139))  # diagnostic
        | set(range(16141, 16201))  # R3 v1, R4 v1, R3 v2, R3 v3
        | set(range(16241, 16301))  # reserved R6-R8
        | set(range(16301, 16371))  # R3 v4-v6, R4 v2
    )
    assert r5.isdisjoint(used_or_locked)


def test_large_r5_params_single_delta() -> None:
    base = LiteR5Params()
    assert LARGE_R5_OM_LAG_STEPS == 1
    assert LARGE_R5_PARAMS == LiteR5Params(r4=LARGE_R4_PARAMS, om_lag_steps=1)
    assert LARGE_R5_PARAMS.r4.r3.r1.motor_gain == 0.30
    assert LARGE_R5_PARAMS.om_lag_steps == 1
    for field_name in base.__dataclass_fields__:
        if field_name in ("r4", "om_lag_steps"):
            continue
        assert getattr(LARGE_R5_PARAMS, field_name) == getattr(base, field_name)


def test_large_r5_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_large_r5_qualification(owner_authorized_large_r5=False)


def test_enable_xla_cache_dict_contract(monkeypatch) -> None:
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False
    assert bool(info.get("enabled", False)) is False


def test_large_r5_network_cross_path_parity() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]
    parity = _verify_r4_cross_path_parity(net, seed=16201, params=LARGE_R5_PARAMS)
    assert parity["passed"] is True
    assert parity["max_rate_diff_hz"] == 0.0
    assert parity["max_v_corr_diff"] == 0.0
    assert parity["max_yhat_diff"] == 0.0
    assert parity["max_t_mat_diff"] == 0.0
    assert parity["max_e_prev_diff"] == 0.0


def test_large_r5_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("large")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 12.0,
        "V_mV_corr": 0.01,
    }

    def _fake_tr(n_ab: int = 0) -> dict:
        n_t = 40
        return {
            "n_aborted": n_ab,
            "trace": {
                "r": np.linspace(0.5, 0.2, n_t),
                "p_temp": np.linspace(0.0, 0.5, n_t),
                "e_om": np.zeros((n_t, 2), dtype=np.float64),
            },
        }

    cond_stub = {
        "p_temp_om_mean": {"mean": 0.4, "se": 0.05},
        "om_hz": {"PFC": {"mean": 5.0, "se": 0.5}, "V1": {"mean": 2.0, "se": 0.3}},
        "id_bias_om_hz": {"mean": 4.0, "se": 1.0},
    }
    receipt = {
        "seeds": LARGE_R5_DEV_SEEDS_20,
        "passed": True,
        "conditions": {c: cond_stub for c in OGLO_COND_NAMES},
    }
    paths = generate_large_r5_v0_to_v3_figures(
        net,
        LARGE_R5_PARAMS,
        fig_dir,
        receipt,
        spont,
        _fake_tr(1),
        _fake_tr(0),
        _fake_tr(2),
        _fake_tr(0),
        fig_prefix="large_r5",
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r5_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"
