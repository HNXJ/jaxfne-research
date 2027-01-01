"""Unit tests for Tier 3 Large R8 (7-area V1->V2->V4->TEO->LIP->FEF->PFC, N=315) GDMS."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from jomission.harness.compile_cache import enable_xla_cache
from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
)
from jomission.omission_techtree.large_r6_egm import LARGE_R6_V4_BASE_PARAMS
from jomission.omission_techtree.large_r8_gdms import (
    LARGE_R8_BASE_PARAMS,
    LARGE_R8_DEV_SEEDS_20,
    LARGE_R8_DT005_SEEDS_6,
    LARGE_R8_PARAMS,
    _large_r8_task,
    generate_large_r8_v0_to_v3_figures,
    run_large_r8_qualification,
)
from jomission.omission_techtree.lite_r8_gdms import GDMSParams
from jomission.omission_techtree.mid_r8_gdms import MID_R8_PARAMS


def test_large_r8_seeds_and_firewall() -> None:
    assert len(LARGE_R8_DEV_SEEDS_20) == 20
    assert LARGE_R8_DEV_SEEDS_20 == list(range(16281, 16301))
    assert LARGE_R8_DT005_SEEDS_6 == list(range(16281, 16287))
    assert validate_techtree_seeds(LARGE_R8_DEV_SEEDS_20, tier="large") == LARGE_R8_DEV_SEEDS_20
    r8 = set(LARGE_R8_DEV_SEEDS_20)
    used_or_locked = (
        set(range(16101, 16281))  # Large R1-R7 v1, locked [16127..16134], diag [16135..16138]
        | set(range(16301, 16471))  # R3 v4-v6, R4 v2, R6 v2-v5
    )
    assert r8.isdisjoint(used_or_locked)


def test_large_r8_frozen_carryover_params() -> None:
    assert LARGE_R8_PARAMS == MID_R8_PARAMS
    d0 = asdict(GDMSParams())
    d8 = asdict(LARGE_R8_PARAMS)
    assert [k for k in d0 if d0[k] != d8[k]] == ["g_wm_pA"]
    assert d0["g_wm_pA"] == 45.0
    assert d8["g_wm_pA"] == 25.0
    assert d8["g_choice_pA"] == 160.0
    assert d8["dwell_steps"] == 2
    assert d8["g_om_pA"] == 0.0

    assert LARGE_R8_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS
    assert LARGE_R8_BASE_PARAMS.r4.r3.r1.motor_gain == 0.32
    assert LARGE_R8_BASE_PARAMS.r4.r3.r1.kd_sens_pA == 70.0


def test_large_r8_guards_and_xla_cache_contract(monkeypatch) -> None:
    with pytest.raises(PermissionError):
        run_large_r8_qualification(owner_authorized_large_r8=False)
    with pytest.raises(RuntimeError):
        run_large_r8_qualification(
            owner_authorized_large_r8=True,
            gdms_params=GDMSParams(g_om_pA=1.0),
        )
    monkeypatch.setenv("JOMISSION_ENABLE_XLA_CACHE", "0")
    info = enable_xla_cache()
    assert isinstance(info, dict)
    assert info.get("enabled") is False


def test_large_r8_worker_forwards_params(monkeypatch) -> None:
    import jomission.omission_techtree.large_r8_gdms as mod

    seen: dict[str, object] = {}
    monkeypatch.setattr(mod, "enable_xla_cache", lambda: {"enabled": False})
    monkeypatch.setattr(mod, "build_adexeph_network", lambda tier: ("net", tier))

    def fake_trial(net, **kwargs):
        seen["net"] = net
        seen["mg"] = kwargs["base_params"].r4.r3.r1.motor_gain
        seen["kd"] = kwargs["base_params"].r4.r3.r1.kd_sens_pA
        seen["g_wm"] = kwargs["gdms_params"].g_wm_pA
        seen["dt"] = kwargs["dt_ms_override"]
        return {"ok": True}

    monkeypatch.setattr(mod, "run_adexeph_gdms_trial", fake_trial)
    kind, seed, out = _large_r8_task(("dt005", 16281, ("NoStim",), asdict(LARGE_R8_PARAMS), 0.32, 70.0))
    assert (kind, seed, out) == ("dt005", 16281, {"NoStim": {"ok": True}})
    assert seen == {"net": ("net", "large"), "mg": 0.32, "kd": 70.0, "g_wm": 25.0, "dt": 0.05}


def test_large_r8_network_shape() -> None:
    net = build_adexeph_network("large")
    assert net.n_neurons == 315
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 5474
    assert list(net.areas) == ["V1", "V2", "V4", "TEO", "LIP", "FEF", "PFC"]


def test_large_r8_plotter_contract(tmp_path) -> None:
    net = build_adexeph_network("large")
    fig_dir = tmp_path / "docs" / "subprojects" / "omission-techtree" / "figures"
    spont = {
        "spikes": np.zeros((10000, net.n_neurons), dtype=np.float32),
        "max_cell_rate_hz": 13.0,
        "V_mV_corr": 0.02,
    }
    n_t = 160
    base_trace = {
        "spike_chunks_20ms": np.zeros((n_t, net.n_neurons), dtype=np.float32),
        "m_wm_trace": np.full((n_t, 4), 0.5, dtype=np.float64),
        "dm_trace": np.zeros(n_t, dtype=np.float64),
        "dn_trace": np.zeros(n_t, dtype=np.float64),
        "pos_trace": np.zeros((n_t, 2), dtype=np.float64),
        "meta": {"sample_on": 20, "test_on": 80},
    }
    d000 = {"trace": dict(base_trace)}
    d050 = {"trace": dict(base_trace)}
    d100 = {"trace": dict(base_trace)}
    receipt = {
        "seeds": LARGE_R8_DEV_SEEDS_20,
        "passed": True,
        "params": {"g_wm_pA": 25.0, "g_choice_pA": 160.0},
        "psychometric_lams": [0.0, 0.25, 0.5, 0.75, 1.0],
        "psychometric_d_diff": [-0.6, -0.3, 0.1, 0.6, 0.7],
        "psychometric_dpx": [-0.01, -0.005, 0.02, 0.04, 0.05],
        "spearman_d_diff": 1.0,
        "spearman_dpx": 1.0,
        "contrasts": {
            "delta_px_nm_minus_m_y_d100": {"mean": 0.055, "ci95_high": 0.065},
            "delta_px_nm_minus_m_y_nowm": {"mean": -0.001, "ci95_high": 0.005},
            "delta_px_nm_minus_m_y_nocomp": {"mean": 0.001, "ci95_high": 0.007},
            "delta_px_nm_minus_m_y_alpha0": {"mean": 0.062, "ci95_high": 0.072},
        },
        "summaries": {
            "AC_AC": {"test_d_diff_mean": -0.48, "delay_cos_ret_mean": 0.97},
            "AC_C": {"test_d_diff_mean": -0.01, "delay_cos_ret_mean": 0.97},
            "AC_BD": {"test_d_diff_mean": 0.82, "delay_cos_ret_mean": 0.97},
        },
    }
    paths = generate_large_r8_v0_to_v3_figures(
        net, LARGE_R8_BASE_PARAMS, fig_dir, receipt, spont, d000, d050, d100
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for key, rel in paths.items():
        assert rel.startswith("docs/subprojects/omission-techtree/figures/large_r8_v1_")
        assert (tmp_path / rel).stat().st_size > 1000, f"Empty PNG for {key}"
