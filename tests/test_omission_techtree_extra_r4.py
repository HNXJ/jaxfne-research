"""Unit tests for Tier 4 Extra R4 (10-area V1->V2->V4->MT->TEO->TE->LIP->7A->FEF->PFC, N=450) fixation GLO."""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.extra_r3_lthab import EXTRA_R3_AREA_COLORS, EXTRA_R3_AREA_LAG_STEPS
from jomission.omission_techtree.extra_r4_glo import (
    EXTRA_R4_DEV_SEEDS_10,
    EXTRA_R4_E_LAG_STEPS,
    EXTRA_R4_PARAMS,
    EXTRA_R4_V2_DEV_SEEDS_10,
    EXTRA_R4_V2_PARAMS,
    EXTRA_R4_V3_DEV_SEEDS_10,
    EXTRA_R4_V3_PARAMS,
    EXTRA_R4_V4_DEV_SEEDS_20,
    EXTRA_R4_V4_PARAMS,
    ExtraR4Params,
    _apply_ev_area_lag,
    _paired_diff_vec_fast,
    _summarize_extra_glo_arm,
    generate_extra_r4_v0_to_v3_figures,
    run_extra_r4_qualification,
)
from jomission.omission_techtree.large_r4_glo import run_large_glo_trial
from jomission.omission_techtree.lite_r1_fixation import LiteR1Params
from jomission.omission_techtree.lite_r3_lthab import LiteR3Params
from jomission.omission_techtree.lite_r4_glo import (
    GLO_COND_NAMES,
    LiteR4Params,
    _metric_go_mean,
    _paired_diff_vec,
    _summarize_glo_arm,
    run_adexeph_glo_trial,
)
from jomission.omission_techtree.mid_r3_lthab import verify_mid_sstd_wscale1_parity

ROOT = Path(__file__).resolve().parents[1]


def test_extra_r4_seeds_params_and_locked_rejected() -> None:
    assert EXTRA_R4_DEV_SEEDS_10 == list(range(17161, 17171))
    assert validate_techtree_seeds(EXTRA_R4_DEV_SEEDS_10, tier="extra") == EXTRA_R4_DEV_SEEDS_10
    s = set(EXTRA_R4_DEV_SEEDS_10)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17161))  # R3 v1
        | set(range(17301, 17351))  # R1 v2, R3 v2, R3 v3
    )
    assert s.isdisjoint(used_or_locked)
    with pytest.raises(RuntimeError):
        validate_techtree_seeds([17127, 17161], tier="extra")

    base = LiteR4Params()
    assert EXTRA_R4_PARAMS == LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(kp_sens_pA=320.0, motor_gain=0.20)))
    assert EXTRA_R4_PARAMS.r3.r1.kp_sens_pA == 320.0
    assert EXTRA_R4_PARAMS.r3.r1.motor_gain == 0.20
    for field_name in base.__dataclass_fields__:
        if field_name == "r3":
            continue
        assert getattr(EXTRA_R4_PARAMS, field_name) == getattr(base, field_name)
    for r3_field in base.r3.__dataclass_fields__:
        if r3_field == "r1":
            continue
        assert getattr(EXTRA_R4_PARAMS.r3, r3_field) == getattr(base.r3, r3_field)
    for r1_field in base.r3.r1.__dataclass_fields__:
        if r1_field in ("kp_sens_pA", "motor_gain"):
            assert getattr(EXTRA_R4_PARAMS.r3.r1, r1_field) != getattr(base.r3.r1, r1_field)
        else:
            assert getattr(EXTRA_R4_PARAMS.r3.r1, r1_field) == getattr(base.r3.r1, r1_field)

    assert EXTRA_R4_E_LAG_STEPS == EXTRA_R3_AREA_LAG_STEPS["PFC"] == 4
    assert EXTRA_R4_PARAMS.probe_p4_step + EXTRA_R4_E_LAG_STEPS + EXTRA_R4_PARAMS.evoked_window_steps <= EXTRA_R4_PARAMS.n_active_steps
    assert EXTRA_R3_AREA_COLORS["TE"] == "#882255"


def test_extra_r4_v2_seeds_and_single_delta() -> None:
    assert EXTRA_R4_V2_DEV_SEEDS_10 == list(range(17351, 17361))
    assert validate_techtree_seeds(EXTRA_R4_V2_DEV_SEEDS_10, tier="extra") == EXTRA_R4_V2_DEV_SEEDS_10
    v2 = set(EXTRA_R4_V2_DEV_SEEDS_10)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17301, 17351))  # R1 v2, R3 v2, R3 v3
    )
    assert v2.isdisjoint(used_or_locked)
    assert isinstance(EXTRA_R4_V2_PARAMS, ExtraR4Params)
    assert EXTRA_R4_V2_PARAMS.acq_margin_s == 14.0
    assert abs(EXTRA_R4_V2_PARAMS.max_total_s - 30.6) < 1e-9
    assert abs(EXTRA_R4_PARAMS.max_total_s - 23.6) < 1e-9
    # Every LiteR4Params / r3 / r1 field matches EXTRA_R4_PARAMS verbatim
    for field_name in EXTRA_R4_PARAMS.__dataclass_fields__:
        assert getattr(EXTRA_R4_V2_PARAMS, field_name) == getattr(EXTRA_R4_PARAMS, field_name)
    # Spawn safety roundtrip
    rt = pickle.loads(pickle.dumps(EXTRA_R4_V2_PARAMS))
    assert rt == EXTRA_R4_V2_PARAMS
    assert abs(rt.max_total_s - 30.6) < 1e-9


def test_extra_r4_v3_seeds_lag_and_parity() -> None:
    assert EXTRA_R4_V3_DEV_SEEDS_10 == list(range(17361, 17371))
    assert validate_techtree_seeds(EXTRA_R4_V3_DEV_SEEDS_10, tier="extra") == EXTRA_R4_V3_DEV_SEEDS_10
    v3 = set(EXTRA_R4_V3_DEV_SEEDS_10)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17301, 17361))  # R1 v2, R3 v2, R3 v3, R4 v2
    )
    assert v3.isdisjoint(used_or_locked)
    assert EXTRA_R4_V3_PARAMS == EXTRA_R4_V2_PARAMS
    p = EXTRA_R4_V3_PARAMS
    areas = ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]
    for a in areas:
        lag = EXTRA_R3_AREA_LAG_STEPS[a]
        assert 0 <= lag and p.probe_p4_step + lag + p.evoked_window_steps <= p.n_active_steps

    # Lag-0 exact parity and out-of-bounds ValueError check
    rng_rates = np.arange(p.n_active_steps * len(areas), dtype=np.float64).reshape(p.n_active_steps, len(areas))
    p4, win = p.probe_p4_step, p.evoked_window_steps
    ev0 = {a: float(np.mean(rng_rates[p4 : p4 + win, ai])) for ai, a in enumerate(areas)}
    res0 = _apply_ev_area_lag(
        {"ev_p4_hz": dict(ev0), "active_rates_e": rng_rates, "trace": {"x": 1}},
        areas, p, {a: 0 for a in areas},
    )
    assert res0["ev_p4_hz"] == ev0
    assert res0["ev_p4_hz_unshifted"] == ev0
    assert "active_rates_e" not in res0 and "trace" not in res0
    res4 = _apply_ev_area_lag(
        {"ev_p4_hz": dict(ev0), "active_rates_e": rng_rates},
        areas, p, {**{a: 0 for a in areas}, "PFC": 4},
    )
    assert res4["ev_p4_hz"]["PFC"] == float(np.mean(rng_rates[p4 + 4 : p4 + 4 + win, 9]))
    assert res4["ev_p4_hz_unshifted"]["PFC"] == ev0["PFC"]
    with pytest.raises(ValueError):
        _apply_ev_area_lag({"ev_p4_hz": dict(ev0), "active_rates_e": rng_rates}, areas, p, {**{a: 0 for a in areas}, "PFC": -1})
    with pytest.raises(ValueError):
        _apply_ev_area_lag({"ev_p4_hz": dict(ev0), "active_rates_e": rng_rates}, areas, p, {**{a: 0 for a in areas}, "PFC": 20})


def test_extra_r4_v4_seeds_and_fast_summary_parity() -> None:
    assert EXTRA_R4_V4_DEV_SEEDS_20 == list(range(17371, 17391))
    assert validate_techtree_seeds(EXTRA_R4_V4_DEV_SEEDS_20, tier="extra") == EXTRA_R4_V4_DEV_SEEDS_20
    v4 = set(EXTRA_R4_V4_DEV_SEEDS_20)
    used_or_locked = (
        set(range(17101, 17121))  # R1 v1, R2 v1
        | set(range(17127, 17135))  # locked confirmatory
        | set(range(17135, 17139))  # diagnostic
        | set(range(17141, 17171))  # R3 v1, R4 v1
        | set(range(17301, 17371))  # R1 v2, R3 v2, R3 v3, R4 v2, R4 v3
    )
    assert v4.isdisjoint(used_or_locked)
    assert EXTRA_R4_V4_PARAMS == EXTRA_R4_V3_PARAMS

    areas = ("V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC")
    rng = np.random.default_rng(42)

    def _mk_cond(offset: float) -> dict:
        return {
            "completed": True,
            "psth_complete": True,
            "n_aborted": 0,
            "mean_active_error": float(0.15 + rng.uniform(0.0, 0.05)),
            "final_radius": float(0.10 + rng.uniform(0.0, 0.05)),
            "max_cell_rate_hz": 12.0,
            "min_x_syn": 0.5,
            "max_x_syn": 1.0,
            "min_yhat": 0.0,
            "max_yhat": 0.9,
            "all_finite": True,
            "ev_p4_hz": {a: float(5.0 + offset + rng.normal(0.0, 1.0)) for a in areas},
            "pre_p4_hz": {a: 4.0 for a in areas},
            "yhat_p4": [float(0.5 + offset * 0.1 + rng.normal(0.0, 0.1)), float(0.3 - offset * 0.1 + rng.normal(0.0, 0.1))],
            "e_p4_mean": [float(0.1 + offset * 0.05 + rng.normal(0.0, 0.05)), float(0.2 + offset * 0.05 + rng.normal(0.0, 0.05))],
        }

    bundles = [
        {
            "full": {c: _mk_cond(0.5 if c.endswith("dev") else 0.0) for c in GLO_COND_NAMES},
            "c0_no_ctx": {c: _mk_cond(0.0) for c in GLO_COND_NAMES},
        }
        for _ in range(10)
    ]
    ref_s = _summarize_glo_arm(bundles, "full", areas)
    got_s = _summarize_extra_glo_arm(bundles, "full", areas)
    assert got_s == ref_s
    assert _paired_diff_vec_fast(bundles, "full", "c0_no_ctx", _metric_go_mean("PFC")) == _paired_diff_vec(
        bundles, "full", "c0_no_ctx", _metric_go_mean("PFC")
    )


def test_extra_r4_auth_guard() -> None:
    with pytest.raises(PermissionError):
        run_extra_r4_qualification(owner_authorized_extra_r4=False)


def test_extra_r4_runner_enables_cache_before_import() -> None:
    runner_path = ROOT / "works" / "fixation-oglo" / "info" / "run_techtree_extra_r4_glo.py"
    src = runner_path.read_text(encoding="utf-8")
    assert src.index("enable_xla_cache()") < src.index("from jomission.omission_techtree.extra_r4_glo import")


def test_extra_r4_network_parity() -> None:
    net = build_adexeph_network("extra")
    assert net.n_neurons == 450
    assert net.eph_cross_area_edges == 0
    assert len(net.eph_kernel["src"]) == 7820
    assert list(net.areas) == ["V1", "V2", "V4", "MT", "TEO", "TE", "LIP", "7A", "FEF", "PFC"]
    p0 = verify_alpha0_bitwise_parity(net, seed=17161, dt_ms=0.1, n_steps=200)
    p1 = verify_mid_sstd_wscale1_parity(net, seed=17161, dt_ms=0.1, n_steps=200)
    assert p0["passed"] is True
    assert p1["passed"] is True


def test_extra_r4_e_lag0_bitwise_parity_and_bounds() -> None:
    net = build_adexeph_network("lite")
    p = LiteR4Params()
    r_ref = run_adexeph_glo_trial(net, seed=14151, hab_pattern="AAAA", probe_pattern="AAAB", params=p)
    r_got = run_large_glo_trial(net, seed=14151, hab_pattern="AAAA", probe_pattern="AAAB", params=p, e_lag_steps=0)
    assert r_got["mean_active_error"] == r_ref["mean_active_error"]
    assert r_got["ev_p4_hz"] == r_ref["ev_p4_hz"]
    assert r_got["yhat_p4"] == r_ref["yhat_p4"]
    assert r_got["e_p4_mean"] == r_ref["e_p4_mean"]
    assert r_got["e_p4_mean_unshifted"] == r_got["e_p4_mean"]
    with pytest.raises(ValueError):
        run_large_glo_trial(net, seed=14151, params=p, e_lag_steps=-1)
    with pytest.raises(ValueError):
        run_large_glo_trial(net, seed=14151, params=p, e_lag_steps=20)


@pytest.mark.parametrize("fig_prefix", ["extra_r4", "extra_r4_v2", "extra_r4_v3", "extra_r4_v4"])
def test_extra_r4_plotter_contract(tmp_path: Path, fig_prefix: str) -> None:
    net = build_adexeph_network("extra")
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

    is_v4 = fig_prefix.endswith("v4")
    is_v3 = fig_prefix.endswith("v3")
    is_v2 = fig_prefix.endswith("v2")
    receipt = {
        "seeds": list(
            EXTRA_R4_V4_DEV_SEEDS_20 if is_v4 else (EXTRA_R4_V3_DEV_SEEDS_10 if is_v3 else (EXTRA_R4_V2_DEV_SEEDS_10 if is_v2 else EXTRA_R4_DEV_SEEDS_10))
        ),
        "passed": True,
        "params": {
            "e_lag_steps": EXTRA_R4_E_LAG_STEPS,
            "ev_area_lag_steps": dict(EXTRA_R3_AREA_LAG_STEPS) if (is_v3 or is_v4) else None,
        },
        "arms": {
            "full": _mk_arm(1.4, 3.0),
            "no_std": _mk_arm(0.0, 2.5),
            "c0_no_ctx": _mk_arm(1.2, 0.8),
            "no_fb": _mk_arm(1.3, 2.9),
        },
    }
    paths = generate_extra_r4_v0_to_v3_figures(
        net,
        EXTRA_R4_V4_PARAMS if is_v4 else (EXTRA_R4_V3_PARAMS if is_v3 else (EXTRA_R4_V2_PARAMS if is_v2 else EXTRA_R4_PARAMS)),
        tmp_path / "docs/subprojects/omission-techtree/figures",
        receipt,
        spont,
        tr,
        tr,
        fig_prefix=fig_prefix,
    )
    assert set(paths.keys()) == {"V0", "V1", "V2", "V3"}
    for k, rel in paths.items():
        assert rel.startswith(f"docs/subprojects/omission-techtree/figures/{fig_prefix}_")
        p = tmp_path / rel
        assert p.is_file(), f"missing {k}: {rel}"
        assert p.stat().st_size > 1000, f"tiny {k}: {p.stat().st_size}"
