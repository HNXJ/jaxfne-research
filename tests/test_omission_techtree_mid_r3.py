"""Pre-execution and receipt verification tests for Omission Tech-Tree Tier 2 Mid Rung 3."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.omission_techtree.adexeph_tfne import (
    TIER_AREAS,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.mid_r1_fixation import MID_R1_DEV_SEEDS_10
from jomission.omission_techtree.mid_r2_flash import MID_R2_DEV_SEEDS_10, MID_R2_V2_DEV_SEEDS_10
from jomission.omission_techtree.lite_r3_lthab import FLASH_START_STEPS
from jomission.omission_techtree.mid_r3_lthab import (
    MID_R3_AREA_LAG_STEPS,
    MID_R3_DEV_SEEDS_10,
    MID_R3_PARAMS,
    MID_R3_V2_DEV_SEEDS_10,
    MID_R3_V2_PARAMS,
    MID_R3_V3_DEV_SEEDS_10,
    MID_R3_V3_PARAMS,
    _paired_mid_hab_metrics,
    run_mid_r3_qualification,
    verify_mid_sstd_wscale1_parity,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r3_lthab_v1.json"
RECEIPT_V2 = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r3_lthab_v2.json"
RECEIPT_V3 = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r3_lthab_v3.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def test_mid_r3_seed_firewall_and_params():
    assert MID_R3_DEV_SEEDS_10 == list(range(15141, 15151))
    assert validate_techtree_seeds(MID_R3_DEV_SEEDS_10, "mid") == MID_R3_DEV_SEEDS_10
    assert set(MID_R3_DEV_SEEDS_10).isdisjoint(MID_R1_DEV_SEEDS_10)
    assert set(MID_R3_DEV_SEEDS_10).isdisjoint(MID_R2_DEV_SEEDS_10)
    assert set(MID_R3_DEV_SEEDS_10).isdisjoint(MID_R2_V2_DEV_SEEDS_10)
    assert set(MID_R3_DEV_SEEDS_10).isdisjoint({15135, 15136, 15191, 15192})
    assert set(MID_R3_DEV_SEEDS_10).isdisjoint(range(15127, 15135))
    assert MID_R3_PARAMS.evoked_window_steps == 8
    assert MID_R3_PARAMS.flash_duration_steps == 5


def test_mid_r3_requires_authorization_flag():
    with pytest.raises(PermissionError):
        run_mid_r3_qualification(owner_authorized_mid_r3=False)


def test_mid_r3_parity_and_wscale1_reduction():
    net = build_adexeph_network("mid")
    assert net.areas == TIER_AREAS["mid"] == ("V1", "V4", "TEO", "FEF", "PFC")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    res = verify_alpha0_bitwise_parity(net, seed=15141, dt_ms=0.1, n_steps=200)
    assert res["dv_alpha0_vs_ref"] == 0.0
    assert res["dv_alpha0_jit_vs_native"] == 0.0
    assert res["dv_chunked_vs_unsegmented"] == 0.0
    assert res["max_abs_delta_V_mV"] == 0.0
    assert res["spike_diff_count"] == 0
    assert res["passed"] is True
    w1 = verify_mid_sstd_wscale1_parity(net, seed=15141, dt_ms=0.1, n_steps=200)
    assert w1["max_abs_delta_V_mV"] == 0.0
    assert w1["spike_diff_count"] == 0
    assert w1["passed"] is True


def test_mid_r3_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Mid R3 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r3_lthab_v1"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is False
    for k in (
        "MR3-G1_frozen_parity_and_pref1_zero",
        "MR3-G2_admissibility_x_bounds_and_stationarity",
        "MR3-G3_continuous_16s_fixation",
        "MR3-G5_ephaptic_dt_and_determinism",
        "MR3-G6_visualizations_generated",
    ):
        assert d["gates"][k] is True
    for k in (
        "MR3-G4_habituation_falsifier_recovery",
        "MR3-G4a_habituation_depth",
        "MR3-G4b_falsifier_separation",
        "MR3-G4c_spontaneous_recovery",
    ):
        assert d["gates"][k] is False
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for fn in (
        "mid_r3_v0_schematic.png",
        "mid_r3_v1_spont_raster.png",
        "mid_r3_v2_closed_loop.png",
        "mid_r3_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"


def test_mid_r3_v2_seed_firewall_and_params():
    assert MID_R3_V2_DEV_SEEDS_10 == list(range(15161, 15171))
    assert validate_techtree_seeds(MID_R3_V2_DEV_SEEDS_10, "mid") == MID_R3_V2_DEV_SEEDS_10
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(MID_R1_DEV_SEEDS_10)
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(MID_R2_DEV_SEEDS_10)
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(MID_R2_V2_DEV_SEEDS_10)
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(MID_R3_DEV_SEEDS_10)
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(range(15151, 15161))
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint({15135, 15136, 15191, 15192})
    assert set(MID_R3_V2_DEV_SEEDS_10).isdisjoint(range(15127, 15135))
    assert MID_R3_V2_PARAMS.evoked_window_steps == 8
    assert MID_R3_V2_PARAMS.u_dep == 2.40


def test_mid_r3_v2_receipt_and_figures():
    if not RECEIPT_V2.exists():
        pytest.skip("Mid R3 v2 receipt not yet generated")
    d = json.loads(RECEIPT_V2.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r3_lthab_v2"
    assert d["parent_commit"] == "4d70c572"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["params"]["u_dep"] == 2.40
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is False
    for k in (
        "MR3-G1_frozen_parity_and_pref1_zero",
        "MR3-G2_admissibility_x_bounds_and_stationarity",
        "MR3-G3_continuous_16s_fixation",
        "MR3-G4b_falsifier_separation",
        "MR3-G4c_spontaneous_recovery",
        "MR3-G5_ephaptic_dt_and_determinism",
        "MR3-G6_visualizations_generated",
    ):
        assert d["gates"][k] is True
    for k in (
        "MR3-G4_habituation_falsifier_recovery",
        "MR3-G4a_habituation_depth",
    ):
        assert d["gates"][k] is False
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for fn in (
        "mid_r3_v2_v0_schematic.png",
        "mid_r3_v2_v1_spont_raster.png",
        "mid_r3_v2_v2_closed_loop.png",
        "mid_r3_v2_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"


def test_mid_r3_v3_seed_firewall_and_lag_alignment():
    import numpy as np

    assert MID_R3_V3_DEV_SEEDS_10 == list(range(15171, 15181))
    assert validate_techtree_seeds(MID_R3_V3_DEV_SEEDS_10, "mid") == MID_R3_V3_DEV_SEEDS_10
    for other in (MID_R1_DEV_SEEDS_10, MID_R2_DEV_SEEDS_10, MID_R2_V2_DEV_SEEDS_10, MID_R3_DEV_SEEDS_10, MID_R3_V2_DEV_SEEDS_10):
        assert set(MID_R3_V3_DEV_SEEDS_10).isdisjoint(other)
    assert set(MID_R3_V3_DEV_SEEDS_10).isdisjoint(range(15151, 15161))
    assert set(MID_R3_V3_DEV_SEEDS_10).isdisjoint({15135, 15136, 15191, 15192})
    assert set(MID_R3_V3_DEV_SEEDS_10).isdisjoint(range(15127, 15135))
    assert MID_R3_V3_PARAMS.u_dep == 1.20
    assert MID_R3_V3_PARAMS.evoked_window_steps == 6
    assert MID_R3_AREA_LAG_STEPS == {"V1": 0, "V4": 0, "TEO": 1, "FEF": 1, "PFC": 2}

    net = build_adexeph_network("mid")
    arr = np.zeros((800, 5), dtype=np.float64)
    for ai, a in enumerate(net.areas):
        lag = MID_R3_AREA_LAG_STEPS[a]
        fs = FLASH_START_STEPS[0]
        arr[fs + lag : fs + lag + 6, ai] = 10.0
    m = _paired_mid_hab_metrics(
        net,
        [{"_active_rates_e": arr}],
        [{"_active_rates_e": np.zeros_like(arr)}],
        MID_R3_V3_PARAMS,
        area_lag_steps=MID_R3_AREA_LAG_STEPS,
    )
    for a in net.areas:
        assert m["areas"][a]["flashes_evoked_e_hz"]["F1"]["mean"] == pytest.approx(10.0)


def test_mid_r3_v3_receipt_and_figures():
    if not RECEIPT_V3.exists():
        pytest.skip("Mid R3 v3 receipt not yet generated")
    d = json.loads(RECEIPT_V3.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r3_lthab_v3"
    assert d["parent_commit"] == "fb20a6d7"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["params"]["u_dep"] == 1.20
    assert d["params"]["evoked_window_steps"] == 6
    assert d["params"]["area_lag_steps"] == MID_R3_AREA_LAG_STEPS
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is True
    for k in (
        "MR3-G1_frozen_parity_and_pref1_zero",
        "MR3-G2_admissibility_x_bounds_and_stationarity",
        "MR3-G3_continuous_16s_fixation",
        "MR3-G4_habituation_falsifier_recovery",
        "MR3-G4a_habituation_depth",
        "MR3-G4b_falsifier_separation",
        "MR3-G4c_spontaneous_recovery",
        "MR3-G5_ephaptic_dt_and_determinism",
        "MR3-G6_visualizations_generated",
    ):
        assert d["gates"][k] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for fn in (
        "mid_r3_v3_v0_schematic.png",
        "mid_r3_v3_v1_spont_raster.png",
        "mid_r3_v3_v2_closed_loop.png",
        "mid_r3_v3_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"
