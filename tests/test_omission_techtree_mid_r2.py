"""Pre-execution and receipt verification tests for Omission Tech-Tree Tier 2 Mid Rung 2."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    TIER_AREAS,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.lite_r2_flash import LiteR2Params
from jomission.omission_techtree.mid_r1_fixation import MID_R1_DEV_SEEDS_10
from jomission.omission_techtree.mid_r2_flash import (
    MID_R2_DEV_SEEDS_10,
    MID_R2_V2_DEV_SEEDS_10,
    MID_R2_V2_PARAMS,
    _paired_mid_flash_metrics,
    run_mid_r2_qualification,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r2_flash_v1.json"
RECEIPT_V2 = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r2_flash_v2.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def test_mid_r2_seed_firewall():
    assert MID_R2_DEV_SEEDS_10 == list(range(15111, 15121))
    assert validate_techtree_seeds(MID_R2_DEV_SEEDS_10, "mid") == MID_R2_DEV_SEEDS_10
    for bad in (15099, 15127, 15134, 15900, 14111, 16111):
        with pytest.raises(RuntimeError):
            validate_techtree_seeds([bad], "mid")


def test_mid_r2_requires_authorization_flag():
    with pytest.raises(PermissionError):
        run_mid_r2_qualification(owner_authorized_mid_r2=False)


def test_mid_r2_network_and_parity_200():
    net = build_adexeph_network("mid")
    assert net.areas == TIER_AREAS["mid"] == ("V1", "V4", "TEO", "FEF", "PFC")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    res = verify_alpha0_bitwise_parity(net, seed=15111, dt_ms=0.1, n_steps=200)
    assert res["dv_alpha0_vs_ref"] == 0.0
    assert res["dv_alpha0_jit_vs_native"] == 0.0
    assert res["dv_chunked_vs_unsegmented"] == 0.0
    assert res["max_abs_delta_V_mV"] == 0.0
    assert res["spike_diff_count"] == 0
    assert res["passed"] is True


def test_paired_mid_flash_metrics_all_four_hops():
    net = build_adexeph_network("mid")
    params = LiteR2Params()
    n_bins = (params.psth_pre_steps + params.psth_post_steps) * 20
    pre = params.psth_pre_steps * 20
    base_rows = [{"_psth_1ms": np.zeros((n_bins, net.n_neurons), dtype=np.float64)} for _ in range(4)]
    flash_rows = []
    for k in range(4):
        arr = np.zeros((n_bins, net.n_neurons), dtype=np.float64)
        for idx, area in enumerate(net.areas):
            onset = pre + 10 + 10 * idx + k
            arr[onset : onset + 10, net.pool_mask(area, exc=True)] = 1.0
        flash_rows.append({"_psth_1ms": arr})
    m = _paired_mid_flash_metrics(net, flash_rows, base_rows, params)
    expected_hops = ["V4_minus_V1", "TEO_minus_V4", "FEF_minus_TEO", "PFC_minus_FEF"]
    assert list(m["paired_latency_tests"].keys()) == expected_hops
    for hop in expected_hops:
        lt = m["paired_latency_tests"][hop]
        assert lt["all_finite"] is True
        assert lt["diff_ms"]["mean"] == pytest.approx(10.0)
        assert lt["p_bonf"] == pytest.approx(min(1.0, 4.0 * lt["p_sf"]))


def test_mid_r2_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Mid R2 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r2_flash_v1"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is False
    assert d["gates"]["MR2-G2_physiological_admissibility_and_recovery"] is False
    for k in (
        "MR2-G1_frozen_parity_and_preflash_zero",
        "MR2-G3_fixation_preservation",
        "MR2-G4_propagation_latency_monotonicity",
        "MR2-G4a_evoked_propagation",
        "MR2-G4b_ascending_latency",
        "MR2-G4c_contrast_monotonicity",
        "MR2-G5_ephaptic_dt_and_determinism",
        "MR2-G6_visualizations_generated",
    ):
        assert d["gates"][k] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    assert list(d["high_flash_metrics"]["paired_latency_tests"].keys()) == [
        "V4_minus_V1",
        "TEO_minus_V4",
        "FEF_minus_TEO",
        "PFC_minus_FEF",
    ]
    for a in d["areas"]:
        assert math.isfinite(d["ephaptic_ablation_evoked_g5"][a]["diff_hz"]["mean"])
    for fn in (
        "mid_r2_v0_schematic.png",
        "mid_r2_v1_spont_raster.png",
        "mid_r2_v2_closed_loop.png",
        "mid_r2_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"


def test_mid_r2_v2_seed_firewall_and_params():
    assert MID_R2_V2_DEV_SEEDS_10 == [15121, 15122, 15123, 15124, 15125, 15126, 15137, 15138, 15139, 15140]
    assert len(set(MID_R2_V2_DEV_SEEDS_10)) == 10
    assert validate_techtree_seeds(MID_R2_V2_DEV_SEEDS_10, "mid") == MID_R2_V2_DEV_SEEDS_10
    assert set(MID_R2_V2_DEV_SEEDS_10).isdisjoint(MID_R1_DEV_SEEDS_10)
    assert set(MID_R2_V2_DEV_SEEDS_10).isdisjoint(MID_R2_DEV_SEEDS_10)
    assert set(MID_R2_V2_DEV_SEEDS_10).isdisjoint({15135, 15136})
    assert set(MID_R2_V2_DEV_SEEDS_10).isdisjoint(range(15127, 15135))
    assert MID_R2_V2_PARAMS.flash_duration_steps == 3


def test_mid_r2_v2_receipt_and_figures():
    if not RECEIPT_V2.exists():
        pytest.skip("Mid R2 v2 receipt not yet generated")
    d = json.loads(RECEIPT_V2.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r2_flash_v2"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["params"]["flash_duration_steps"] == 3
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is True
    for k in (
        "MR2-G1_frozen_parity_and_preflash_zero",
        "MR2-G2_physiological_admissibility_and_recovery",
        "MR2-G3_fixation_preservation",
        "MR2-G4_propagation_latency_monotonicity",
        "MR2-G4a_evoked_propagation",
        "MR2-G4b_ascending_latency",
        "MR2-G4c_contrast_monotonicity",
        "MR2-G5_ephaptic_dt_and_determinism",
        "MR2-G6_visualizations_generated",
    ):
        assert d["gates"][k] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for fn in (
        "mid_r2_v2_v0_schematic.png",
        "mid_r2_v2_v1_spont_raster.png",
        "mid_r2_v2_v2_closed_loop.png",
        "mid_r2_v2_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"
