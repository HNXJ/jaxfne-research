"""Pre-execution and receipt verification tests for Omission Tech-Tree Tier 2 Mid Rung 1."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from jomission.omission_techtree.adexeph_tfne import (
    TIER_AREAS,
    build_adexeph_network,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)
from jomission.omission_techtree.mid_r1_fixation import (
    MID_R1_DEV_SEEDS_10,
    run_mid_r1_qualification,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_mid_r1_fixation_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def test_mid_r1_seed_firewall():
    assert MID_R1_DEV_SEEDS_10 == list(range(15101, 15111))
    assert validate_techtree_seeds(MID_R1_DEV_SEEDS_10, "mid") == MID_R1_DEV_SEEDS_10
    for bad in (15099, 15127, 15134, 15900, 14101, 16101):
        with pytest.raises(RuntimeError):
            validate_techtree_seeds([bad], "mid")


def test_mid_r1_requires_authorization_flag():
    with pytest.raises(PermissionError):
        run_mid_r1_qualification(owner_authorized_mid_r1=False)


def test_mid_network_structure_and_alpha0_parity():
    net = build_adexeph_network("mid")
    assert net.areas == TIER_AREAS["mid"] == ("V1", "V4", "TEO", "FEF", "PFC")
    assert net.n_neurons == 225
    assert net.eph_cross_area_edges == 0
    res = verify_alpha0_bitwise_parity(net, seed=15101, dt_ms=0.1, n_steps=200)
    assert res["dv_alpha0_vs_ref"] == 0.0
    assert res["dv_alpha0_jit_vs_native"] == 0.0
    assert res["dv_chunked_vs_unsegmented"] == 0.0
    assert res["max_abs_delta_V_mV"] == 0.0
    assert res["spike_diff_count"] == 0
    assert res["passed"] is True


def test_mid_r1_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Mid R1 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_mid_r1_fixation_v1"
    assert d["tier"] == "mid"
    assert d["areas"] == ["V1", "V4", "TEO", "FEF", "PFC"]
    assert d["n_neurons"] == 225
    assert d["eph_cross_area_edges"] == 0
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["gates"]["MR1-G1_alpha0_bitwise_parity"] is True
    assert d["gates"]["MR1-G2_physiological_admissibility"] is True
    assert d["gates"]["MR1-G3_autonomous_fixation"] is True
    assert d["gates"]["MR1-G4_ephaptic_diagnostic_recorded"] is True
    assert d["gates"]["MR1-G5_dt_robustness_and_determinism"] is True
    assert d["gates"]["MR1-G6_visualizations_generated"] is True
    assert d["passed"] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    assert math.isfinite(d["ephaptic_ablation_g4"]["active_err_diff_mean"])
    for fn in (
        "mid_r1_v0_schematic.png",
        "mid_r1_v1_spont_raster.png",
        "mid_r1_v2_closed_loop.png",
        "mid_r1_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"
