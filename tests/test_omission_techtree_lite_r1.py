"""Pre-execution and receipt verification tests for Omission Tech-Tree Lite Rung 1."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    TIER_AREAS,
    build_adexeph_network,
    run_ephaptic_chunk,
    validate_techtree_seeds,
    verify_alpha0_bitwise_parity,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r1_fixation_v1.json"
FIG_DIR = ROOT / "docs" / "subprojects" / "omission-techtree" / "figures"


def test_techtree_seed_firewall():
    assert validate_techtree_seeds(list(range(14101, 14111)), "lite") == list(range(14101, 14111))
    for bad in (14099, 14127, 14134, 14900, 15101, 12327, 8027):
        with pytest.raises(RuntimeError):
            validate_techtree_seeds([bad], "lite")


def test_all_four_tier_counts_and_ephaptic_isolation():
    expected = {"lite": 135, "mid": 225, "large": 315, "extra": 450}
    for tier, n_exp in expected.items():
        net = build_adexeph_network(tier)
        assert len(net.areas) == len(TIER_AREAS[tier])
        assert net.n_neurons == n_exp
        assert net.eph_cross_area_edges == 0
        assert int(np.sum(net.is_exc)) == int(0.8 * n_exp)
        assert int(np.sum(~net.is_exc)) == int(0.2 * n_exp)


def test_lite_alpha0_bitwise_parity_cpu():
    net = build_adexeph_network("lite")
    res = verify_alpha0_bitwise_parity(net, seed=14101, dt_ms=0.1, n_steps=100)
    assert res["max_abs_delta_V_mV"] == 0.0
    assert res["spike_diff_count"] == 0
    assert res["eph_cross_area_edges"] == 0
    assert res["passed"] is True


def test_lite_chunked_state_carry_with_dynamic_iext():
    net = build_adexeph_network("lite")
    i0 = np.full(net.n_neurons, 140.0, dtype=np.float32)
    i1 = np.full(net.n_neurons, 140.0, dtype=np.float32)
    i1[net.pool_mask("V1", "M", exc=True, channel=0)] += 120.0
    out0 = run_ephaptic_chunk(
        net, n_steps=50, dt_ms=0.1, alpha=0.02, i_ext_pA=i0, ext_lambda=0.0002, seed=14101, state=None
    )
    out1 = run_ephaptic_chunk(
        net, n_steps=50, dt_ms=0.1, alpha=0.02, i_ext_pA=i1, ext_lambda=0.0002, seed=14101, state=out0["state"]
    )
    assert np.all(np.isfinite(np.asarray(out1["spikes"])))
    assert "state" in out1


def test_lite_r1_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Lite R1 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_lite_r1_fixation_v1"
    assert d["jaxfne_version"] == "0.5.19"
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["gates"]["R1-G1_alpha0_bitwise_parity"] is True
    assert d["gates"]["R1-G2_physiological_admissibility"] is True
    assert d["gates"]["R1-G3_autonomous_fixation"] is True
    assert d["gates"]["R1-G5_dt_robustness_and_determinism"] is True
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for fn in (
        "lite_r1_v0_schematic.png",
        "lite_r1_v1_spont_raster.png",
        "lite_r1_v2_closed_loop.png",
        "lite_r1_v3_atlas.png",
    ):
        p = FIG_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {p}"
    assert math.isfinite(d["ephaptic_ablation_g4"]["active_err_diff_mean"])
