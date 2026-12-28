"""Unit tests for Tier 1 Lite Rung 3: Continuous Non-Reset Long-Term Habituation (E->E sSTD)."""
from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import (
    build_adexeph_network,
    build_jitted_adexeph_stepper,
    validate_techtree_seeds,
)
from jomission.omission_techtree.lite_r1_fixation import LITE_R1_DEV_SEEDS_10
from jomission.omission_techtree.lite_r2_flash import LITE_R2_DEV_SEEDS_10
from jomission.omission_techtree.lite_r3_lthab import (
    FLASH_START_STEPS,
    LITE_R3_DEV_SEEDS_10,
    LiteR3Params,
    build_jitted_adexeph_sstd_stepper,
    run_adexeph_lthab_trial,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r3_lthab_v1.json"


def test_r3_seeds_disjoint_from_r1_r2_and_confirmatory():
    s = validate_techtree_seeds(LITE_R3_DEV_SEEDS_10, tier="lite")
    assert len(s) == 10
    assert set(s).isdisjoint(set(LITE_R1_DEV_SEEDS_10))
    assert set(s).isdisjoint(set(LITE_R2_DEV_SEEDS_10))
    assert set(s).isdisjoint(set(range(14127, 14135)))


def test_sstd_stepper_unit_scale_bitwise_parity():
    net = build_adexeph_network("lite")
    lam = 0.008
    init_ref, step_ref = build_jitted_adexeph_stepper(net, n_steps=100, dt_ms=0.1, alpha=0.02, ext_lambda=lam)
    init_s, step_s = build_jitted_adexeph_sstd_stepper(net, n_steps=100, dt_ms=0.1, alpha=0.02, ext_lambda=lam)
    i_ext = jnp.full((net.n_neurons,), 160.0, dtype=jnp.float32)
    ones = jnp.ones((net.edge_pre.size,), dtype=jnp.float32)
    sr, spr = step_ref(init_ref(14141), i_ext)
    ss, sps = step_s(init_s(14141), i_ext, ones)
    assert float(jnp.max(jnp.abs(sr["V_mV"] - ss["V_mV"]))) == 0.0
    assert int(jnp.sum(spr != sps)) == 0


def test_udep_zero_and_pref1_bitwise_identity_short():
    net = build_adexeph_network("lite")
    p_short = LiteR3Params(active_duration_s=5.0, max_total_s=9.5)
    r_nf = run_adexeph_lthab_trial(net, seed=14141, alpha=0.02, flash_pA=0.0, u_dep=1.20, params=p_short)
    r_hf = run_adexeph_lthab_trial(net, seed=14141, alpha=0.02, flash_pA=180.0, u_dep=1.20, params=p_short)
    r_c0 = run_adexeph_lthab_trial(net, seed=14141, alpha=0.02, flash_pA=180.0, u_dep=0.0, params=p_short)
    assert r_c0["min_x_syn"] == 1.0 and r_c0["max_x_syn"] == 1.0
    assert p_short.x_min <= r_hf["min_x_syn"] <= r_hf["max_x_syn"] <= 1.0
    f1 = FLASH_START_STEPS[0]
    assert np.array_equal(r_nf["_active_rates_e"][:f1], r_hf["_active_rates_e"][:f1])


def test_lite_r3_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Lite R3 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_lite_r3_lthab_v1"
    assert d["jaxfne_version"] == "0.5.19"
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is True
    for k, v in d["gates"].items():
        assert v is True, f"Gate {k} failed"
    assert d["pref1_leakage_g1"]["hab_minus_no_max_abs_hz"] == 0.0
    assert d["pref1_leakage_g1"]["c0_minus_no_max_abs_hz"] == 0.0
    assert d["pref1_leakage_g1"]["alpha0_minus_no_max_abs_hz"] == 0.0
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for vk in ("V0", "V1", "V2", "V3"):
        pv = Path(d["visualization"][vk])
        p = pv if pv.is_absolute() else (ROOT / pv)
        assert p.exists() and p.stat().st_size > 10_000
