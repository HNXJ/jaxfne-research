"""Unit tests for Tier 1 Lite Rung 2: Fixation + Laminar Flash (AdexEph TFNE, dt=0.1 ms)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jomission.omission_techtree.adexeph_tfne import build_adexeph_network, validate_techtree_seeds
from jomission.omission_techtree.lite_r1_fixation import LITE_R1_DEV_SEEDS_10
from jomission.omission_techtree.lite_r2_flash import (
    LITE_R2_DEV_SEEDS_10,
    LiteR2Params,
    causal_trailing_boxcar,
    compute_psth_onset_peak_ms,
    compute_t20_latency_ms,
    run_adexeph_flash_trial,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "works" / "fixation-oglo" / "data" / "techtree_lite_r2_flash_v1.json"


def test_r2_seeds_disjoint_from_r1_and_confirmatory():
    s = validate_techtree_seeds(LITE_R2_DEV_SEEDS_10, tier="lite")
    assert len(s) == 10
    assert set(s).isdisjoint(set(LITE_R1_DEV_SEEDS_10))
    assert set(s).isdisjoint(set(range(14127, 14135)))


def test_causal_boxcar_and_t20_non_leakage():
    x = np.zeros(30, dtype=np.float64)
    x[10] = 10.0
    y = causal_trailing_boxcar(x, width=5)
    # Strictly zero before stimulus onset at t=10 (no backward smearing)
    assert np.all(y[:10] == 0.0)
    assert y[10] == pytest.approx(2.0)
    assert y[14] == pytest.approx(2.0)
    assert y[15] == pytest.approx(0.0)

    ds = np.zeros(120, dtype=np.float64)
    ds[25:30] = 2.0  # total 10 spikes; 20% = 2.0 reached at t=25
    assert compute_t20_latency_ms(ds, window_ms=120) == pytest.approx(25.0)
    assert np.isnan(compute_t20_latency_ms(np.zeros(120), window_ms=120))
    onset, peak = compute_psth_onset_peak_ms(y[10:], window_ms=20)
    assert onset == pytest.approx(0.0)
    assert peak == pytest.approx(0.0)
    on0, pk0 = compute_psth_onset_peak_ms(np.zeros(20), window_ms=20)
    assert np.isnan(on0) and np.isnan(pk0)


def test_preflash_bitwise_identity_single_seed():
    net = build_adexeph_network("lite")
    params = LiteR2Params()
    r_nf = run_adexeph_flash_trial(net, seed=14111, alpha=0.02, flash_pA=0.0, params=params)
    r_hf = run_adexeph_flash_trial(net, seed=14111, alpha=0.02, flash_pA=180.0, params=params)
    assert r_nf["psth_complete"] is True
    assert r_hf["psth_complete"] is True
    pre_bins = params.psth_pre_steps * 20
    assert np.array_equal(r_nf["_psth_1ms"][:pre_bins], r_hf["_psth_1ms"][:pre_bins])


def test_lite_r2_receipt_and_figures():
    if not RECEIPT.exists():
        pytest.skip("Lite R2 receipt not yet generated")
    d = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert d["schema"] == "techtree_lite_r2_flash_v1"
    assert d["jaxfne_version"] == "0.5.19"
    assert d["empirical_omission_data_accessed"] is False
    assert d["all_finite"] is True
    assert d["passed"] is True
    for k, v in d["gates"].items():
        assert v is True, f"Gate {k} failed"
    assert d["preflash_leakage_g1"]["high_minus_no_max_abs_hz"] == 0.0
    assert d["preflash_leakage_g1"]["low_minus_no_max_abs_hz"] == 0.0
    assert d["repeat_run_check"]["max_rel_diff"] <= 0.01
    for vk in ("V0", "V1", "V2", "V3"):
        pv = Path(d["visualization"][vk])
        p = pv if pv.is_absolute() else (ROOT / pv)
        assert p.exists() and p.stat().st_size > 10_000
