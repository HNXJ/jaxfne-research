"""Tests for Autonomous Discovery Contest 2c (Fixation-DMS v3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jomission.integrated.contest_harness import (
    CONTEST2_PUBLIC_SEEDS,
    CONTEST2B_PUBLIC_SEEDS,
    CONTEST2C_PUBLIC_SEEDS,
    _simulate_dms_wm_batch_v2,
    _simulate_dms_wm_batch_v3,
    derive_hidden_seeds,
    validate_contest2c_genome,
)
from jomission.paradigm.dms_protocols import encode_dms_stream, generate_dms_block

ROOT = Path(__file__).resolve().parents[1]


def test_validate_contest2c_genome_rejects_out_of_bounds_and_unknown_keys() -> None:
    validate_contest2c_genome(
        {
            "g_nmda": 1.3,
            "lat_inh": 1.6,
            "u_ff_std": 0.003,
            "tau_ff_rec_ms": 900.0,
            "nmda_hill_n": 2.0,
            "nmda_half": 0.35,
            "g_adapt": 0.55,
        }
    )
    with pytest.raises(ValueError, match="u_ff_std"):
        validate_contest2c_genome({"u_ff_std": 0.05})
    with pytest.raises(ValueError, match="u_ff_std"):
        validate_contest2c_genome({"u_ff_std": -0.001})
    with pytest.raises(ValueError, match="tau_ff_rec_ms"):
        validate_contest2c_genome({"tau_ff_rec_ms": 100.0})
    with pytest.raises(ValueError, match="tau_ff_rec_ms"):
        validate_contest2c_genome({"tau_ff_rec_ms": 3000.0})
    with pytest.raises(ValueError, match="unknown"):
        validate_contest2c_genome({"oracle_reset": True})
    with pytest.raises(ValueError, match="bool"):
        validate_contest2c_genome({"use_stf": 1})


def test_v3_reduces_identically_to_v2_when_u_ff_std_is_zero() -> None:
    trials = generate_dms_block(6, seed=6018, with_distractor=True)
    stream, _ = encode_dms_stream(trials, dt_ms=5.0)
    stims = np.stack([stream, stream], axis=0)
    g = {
        "g_nmda": 1.2,
        "lat_inh": 2.2,
        "nmda_hill_n": 2.0,
        "nmda_half": 0.35,
        "g_adapt": 0.4,
    }
    r2 = _simulate_dms_wm_batch_v2([9121, 9122], stims, g, scale_n=1.0)
    r3 = _simulate_dms_wm_batch_v3([9121, 9122], stims, {**g, "u_ff_std": 0.0}, scale_n=1.0)
    np.testing.assert_allclose(r3, r2, rtol=1e-6, atol=1e-6)


def test_contest2c_seed_disjointness_receipt_and_double_dissociation() -> None:
    assert set(CONTEST2C_PUBLIC_SEEDS).isdisjoint(CONTEST2_PUBLIC_SEEDS)
    assert set(CONTEST2C_PUBLIC_SEEDS).isdisjoint(CONTEST2B_PUBLIC_SEEDS)

    p_rec = ROOT / "results" / "integrated_city" / "jdna_contest2c_dms_v3.json"
    p_led = ROOT / "results" / "integrated_city" / "contest2c_dms_ledger.jsonl"
    if not p_rec.exists() or not p_led.exists():
        pytest.skip("Contest 2c receipt not present")

    rec = json.loads(p_rec.read_text(encoding="utf-8"))
    assert rec["schema"] == "jdna_contest2c_dms_v3"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["public_seeds"] == list(CONTEST2C_PUBLIC_SEEDS)
    assert len(rec["hidden_seeds_hash_derived"]) == 7
    assert set(rec["hidden_seeds_hash_derived"]).isdisjoint(CONTEST2C_PUBLIC_SEEDS)
    assert set(rec["hidden_seeds_hash_derived"]).isdisjoint(CONTEST2B_PUBLIC_SEEDS)
    assert set(rec["hidden_seeds_hash_derived"]).isdisjoint(CONTEST2_PUBLIC_SEEDS)

    ledger_rows = [json.loads(ln) for ln in p_led.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pub_rows = [row for row in ledger_rows if row.get("round") == "public"]
    assert derive_hidden_seeds(pub_rows, n_hidden=7, lo=9200, hi=9999) == rec["hidden_seeds_hash_derived"]

    pub_by_name = {r["name"]: r for r in rec["public_results"]}
    assert pub_by_name["C2C_0_NoWM_Control"]["passed"] is False
    assert pub_by_name["C2C_1_V1_C5_Baseline"]["passed"] is False
    assert pub_by_name["C2C_2_NoFFSTD_Ablation"]["passed"] is False
    assert pub_by_name["C2C_3_NoAdapt_Ablation"]["passed"] is False
    assert pub_by_name["C2C_4_FFSTD_Bistable_Full"]["passed"] is True
    assert pub_by_name["C2C_5_FFSTD_Compact_Mid"]["passed"] is True
    assert pub_by_name["C2C_6_FFSTD_MinimalBytes"]["passed"] is True

    # Verify hidden round: winner passed all 7 gates on all 7 hash-derived hidden seeds
    assert rec["winner"] == "C2C_5_FFSTD_Compact_Mid"
    hid_by_name = {r["name"]: r for r in rec["hidden_results"]}
    assert len(hid_by_name) == 3
    for name in ("C2C_5_FFSTD_Compact_Mid", "C2C_6_FFSTD_MinimalBytes", "C2C_4_FFSTD_Bistable_Full"):
        assert hid_by_name[name]["passed"] is True
        assert all(hid_by_name[name]["gates"].values())

    for sp in ("mouse", "macaque", "human"):
        assert rec["species_scaffold_replay"][sp]["deterministic_replay_ok"] is True
        assert rec["species_scaffold_replay"][sp]["qualitative_laminar_scaffold"] is True
