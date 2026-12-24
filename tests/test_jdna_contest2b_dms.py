"""Tests for Autonomous Discovery Contest 2b (Fixation-DMS v2)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jomission.integrated.contest_harness import (
    CONTEST2_PUBLIC_SEEDS,
    CONTEST2B_PUBLIC_SEEDS,
    _simulate_dms_wm_batch,
    _simulate_dms_wm_batch_v2,
    derive_hidden_seeds,
    validate_contest2b_genome,
)
from jomission.paradigm.dms_protocols import encode_dms_stream, generate_dms_block

ROOT = Path(__file__).resolve().parents[1]


def test_validate_contest2b_genome_rejects_gaming_and_unknown_keys() -> None:
    validate_contest2b_genome({"g_nmda": 1.6, "lat_inh": 1.5, "da_d1_gate": 1.0, "use_stf": True})
    with pytest.raises(ValueError, match="da_d1_gate"):
        validate_contest2b_genome({"da_d1_gate": 1.5})
    with pytest.raises(ValueError, match="g_nmda"):
        validate_contest2b_genome({"g_nmda": -0.1})
    with pytest.raises(ValueError, match="unknown"):
        validate_contest2b_genome({"oracle_reset": True})
    with pytest.raises(ValueError, match="bool"):
        validate_contest2b_genome({"use_stf": 1})


def test_v2_reduces_identically_to_v1_when_hill_1_and_no_adapt() -> None:
    trials = generate_dms_block(6, seed=6018, with_distractor=True)
    stream, _ = encode_dms_stream(trials, dt_ms=5.0)
    stims = np.stack([stream, stream], axis=0)
    g = {"g_nmda": 0.95, "lat_inh": 0.25, "da_d1_gate": 0.85, "use_stf": True}
    r1 = _simulate_dms_wm_batch([9111, 9112], stims, g, scale_n=1.0)
    r2 = _simulate_dms_wm_batch_v2([9111, 9112], stims, {**g, "nmda_hill_n": 1.0, "g_adapt": 0.0}, scale_n=1.0)
    np.testing.assert_allclose(r2, r1, rtol=1e-6, atol=1e-6)


def test_contest2b_seed_disjointness_and_receipt_provenance() -> None:
    assert set(CONTEST2B_PUBLIC_SEEDS).isdisjoint(CONTEST2_PUBLIC_SEEDS)
    p_rec = ROOT / "results" / "integrated_city" / "jdna_contest2b_dms_v2.json"
    p_led = ROOT / "results" / "integrated_city" / "contest2b_dms_ledger.jsonl"
    if not p_rec.exists() or not p_led.exists():
        pytest.skip("Contest 2b receipt not present")

    rec = json.loads(p_rec.read_text(encoding="utf-8"))
    assert rec["schema"] == "jdna_contest2b_dms_v2"
    assert rec["empirical_omission_data_accessed"] is False
    assert rec["public_seeds"] == list(CONTEST2B_PUBLIC_SEEDS)
    assert len(rec["hidden_seeds_hash_derived"]) == 7
    assert set(rec["hidden_seeds_hash_derived"]).isdisjoint(CONTEST2B_PUBLIC_SEEDS)

    ledger_rows = [json.loads(ln) for ln in p_led.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pub_rows = [row for row in ledger_rows if row.get("round") == "public"]
    assert derive_hidden_seeds(pub_rows, n_hidden=7, lo=9200, hi=9999) == rec["hidden_seeds_hash_derived"]

    by_name = {r["name"]: r for r in rec["public_results"]}
    assert by_name["C2B_0_NoWM_Control"]["passed"] is False
    assert by_name["C2B_1_V1_C5_Baseline"]["passed"] is False
    assert by_name["C2B_1_V1_C5_Baseline"]["dist_acc_mean"] == 0.0
    assert by_name["C2B_7_UnbalancedNoise_FanoTrap"]["passed"] is False

    for sp in ("mouse", "macaque", "human"):
        assert rec["species_scaffold_replay"][sp]["deterministic_replay_ok"] is True
        assert rec["species_scaffold_replay"][sp]["qualitative_laminar_scaffold"] is True
