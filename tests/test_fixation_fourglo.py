"""Unit & receipt verification tests for Fixation-FourGLO."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.paradigm.fourglo_protocols import (
    FOURGLO_DEV_SEEDS_8,
    assert_fourglo_omission_free,
    encode_fourglo_stream,
    generate_fourglo_block,
    validate_fourglo_dev_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "results" / "fixation_fourglo" / "fixation_fourglo_v1.json"


def test_fourglo_seed_guard_and_omission_firewall() -> None:
    validate_fourglo_dev_seeds(FOURGLO_DEV_SEEDS_8)
    for bad in (1377, 2026, 2050, 3027, 4027, 5027, 5034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_fourglo_dev_seeds([bad])
    with pytest.raises(RuntimeError, match="OMISSION FIREWALL"):
        assert_fourglo_omission_free([("A", "A", "A", "X")])


def test_fourglo_block_generation_and_encoding() -> None:
    seqs = generate_fourglo_block("main", 30, seed=5018)
    assert len(seqs) == 30
    arr, spans = encode_fourglo_stream(seqs, dt_ms=5.0, slot_ms=500.0)
    assert arr.shape[1] == 4
    assert len(spans) == 30
    ms = generate_fourglo_block("many_standards", 10, seed=5019)
    assert all(len(set(s)) == 4 for s in ms)


def test_fourglo_receipt_if_present() -> None:
    if not RECEIPT.exists():
        pytest.skip("Receipt not yet generated")
    r = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert r["schema"] == "fixation_fourglo_v1"
    assert r["zero_omissions_verified"] is True
    assert r["empirical_omission_data_accessed"] is False
    assert r["arms"]["FG_A0_DynamicSTD_Context"]["admissibility"]["all_finite"] is True
