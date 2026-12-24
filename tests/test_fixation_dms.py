"""Unit & receipt verification tests for Fixation-DMS."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from jomission.paradigm.dms_protocols import (
    DMS_DEV_SEEDS_8,
    encode_dms_stream,
    generate_dms_block,
    validate_dms_dev_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / "results" / "fixation_dms" / "fixation_dms_v1.json"


def test_dms_seed_guard_and_protocol_balance() -> None:
    validate_dms_dev_seeds(DMS_DEV_SEEDS_8)
    for bad in (1377, 2026, 2050, 3027, 4027, 5027, 6027, 6034):
        with pytest.raises(RuntimeError, match="forbidden"):
            validate_dms_dev_seeds([bad])
    trials = generate_dms_block(20, seed=6018, with_distractor=True)
    assert sum(t.is_match for t in trials) == 10
    assert all(t.distractor is not None and t.distractor != t.sample for t in trials)
    arr, meta = encode_dms_stream(trials, dt_ms=5.0)
    assert arr.shape[1] == 4
    assert len(meta) == 20


def test_dms_receipt_if_present() -> None:
    if not RECEIPT.exists():
        pytest.skip("Receipt not yet generated")
    r = json.loads(RECEIPT.read_text(encoding="utf-8"))
    assert r["schema"] == "fixation_dms_v1"
    assert r["zero_omissions_verified"] is True
    assert r["empirical_omission_data_accessed"] is False
    for arm in r["arms"].values():
        assert arm["all_finite"] is True
        # Shuffled negative control should sit near 0.50
        assert 0.25 <= arm["shuffled_roc_auc_mean"] <= 0.75
