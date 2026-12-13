"""Strictly read-only tests for Fixation dual-timescale consolidation (B8) & 3-dev-seed benchmark."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "results/fixation_boat/stage1_dual_consolidation_and_freeze_2025.json"


def _load() -> dict:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_fixation_dual_consolidation_guards_and_protocol() -> None:
    d = _load()
    assert d["schema_version"] == "fixation_dual_consolidation_and_freeze_2025_v1"
    assert d["dev_seeds"] == [2025, 20251, 20252]
    assert 2026 not in d["dev_seeds"]
    assert d["held_out_seed_2026_untouched"] is True
    assert d["seed_2026_executed"] is False
    assert d["k_v"] == 0.0
    assert d["jit_equivalence"]["bit_identical"] is True
    assert d["frozen_confirmatory_protocol_v1"]["seed_2026_executed"] is False
    assert d["frozen_confirmatory_protocol_v1"]["requires_owner_authorization"] is True


def test_fixation_dual_consolidation_four_arms_three_seeds() -> None:
    d = _load()
    arms = d["arms"]
    expected = (
        "B4_annealed_eta",
        "B6_local_synaptic_consolidation",
        "B7_coordinated_eta_sigma_sq",
        "B8_dual_timescale_consolidation",
    )
    assert tuple(arms.keys()) == expected
    for aname in expected:
        rows = arms[aname]["seed_rows"]
        assert len(rows) == 3
        for sr in rows:
            assert sr["seed"] in (2025, 20251, 20252)
            assert math.isfinite(float(sr["mean_E1_to_E5_sust"]))
            assert math.isfinite(float(sr["E1_drift"]))
