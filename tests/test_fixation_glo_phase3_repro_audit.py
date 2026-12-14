"""Read-only verification test for Block 2 (GDSS P1): Phase 3 Part A reproduction audit."""
from __future__ import annotations

import hashlib
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEALED_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_2025_v1.json"
AUDIT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_phase3_repro_audit_v1.json"


def test_fixation_glo_phase3_repro_audit() -> None:
    assert AUDIT_JSON.exists(), f"Missing {AUDIT_JSON}"
    data = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "fixation_glo_phase3_repro_audit_v1"

    assert data["sealed_json_untouched"] is True
    assert data["sealed_sha256_before"] == data["sealed_sha256_after"]
    live_sha = hashlib.sha256(SEALED_JSON.read_bytes()).hexdigest()
    assert live_sha == data["sealed_sha256_before"], "Sealed Phase 3 JSON SHA changed!"

    assert data["seal_overwrite_guard_verified"] is True
    assert data["smoke_ep4"]["passed"] is True
    assert data["smoke_ep4"]["jit_equivalence"]["bit_identical"] is True
    assert data["smoke_ep4"]["fast_plant_parity_max_abs_err"] < 1e-5
    assert data["part0_accounting_ok"] is True

    assert data["max_abs_metric_diff_vs_sealed"] < 1e-4
    assert data["reproduction_verdict"] in ("PASS_EXACT", "PASS_FLOAT32_TOL")
    for regime_key, regime in data["partA_axis1_reproduction"].items():
        assert regime["temporal_advantage_delta"]["abs_diff"] == 0.0, regime_key
        assert regime["Learned_T1_B6_spiking"]["acquisition_rate"]["abs_diff"] == 0.0, regime_key
        assert regime["Learned_T1_B6_spiking"]["valid_reward_rate"]["abs_diff"] == 0.0, regime_key
