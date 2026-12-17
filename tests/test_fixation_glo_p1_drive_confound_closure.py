"""Tests for Fixation-GLO P1 drive-confound closure and frozen unsigned P2 protocol spec."""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from jomission.fixation_boat.glo_hierarchy_audit import guard_seed

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / "results" / "fixation_boat" / "fixation_glo_p1_drive_confound_closure_v1.json"
P2_SPEC = ROOT / "docs" / "programme" / "SPEC_FIXATION_GLO_P2_MULTISCALE_RF_FROZEN_2026-12-17.md"


def test_p1_closure_seed_2026_locked() -> None:
    with pytest.raises(RuntimeError, match="Seed 2026"):
        guard_seed(2026)


def test_p1_drive_confound_closure_receipt_and_p2_spec() -> None:
    assert OUT_JSON.exists(), "fixation_glo_p1_drive_confound_closure_v1.json missing"
    d = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "fixation_glo_p1_drive_confound_closure_v1"
    assert d["seeds"] == [2018, 2019, 2020, 2021]
    assert 2026 not in d["seeds"]
    assert d["seed_2026_executed"] is False
    assert d["held_out_seed_2026_untouched"] is True
    assert d["oglo_omission_firewall_intact"] is True
    assert d["zero_omissions_verified"] is True
    assert d["k_v_neural_arms"] == 0.0
    assert d["zero_u_ab_oracle_in_pfc"] is True
    assert d["p2_multiscale_executed"] is False

    # Coverage uniformity contributes beyond aggregate drive at matched high & baseline drive
    pc = d["paired_matched_drive_contrasts_0ms"]
    hi = pc["high_drive_015_local_minus_global_matched"]
    assert hi["AAAA_GO_delta"]["ci95_low"] > 0.0
    assert hi["pos4_h_delta"]["ci95_low"] > 0.0
    base015 = pc["baseline_drive_015_local_matched_minus_global"]
    assert base015["AAAB_GO_delta"]["ci95_low"] > 0.0
    assert base015["pos4_h_delta"]["ci95_low"] > 0.0
    base040 = pc["baseline_drive_040_local_matched_minus_raw"]
    assert base040["AAAA_GO_delta"]["ci95_low"] > 0.0

    # All 6 cells finite
    for arm_k in ("global_matched_local_015", "local_matched_raw040_015", "local_matched_raw040_040"):
        for jk in ("jitter_0ms", "jitter_80ms"):
            c = d["cells"][arm_k][jk]
            assert math.isfinite(c["drive_audit_p4"]["sum_h_pre"])
            assert math.isfinite(c["PFC"]["AAAA_p4_minus_p3_GO_hz"]["mean"])
            assert 0.0 <= c["heldout_trial_decoding"]["h_pre_24"]["pos4_acc_2fold"]["mean"] <= 1.0

    # Frozen unsigned P2 spec exists and preserves holds
    assert P2_SPEC.exists(), "Frozen P2 protocol spec missing"
    spec_text = P2_SPEC.read_text(encoding="utf-8")
    assert "UNSIGNED — PENDING OWNER AUTHORIZATION" in spec_text
    assert "p2_multiscale_executed: false" in spec_text
    assert "seed 2026" in spec_text.lower()
