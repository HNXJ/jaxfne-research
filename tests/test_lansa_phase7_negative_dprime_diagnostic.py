"""Read-only verification test for Block 1 (GDSS P0): Phase 7 negative d' diagnostic."""
from __future__ import annotations

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIAG_JSON = ROOT / "results" / "lansa_divergence" / "lansa_phase7_negative_dprime_diagnostic_v1.json"


def test_phase7_negative_dprime_diagnostic_receipt() -> None:
    assert DIAG_JSON.exists(), f"Missing {DIAG_JSON}"
    data = json.loads(DIAG_JSON.read_text(encoding="utf-8"))
    assert data["schema_version"] == "lansa_phase7_negative_dprime_diagnostic_v1"

    dec = data["decoder_audit"]
    assert dec["sign_flipped"] is False
    assert dec["abs_dprime_taken"] is False
    assert dec["max_abs_se_error"] < 1e-12
    assert len(dec["phase7_arms"]) == 6
    for arm_name, arm in dec["phase7_arms"].items():
        assert arm["d_prime"] < 0.0, f"Expected negative d_prime preserved for {arm_name}"
        assert arm["se_abs_error"] < 1e-12

    win = data["lgn_temporal_window_audit"]["windows"]
    assert abs(win["int_700ms_1p0cyc"]["delta_0_minus_90_pA"]) < 1e-6
    assert abs(win["int_1200ms_2p0cyc"]["delta_0_minus_90_pA"]) < 1e-6
    assert win["phase7_800ms_1p2cyc"]["delta_0_minus_90_pA"] < -0.1
    assert "relu_delta_0_minus_90_pA" in win["phase7_800ms_1p2cyc"]
    assert "f1_signed_delta_0_minus_90_pA" in win["phase7_800ms_1p2cyc"]
    assert "se_recomputed_n5_actual" in dec["phase6_acute_sweep"]["alpha_0.0"]

    signs_p7 = {row["sign_0_minus_90"] for row in data["lgn_temporal_window_audit"]["phase_sweep_phase7_800ms"]}
    assert signs_p7 == {-1, 1}

    det = data["train_test_determinism_audit"]
    assert det["lgn_drive_is_deterministic_across_trials"] is True
    assert det["max_abs_lgn_drive_diff_across_seeds"] == 0.0

    props = data["propositions"]
    assert props["prop1_protocol_validity_of_heldout_dprime"]["verdict"] == "DEFECTIVE_DC_PROJECTION_WINDOW"
    assert props["prop2_ephaptic_improvement_over_alpha0"]["verdict"] == "NOT_ESTABLISHED_NO_UTILITY_GAIN"
    assert props["prop3_valid_scientific_claim_scope"]["verdict"] == "BOUND_TO_NULL_FUNCTIONAL_UTILITY_AND_DIAGNOSTIC_LIMITATION"
