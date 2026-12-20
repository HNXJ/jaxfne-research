"""Verification tests for Fixation-GLO Confirmatory 2026 V2 receipt & Horizon III H3a receipt."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"


def test_confirmatory_2026_v2_receipt_invariants() -> None:
    path = RESULTS / "fixation_glo_confirmatory_2026_v2_receipt.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["protocol_id"] == "FIXATION-GLO-CONFIRMATORY-2026-V2"
    assert data["spec_sha"] == "83dcf9e9"
    assert data["single_pass_no_retuning"] is True
    assert data["seed"] == 2026
    assert data["seed_2026_executed"] is True
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["s_est_free_readout"] is True
    # Exact covariance decomposition residuals within float32 tolerance on seed 2026
    for rn in ("beta0.50_m1.0_d0ms", "beta0.15_m1.0_d200ms"):
        for cname in ("C4_LeadTonic", "C4_LT_Pop20", "C4_LT_Pop20_IndepNoise", "C4_LT_Pop20_SharedNoise"):
            cd = data["arm1_control_and_covariance"]["regimes"][rn][cname]["cov_decomp_pooled"]
            assert cd["pool0_identity_abs_err"] < 1e-4
            assert cd["torque_identity_abs_err"] < 1e-4
            assert -1.0 - 1e-6 <= cd["pool0_rho_corr_mean"] <= 1.0 + 1e-6
    # Verify exact null_value = 0.5 on Arm 2 AUC summaries
    for tname, tdata in data["arm2_full288_contextual_computation"]["tasks"].items():
        for aname, adata in tdata["arms"].items():
            assert adata["ep12"]["null_value"] == 0.5
            assert adata["ep2"]["null_value"] == 0.5


def test_h3_distractor_memory_receipt_invariants() -> None:
    path = RESULTS / "fixation_glo_h3_distractor_memory_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["protocol_id"] == "FIXATION-GLO-HORIZON3-D3-V1"
    assert data["seed_2026_executed"] is False
    assert data["zero_omissions_verified"] is True
    assert data["zero_slot_index_oracle"] is True
    assert data["zero_u_ab_oracle_in_pfc"] is True
    # Analytic-first gate skipped H3b cleanly when H3a failed threshold
    assert data["stage_H3a_analytic_ode_screen"]["gate_pass"] is False
    assert data["stage_H3b_full288_spiking_validation"] == {}
    for tname, tdata in data["stage_H3a_analytic_ode_screen"]["tasks"].items():
        for aname, adata in tdata.items():
            assert adata["roc_auc_ep12"]["null_value"] == 0.5
            assert adata["roc_auc_ep2"]["null_value"] == 0.5
