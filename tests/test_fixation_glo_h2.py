"""Unit, invariant, and receipt integrity tests for Fixation-GLO Horizon II."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from jomission.fixation_boat.glo_full288 import (
    TAU_SLOW_NP,
    assert_omission_free,
    exact_trace_step_np,
    guard_seed,
)
from jomission.fixation_boat.glo_stats import binary_entropy, paired_contrast, roc_auc, seed_inference
from jomission.paradigm.conditions import STIMULUS_OMITTED

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "fixation_boat"


def test_seed_inference_roc_auc_null_half_on_chance() -> None:
    res = seed_inference([0.5] * 8, null_value=0.5, metric_kind="roc_auc")
    assert res["null_value"] == 0.5
    assert res["mean"] == 0.5
    assert res["paired_t_p"] == 1.0
    assert res["exact_sign_flip_p_two_sided"] == 1.0
    assert res["cohens_dz"] == 0.0
    assert res["zero_variance"] is True
    assert res["zero_variance_non_null"] is False


def test_seed_inference_zero_var_non_null_no_sentinel() -> None:
    res = seed_inference([1.0] * 8, null_value=0.5, metric_kind="roc_auc")
    assert res["zero_variance"] is True
    assert res["zero_variance_non_null"] is True
    assert res["cohens_dz"] is None
    assert res["paired_t_stat"] is None
    assert res["paired_t_p"] == 0.0
    assert math.isclose(res["exact_sign_flip_p_two_sided"], 2.0 / 256.0, rel_tol=1e-12)


def test_seed_inference_descriptive_no_hypothesis_test() -> None:
    res = seed_inference([0.9, 0.92, 0.95, 0.91], metric_kind="descriptive")
    assert res["hypothesis_test_applicable"] is False
    assert res["null_value"] is None
    assert res["paired_t_p"] is None
    assert res["cohens_dz"] is None


def test_paired_contrast_and_roc_auc_helpers() -> None:
    c = paired_contrast([0.8, 0.9, 0.85, 0.88], [0.5, 0.5, 0.5, 0.5], label="test")
    assert c["null_value"] == 0.0
    assert c["label"] == "test"
    assert c["mean"] > 0.3
    assert c["paired_t_p"] < 0.001
    assert roc_auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert roc_auc([1.0, 1.0], [1.0, 1.0]) == 0.5
    assert math.isclose(binary_entropy(0.5), 1.0, abs_tol=1e-12)
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0


def test_exact_trace_step_dt_invariance_and_boundedness() -> None:
    z0 = np.zeros_like(TAU_SLOW_NP)
    drv = np.full_like(TAU_SLOW_NP, 1.2)
    dur_s = 0.500

    outs = {}
    for dt_ms in (2.0, 1.0, 0.5):
        n_steps = int(round(dur_s / (dt_ms * 1e-3)))
        z = z0.copy()
        for _ in range(n_steps):
            z = exact_trace_step_np(z, drv, dt_ms * 1e-3, TAU_SLOW_NP, 1.15, is_stim=True)
        for _ in range(int(round(0.250 / (dt_ms * 1e-3)))):
            z = exact_trace_step_np(z, 0.0, dt_ms * 1e-3, TAU_SLOW_NP, 1.15, is_stim=False)
        assert np.all(z >= 0.0) and np.all(z <= 1.0)
        outs[dt_ms] = z

    assert np.max(np.abs(outs[2.0] - outs[1.0])) < 1e-10
    assert np.max(np.abs(outs[1.0] - outs[0.5])) < 1e-10


def test_seed_2026_lock_and_omission_firewall() -> None:
    with pytest.raises(RuntimeError, match="2026"):
        guard_seed(2026)
    guard_seed(2025)
    assert_omission_free([[("A", "A", "B", "A")]])
    with pytest.raises(RuntimeError, match="Omission firewall"):
        assert_omission_free([[("A", "A", "B", STIMULUS_OMITTED)]])


def test_block_a_null_audit_receipt() -> None:
    path = RESULTS / "fixation_glo_null_audit_recomp_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["original_receipts_modified"] is False
    assert data["seed_2026_executed"] is False
    assert data["zero_omissions_verified"] is True
    assert data["global_counts"]["total_entries_audited"] == 344
    assert data["global_counts"]["material_null_flips"] == 60
    assert data["global_counts"]["zero_variance_sentinel_fixed"] == 77


def test_block_b_control_dissection_receipt() -> None:
    path = RESULTS / "fixation_glo_h2_control_dissection_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed_2026_executed"] is False
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["best_spiking_controller"] in {
        "C4_Original",
        "C4_LeadTonic",
        "C4_LT_PostSyn20ms",
        "C4_LT_PostSyn40ms",
    }
    assert "pop20_2regime_comparison" in data
    assert "beta0.15_m1.0_d200ms" in data["pop20_2regime_comparison"]
    assert len(data["closed_loop_ladder_8x100"]) == 6


def test_block_c_full288_stabilization_receipt() -> None:
    path = RESULTS / "fixation_glo_h2_full288_stabilization_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed_2026_executed"] is False
    assert data["zero_omissions_verified"] is True
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["s_est_free_readout"] is True
    c1_rates = data["stage_C1_isolated_local_stability"]["stim_rates_hz"]
    assert all(2.0 <= c1_rates[k] <= 25.0 for k in ("V1_E", "V4_E", "PFC_E"))
    assert data["stage_C3_plasticity_and_perturbation"]["max_rate_shift_at_lr1_pct"] < 15.0
    assert data["stage_C2_coupled_static_operating_point"]["stim_rates_hz"]["PFC_E"] < 30.0
    c4_corr = data["stage_C4_dt_invariance_and_correspondence"]["reduced_to_full_correspondence"]
    assert c4_corr["det_0bit"]["pearson_r_ep12"]["mean"] > 0.70
    assert c4_corr["sto_80_20"]["pearson_r_ep12"]["mean"] > 0.70


def test_block_d_contextual_computation_receipt() -> None:
    path = RESULTS / "fixation_glo_h2_contextual_computation_v1.json"
    if not path.exists():
        pytest.skip("Block D receipt pending completion")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed_2026_executed"] is False
    assert data["zero_omissions_verified"] is True
    assert data["k_v_neural_arms"] == 0.0
    assert data["zero_u_ab_oracle_in_pfc"] is True
    assert data["s_est_free_readout"] is True
    # Multi-seed entropy check: on 2nd-order XOR tasks, H(p4|p3) must be near 1.0 bit
    for tname in ("2nd_order_p1p3_xor_det", "2nd_order_p1p3_xor_80_20", "nonadj_distractor_p1p3_xor_80_20"):
        e1 = data["entropy_audits_8seeds_3epochs"][tname]["ep1"]
        assert e1["H_p4_given_p3_bits"]["mean"] > 0.90
        assert e1["H_p4_given_p1p3_bits"]["mean"] < (0.05 if tname.endswith("_det") else 0.80)
        # Every ROC-AUC block must explicitly test against null_value = 0.5
        for aname, adata in data["tasks"][tname]["arms"].items():
            assert adata["roc_auc_ep12"]["null_value"] == 0.5
            assert adata["roc_auc_ep2"]["null_value"] == 0.5


def test_p11_cov_decomp_identities_and_correlations() -> None:
    path = RESULTS / "fixation_glo_h2_cov_decomp_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed_2026_executed"] is False
    assert data["k_v_neural_arms"] == 0.0
    for rname in ("beta0.50_m1.0_d0ms", "beta0.15_m1.0_d200ms"):
        for cname, cdata in data["regimes"][rname].items():
            for mode in ("pooled", "within_trial_demeaned"):
                m = cdata[mode]
                # Exact variance identities within float32 accumulation tolerance
                assert m["pool0_identity_abs_err"]["max"] < 1e-4
                assert m["torque_identity_abs_err"]["max"] < 1e-4
                assert m["pool0_var_mean_formula_err"]["max"] < 1e-4
                rho = m["pool0_rho_corr_mean"]["mean"]
                assert -1.0 - 1e-6 <= rho <= 1.0 + 1e-6
        ind = data["regimes"][rname]["C4_LT_Pop20_IndepNoise"]["pooled"]
        sh = data["regimes"][rname]["C4_LT_Pop20_SharedNoise"]["pooled"]
        assert ind["pool0_rho_corr_mean"]["mean"] < sh["pool0_rho_corr_mean"]["mean"]
        assert ind["pool0_cov_frac"]["mean"] < sh["pool0_cov_frac"]["mean"]


def test_p12_contrasts_summary_integrity() -> None:
    path = RESULTS / "fixation_glo_h2_contrasts_summary_v1.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed_2026_executed"] is False
    d2 = data["contextual_paired_contrasts"]["2nd_order_p1p3_xor_det"]
    assert d2["M5a_Additive_288_minus_M2_Cond_1Step_Tracker"]["roc_auc_ep12"]["mean"] > 0.15
    assert d2["M5a_Additive_288_minus_M2_MinRNN"]["roc_auc_ep12"]["mean"] > 0.10
    assert d2["M5a_Additive_288_minus_M2_Cond_1Step_Tracker"]["roc_auc_ep12"]["null_value"] == 0.0
    dint_d2 = data["behavioral_dint_paired_contrasts"]["2nd_order_p1p3_xor_80_20"]
    assert dint_d2["M5b_minus_M5_OnlineReplay_288"]["peak_r_mean"]["sig_both_p05"] is False
