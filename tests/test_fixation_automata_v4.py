"""Unit and receipt tests for Fixation Automata Round 4 (DMS v4, OGLO 6e, Parity v3)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from jomission.fixation_hierarchy.hierarchy_7area import (
    OGLO_7AREA_DEV_8,
    Hierarchy7Config,
)
from jomission.fixation_hierarchy.sim_engine import simulate_7area_trial_batch

ROOT = Path(__file__).resolve().parents[1]
R_DM_V4 = ROOT / "results" / "fixation_dms" / "fixation_dms_v4.json"
R_OG_6E = ROOT / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6e_v1.json"
R_UP_V3 = ROOT / "results" / "fixation_boat" / "fixation_unified_parity_v3.json"
LEAN_V4 = ROOT / "formal" / "fixation_glo_lean" / "FixationGloLean" / "FixationV4Theorems.lean"


def test_round4_flags_default_false_and_lean_file() -> None:
    cfg = Hierarchy7Config(n_feat=2)
    assert cfg.use_dms_dynamic_gate is False
    assert cfg.use_stf_aware_omit_v4 is False
    assert cfg.use_is_stim_flag is False

    stim = np.zeros((1, 80, 2), dtype=np.float32)
    stim[0, 10:30, 0] = 1.0
    r1 = simulate_7area_trial_batch([OGLO_7AREA_DEV_8[0]], stim, cfg)
    r2 = simulate_7area_trial_batch(
        [OGLO_7AREA_DEV_8[0]],
        stim,
        cfg,
        use_dms_dynamic_gate=False,
        use_stf_aware_omit_v4=False,
    )
    assert np.array_equal(r1["r_e"], r2["r_e"])
    assert np.array_equal(r1["r_e_feat"], r2["r_e_feat"])

    assert LEAN_V4.exists()
    txt = LEAN_V4.read_text(encoding="utf-8")
    assert "sorry" not in txt.split("-/")[-1]
    assert "theorem dynamic_silence_gate_separates_distractor_from_sample" in txt
    assert "theorem soa_robust_high_rep_window" in txt
    assert "theorem stf_aware_omission_cancels_wm_perseveration" in txt


def test_round4_receipts_invariants() -> None:
    if not (R_DM_V4.exists() and R_OG_6E.exists() and R_UP_V3.exists()):
        pytest.skip("Round 4 receipts not yet generated")

    dm = json.loads(R_DM_V4.read_text(encoding="utf-8"))
    assert dm["schema"] == "fixation_dms_v4"
    assert dm["empirical_omission_data_accessed"] is False
    assert dm["use_is_stim_flag"] is False
    assert dm["all_m4_holm_lt_0p05"] is False
    assert dm["arms"]["DMS4_A0_NoNMDA_Clean"]["delay_decode_acc_mean"] < 0.40
    assert dm["arms"]["DMS4_A1_DynGate_Clean"]["delay_decode_acc_mean"] > 0.90
    assert dm["arms"]["DMS4_A1_DynGate_Clean"]["roc_auc_mean"] > 0.98
    assert dm["arms"]["DMS4_A2_DynGate_Dist_DA0p0"]["delay_decode_acc_mean"] > 0.35
    assert dm["secondary"]["aug2x_acc_diff"] == 0.0

    og = json.loads(R_OG_6E.read_text(encoding="utf-8"))
    assert og["schema"] == "fixation_oglo_7area_stage6e_v1"
    assert og["empirical_omission_data_accessed"] is False
    assert og["use_is_stim_flag"] is False
    assert og["arms"]["A7_S6E_A3_SOA1200"]["all_finite"] is True
    assert og["arms"]["A7_S6E_A4_SOA1500"]["all_finite"] is True
    assert og["arms"]["A7_S6E_A3_SOA1200"]["selectivity_mean"] > 0.4
    assert og["arms"]["A7_S6E_A3_SOA1200"]["pfc_o_temp_delay_hz_mean"] > 1.0
    assert og["arms"]["A7_S6E_A3_SOA1200"]["pfc_o_ident_hz_mean"] < 0.0
    assert og["arms"]["A7_S6E_A4_SOA1500"]["pfc_o_ident_hz_mean"] < 0.0
    assert og["aug2x_t_hat_diff_s"] == 0.0
    assert og["dt_conv_t_hat_diff_s"] < 0.01

    up = json.loads(R_UP_V3.read_text(encoding="utf-8"))
    assert up["schema"] == "fixation_unified_parity_v3"
    assert up["empirical_omission_data_accessed"] is False
    assert up["use_is_stim_flag"] is False
    assert up["tasks"]["GLO_7area"]["v1_S_minus_M_hz_mean"] > 0.5
    assert up["tasks"]["GLO_7area"]["pfc_GO_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["global_repeat_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["novel_identity_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["DMS"]["clean_acc_mean"] > 0.90
    assert up["tasks"]["DMS"]["clean_auc_mean"] > 0.98
    assert up["tasks"]["OGLO_7area_SOA1200"]["selectivity_mean"] > 0.4
    assert up["tasks"]["OGLO_7area_SOA1200"]["pfc_o_temp_delay_hz_mean"] > 1.0
