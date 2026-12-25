"""Unit and receipt tests for Fixation Automata Round 5 (DMS v5, OGLO 6f, Parity v4)."""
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
R_DM_V5 = ROOT / "results" / "fixation_dms" / "fixation_dms_v5.json"
R_OG_6F = ROOT / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6f_v1.json"
R_UP_V4 = ROOT / "results" / "fixation_boat" / "fixation_unified_parity_v4.json"
LEAN_V5 = ROOT / "formal" / "fixation_glo_lean" / "FixationGloLean" / "FixationV5Theorems.lean"


def test_round5_flag_default_false_and_lean_file() -> None:
    cfg = Hierarchy7Config(n_feat=2)
    assert cfg.use_subcritical_wm_v5 is False
    assert cfg.use_is_stim_flag is False

    stim = np.zeros((1, 80, 2), dtype=np.float32)
    stim[0, 10:30, 0] = 1.0
    r1 = simulate_7area_trial_batch([OGLO_7AREA_DEV_8[0]], stim, cfg)
    r2 = simulate_7area_trial_batch(
        [OGLO_7AREA_DEV_8[0]],
        stim,
        cfg,
        use_subcritical_wm_v5=False,
    )
    assert np.array_equal(r1["r_e"], r2["r_e"])
    assert np.array_equal(r1["r_e_feat"], r2["r_e_feat"])

    assert LEAN_V5.exists()
    txt = LEAN_V5.read_text(encoding="utf-8")
    assert "sorry" not in txt.split("-/")[-1]
    assert "theorem subcritical_wm_prevents_attractor_lockin" in txt
    assert "theorem d1_d2_inverted_u_distractor_gate" in txt
    assert "theorem upstream_and_wm_omission_cancel_preserves_identity" in txt


def test_round5_receipts_invariants() -> None:
    if not (R_DM_V5.exists() and R_OG_6F.exists() and R_UP_V4.exists()):
        pytest.skip("Round 5 receipts not yet generated")

    dm = json.loads(R_DM_V5.read_text(encoding="utf-8"))
    assert dm["schema"] == "fixation_dms_v5"
    assert dm["empirical_omission_data_accessed"] is False
    assert dm["use_is_stim_flag"] is False
    assert dm["all_m4_positive_and_holm_lt_0p05"] is False
    assert dm["arms"]["DMS5_A0_NoNMDA_Clean"]["delay_decode_acc_mean"] < 0.40
    assert dm["arms"]["DMS5_A1_DynGate_Clean"]["delay_decode_acc_mean"] == 1.0
    assert dm["arms"]["DMS5_A1_DynGate_Clean"]["roc_auc_mean"] == 1.0
    assert dm["arms"]["DMS5_A3_DynGate_Dist_DA0p5"]["roc_auc_mean"] > 0.70
    assert dm["secondary"]["aug2x_acc_diff"] == 0.0

    og = json.loads(R_OG_6F.read_text(encoding="utf-8"))
    assert og["schema"] == "fixation_oglo_7area_stage6f_v1"
    assert og["empirical_omission_data_accessed"] is False
    assert og["use_is_stim_flag"] is False
    assert og["all_m4_positive_and_holm_lt_0p05"] is True
    assert og["arms"]["A7_S6F_A2_SOA1000"]["pfc_o_ident_hz_mean"] > 2.0
    assert og["arms"]["A7_S6F_A3_SOA1200"]["pfc_o_ident_hz_mean"] > 2.0
    assert og["arms"]["A7_S6F_A4_SOA1500"]["pfc_o_ident_hz_mean"] > 2.0
    assert og["aug2x_t_hat_diff_s"] == 0.0
    assert og["dt_conv_t_hat_diff_s"] < 0.01

    up = json.loads(R_UP_V4.read_text(encoding="utf-8"))
    assert up["schema"] == "fixation_unified_parity_v4"
    assert up["empirical_omission_data_accessed"] is False
    assert up["use_is_stim_flag"] is False
    assert up["tasks"]["GLO_7area"]["v1_S_minus_M_hz_mean"] > 0.5
    assert up["tasks"]["GLO_7area"]["pfc_GO_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["global_repeat_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["novel_identity_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["DMS"]["clean_acc_mean"] == 1.0
    assert up["tasks"]["DMS"]["clean_auc_mean"] == 1.0
    assert up["tasks"]["OGLO_7area_SOA1200"]["selectivity_mean"] > 0.4
    assert up["tasks"]["OGLO_7area_SOA1200"]["pfc_o_temp_delay_hz_mean"] > 1.0
    assert up["tasks"]["OGLO_7area_SOA1200"]["pfc_o_ident_hz_mean"] > 2.0
