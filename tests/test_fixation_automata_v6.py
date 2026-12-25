"""Unit and receipt tests for Fixation Automata Round 6 (DMS v6, Unified Parity v5)."""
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
R_DM_V6 = ROOT / "results" / "fixation_dms" / "fixation_dms_v6.json"
R_UP_V5 = ROOT / "results" / "fixation_boat" / "fixation_unified_parity_v5.json"
LEAN_V6 = ROOT / "formal" / "fixation_glo_lean" / "FixationGloLean" / "FixationV6Theorems.lean"


def test_round6_flag_default_false_and_lean_file() -> None:
    cfg = Hierarchy7Config(n_feat=2)
    assert cfg.use_subcritical_gate_v6 is False
    assert cfg.use_is_stim_flag is False

    stim = np.zeros((1, 80, 2), dtype=np.float32)
    stim[0, 10:30, 0] = 1.0
    r1 = simulate_7area_trial_batch([OGLO_7AREA_DEV_8[0]], stim, cfg)
    r2 = simulate_7area_trial_batch(
        [OGLO_7AREA_DEV_8[0]],
        stim,
        cfg,
        use_subcritical_gate_v6=False,
    )
    assert np.array_equal(r1["r_e"], r2["r_e"])
    assert np.array_equal(r1["r_e_feat"], r2["r_e_feat"])

    assert LEAN_V6.exists()
    txt = LEAN_V6.read_text(encoding="utf-8")
    assert "sorry" not in txt.split("-/")[-1]
    assert "theorem subcritical_gate_beats_distractor_threshold" in txt
    assert "theorem lower_deadzone_strictly_strengthens_subcritical_gate" in txt


def test_round6_receipts_invariants() -> None:
    if not (R_DM_V6.exists() and R_UP_V5.exists()):
        pytest.skip("Round 6 receipts not yet generated")

    dm = json.loads(R_DM_V6.read_text(encoding="utf-8"))
    assert dm["schema"] == "fixation_dms_v6"
    assert dm["empirical_omission_data_accessed"] is False
    assert dm["use_is_stim_flag"] is False
    assert dm["all_m4_positive_and_holm_lt_0p05"] is True
    assert dm["arms"]["DMS6_A0_NoNMDA_Clean"]["delay_decode_acc_mean"] < 0.40
    assert dm["arms"]["DMS6_A1_DynGate_Clean"]["delay_decode_acc_mean"] == 1.0
    assert dm["arms"]["DMS6_A2_DynGate_Dist_DA0p0"]["delay_decode_acc_mean"] == 0.0
    assert dm["arms"]["DMS6_A3_DynGate_Dist_DA0p5"]["delay_decode_acc_mean"] == 1.0
    assert dm["arms"]["DMS6_A3_DynGate_Dist_DA0p5"]["roc_auc_mean"] == 1.0
    assert dm["arms"]["DMS6_A4_DynGate_Dist_DA1p5"]["delay_decode_acc_mean"] == 0.0
    assert dm["arms"]["DMS6_A6_Aug2x_Dist_DA0p5"]["delay_decode_acc_mean"] == 1.0
    assert dm["secondary"]["aug2x_acc_diff"] == 0.0

    up = json.loads(R_UP_V5.read_text(encoding="utf-8"))
    assert up["schema"] == "fixation_unified_parity_v5"
    assert up["empirical_omission_data_accessed"] is False
    assert up["use_is_stim_flag"] is False
    assert up["tasks"]["GLO_7area"]["v1_S_minus_M_hz_mean"] > 0.5
    assert up["tasks"]["GLO_7area"]["pfc_GO_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["global_repeat_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["novel_identity_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["DMS"]["clean_acc_mean"] == 1.0
    assert up["tasks"]["DMS"]["clean_auc_mean"] == 1.0
    assert up["tasks"]["DMS"]["distractor_da0p5_acc_mean"] == 1.0
    assert up["tasks"]["DMS"]["distractor_da0p5_auc_mean"] == 1.0
    assert up["tasks"]["OGLO_7area_SOA1200"]["selectivity_mean"] > 0.4
    assert up["tasks"]["OGLO_7area_SOA1200"]["pfc_o_temp_delay_hz_mean"] > 1.0
    assert up["tasks"]["OGLO_7area_SOA1200"]["pfc_o_ident_hz_mean"] > 2.0
