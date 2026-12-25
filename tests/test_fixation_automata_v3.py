"""Unit and receipt tests for Fixation Automata Round 3 (FourGLO v3, DMS v3, OGLO 6d, Parity v2)."""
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
R_4G_V3 = ROOT / "results" / "fixation_fourglo" / "fixation_fourglo_v3.json"
R_DM_V3 = ROOT / "results" / "fixation_dms" / "fixation_dms_v3.json"
R_OG_6D = ROOT / "results" / "fixation_oglo" / "fixation_oglo_7area_stage6d_v1.json"
R_UP_V2 = ROOT / "results" / "fixation_boat" / "fixation_unified_parity_v2.json"
LEAN_V3 = ROOT / "formal" / "fixation_glo_lean" / "FixationGloLean" / "FixationV3Theorems.lean"


def test_round3_flags_default_false_and_lean_file() -> None:
    cfg = Hierarchy7Config(n_feat=2)
    assert cfg.use_dual_pathway_pe is False
    assert cfg.use_dms_calibrated_gate is False
    assert cfg.use_omit_persev_cancel is False
    assert cfg.use_is_stim_flag is False

    stim = np.zeros((1, 80, 2), dtype=np.float32)
    stim[0, 10:30, 0] = 1.0
    r1 = simulate_7area_trial_batch([OGLO_7AREA_DEV_8[0]], stim, cfg)
    r2 = simulate_7area_trial_batch(
        [OGLO_7AREA_DEV_8[0]],
        stim,
        cfg,
        use_dual_pathway_pe=False,
        use_dms_calibrated_gate=False,
        use_omit_persev_cancel=False,
    )
    assert np.array_equal(r1["r_e"], r2["r_e"])
    assert np.array_equal(r1["r_e_feat"], r2["r_e_feat"])

    assert LEAN_V3.exists()
    txt = LEAN_V3.read_text(encoding="utf-8")
    assert "sorry" not in txt.split("-/")[-1]
    assert "theorem refractory_rep_reset_prevents_p1_contamination" in txt
    assert "theorem predictive_omission_cancels_perseveration" in txt


def test_round3_receipts_invariants() -> None:
    if not (R_4G_V3.exists() and R_DM_V3.exists() and R_OG_6D.exists() and R_UP_V2.exists()):
        pytest.skip("Round 3 receipts not yet generated")

    fg = json.loads(R_4G_V3.read_text(encoding="utf-8"))
    assert fg["schema"] == "fixation_fourglo_v3"
    assert fg["empirical_omission_data_accessed"] is False
    assert fg["use_is_stim_flag"] is False
    assert fg["all_m4_holm_lt_0p05"] is True
    assert fg["arms"]["FG3_A1_DualPath"]["effects_hz"]["global_repeat_GO_PFC"] > 1.0
    assert fg["arms"]["FG3_A1_DualPath"]["effects_hz"]["novel_identity_GO_PFC"] > 1.0
    assert fg["arms"]["FG3_A1_DualPath"]["effects_hz"]["pure_ssa_V1"] < -1.0

    dm = json.loads(R_DM_V3.read_text(encoding="utf-8"))
    assert dm["schema"] == "fixation_dms_v3"
    assert dm["empirical_omission_data_accessed"] is False
    assert dm["use_is_stim_flag"] is False
    assert dm["arms"]["DMS3_A0_NoNMDA_Clean"]["delay_decode_acc_mean"] < 0.40

    og = json.loads(R_OG_6D.read_text(encoding="utf-8"))
    assert og["schema"] == "fixation_oglo_7area_stage6d_v1"
    assert og["empirical_omission_data_accessed"] is False
    assert og["use_is_stim_flag"] is False
    assert og["all_m4_holm_lt_0p05"] is True
    assert og["arms"]["A7_S6D_A3_SOA1200"]["pfc_o_ident_hz_mean"] > 1.0
    assert og["aug2x_t_hat_diff_s"] == 0.0
    assert og["dt_conv_t_hat_diff_s"] < 0.01

    up = json.loads(R_UP_V2.read_text(encoding="utf-8"))
    assert up["schema"] == "fixation_unified_parity_v2"
    assert up["empirical_omission_data_accessed"] is False
    assert up["use_is_stim_flag"] is False
    assert up["tasks"]["GLO_7area"]["v1_S_minus_M_hz_mean"] > 0.5
    assert up["tasks"]["GLO_7area"]["pfc_GO_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["global_repeat_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["FourGLO"]["novel_identity_GO_PFC_hz_mean"] > 1.0
    assert up["tasks"]["OGLO_7area_SOA1200"]["selectivity_mean"] > 0.4
