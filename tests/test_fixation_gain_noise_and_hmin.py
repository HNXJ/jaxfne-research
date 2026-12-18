"""Tests for gain-noise discriminating experiment and h_min vs B_pred out-of-sample audit."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GN_JSON = ROOT / "results/fixation_boat/stage1_gain_noise_mechanism_2025.json"
HB_JSON = ROOT / "results/fixation_boat/stage1_hmin_vs_bpred_and_normalizers_2025.json"
FIG_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_gain_noise_and_hmin.png"


def test_gain_noise_and_hmin_audit() -> None:
    assert GN_JSON.exists()
    assert HB_JSON.exists()
    assert FIG_PNG.exists()

    gn = json.loads(GN_JSON.read_text(encoding="utf-8"))
    hb = json.loads(HB_JSON.read_text(encoding="utf-8"))

    for obj in (gn, hb):
        assert obj["seed_used"] == 2025
        assert obj["held_out_seed_2026_touched"] is False
        assert obj["k_v_autonomous_learning_and_eval"] == 0.0

    assert gn["jit_equivalence_check"]["max_spike_diff"] == 0
    conds = gn["conditions"]
    assert abs(conds["C1_frozen_L2_1p0x_native"]["sustained_fixation_rate"] - 0.35) < 1e-9
    assert abs(conds["C5_native_spiking_gain_2p0x"]["sustained_fixation_rate"] - 0.70) < 1e-9
    assert conds["C5_native_spiking_gain_2p0x"]["tag"] == "POSITIVE_CONTROL_NOT_AUTONOMOUS_LEARNING"
    assert conds["C5_native_spiking_gain_2p0x"]["vs_C1"]["p_mcnemar_exact"] < 0.05
    assert conds["C6_det_1p0x_reconstructed_colored_noise"]["sustained_fixation_rate"] == 1.0
    assert gn["gain_noise_scaling_law"]["fitted_exponent_gamma"] < 0.25

    # h_min vs B_pred LOAO-AUC
    loao = hb["leave_one_arm_out_roc_auc"]
    assert loao["h_min"]["clip0_bin"]["pooled_loao_auc"] > loao["B_pred_min"]["clip0_bin"]["pooled_loao_auc"]
    assert loao["B_pred3_min"]["next_instab_bin"]["pooled_loao_auc"] > loao["h_min"]["next_instab_bin"]["pooled_loao_auc"]
    assert hb["prospective_three_part_learning_rule"]["status"] == "PROSPECTIVE_UNEXECUTED"
    assert hb["prospective_three_part_learning_rule"]["held_out_seed_2026_locked"] is True
