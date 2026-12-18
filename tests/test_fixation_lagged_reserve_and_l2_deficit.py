"""Tests for lagged boundary reserve B_pred, L2@ep100 competence deficit, and L0/L1 raw-variance audit."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAG_JSON = ROOT / "results/fixation_boat/stage1_lagged_reserve_audit_2025.json"
DEF_JSON = ROOT / "results/fixation_boat/stage1_l2_deficit_and_raw_variance_2025.json"
FIG_PNG = ROOT / "paper/_archive/jomission_fixation_v1/figures/fig_fixation_v1_l2_deficit_and_rawvar.png"


def test_lagged_reserve_audit_and_l2_deficit() -> None:
    assert LAG_JSON.exists()
    assert DEF_JSON.exists()
    assert FIG_PNG.exists()

    lag = json.loads(LAG_JSON.read_text(encoding="utf-8"))
    d = json.loads(DEF_JSON.read_text(encoding="utf-8"))

    # Provenance & lock invariants
    assert lag["seed_used"] == 2025
    assert lag["held_out_seed_2026_touched"] is False
    assert lag["k_v_autonomous_learning_and_eval"] == 0.0
    assert d["seed_used"] == 2025
    assert d["held_out_seed_2026_touched"] is False
    assert d["k_v_autonomous_learning_and_eval"] == 0.0
    assert d["jit_equivalence_check"]["max_spike_diff"] == 0

    # Exact replay parity across all 5 arms
    for arm, err in d["parity_max_abs_diff_by_arm"].items():
        assert err <= 1e-9, f"{arm} parity error {err}"

    # Lagged reserve schema & block-permutation p-values
    assert lag["n_pooled_episodes_lagged"] == 595
    pc = lag["predictor_comparisons"]
    for pkey in ("B_contemp_min", "B_pred_min", "B_pred3_min", "h_min"):
        pooled = pc[pkey]["pooled"]
        assert pooled["clip0"]["p_block_perm"] < 0.05
        assert pooled["next_instability"]["p_block_perm"] < 0.05
        assert len(pc[pkey]["per_arm"]) == 5

    # L2@ep100 4-regime evaluation & counterfactuals
    regs = d["part_a_l2_ep100_deficit"]["regimes"]
    assert abs(regs["spiking_actual"]["sustained_fixation_rate"] - 0.35) < 1e-9
    assert regs["linear_ode"]["sustained_fixation_rate"] == 1.0
    assert regs["nonlinear_det_ode"]["sustained_fixation_rate"] == 1.0
    assert regs["cf_gain_2p0x"]["sustained_fixation_rate"] >= 0.50

    # Matched-trajectory counterfactual exact invariance
    mcf = d["part_b_l0_vs_l1_raw_variance"]["matched_trajectory_counterfactual"]
    assert mcf["max_abs_diff_L0_traj"] < 1e-12
    assert mcf["max_abs_diff_L1_traj"] < 1e-12
    assert mcf["direct_operator_variance_ratio_diff"] == 0.0
    assert d["part_c_prospective_intervention_synthesis"]["status"] == "PROSPECTIVE_UNEXECUTED"
    assert d["part_c_prospective_intervention_synthesis"]["held_out_seed_2026_locked"] is True
