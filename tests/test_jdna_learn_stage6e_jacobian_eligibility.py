"""Unit, numerical gradient verification (F1), and receipt tests for Stage 6E."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.jdna_learn.rung1_benchmark import DEV_SEEDS_8
from jomission.jdna_learn.stage6e_jacobian_eligibility import (
    ALL_ARMS_6E,
    CAL_SEEDS_4,
    R4_BUDGET_CAP_FLOATS,
    REGIMES_6E,
    Stage6EConfig,
    _ci_neg,
    _ci_pos,
    _prep_6e,
    _roll_6e,
    budget_6e,
    verify_stage6e_gradients,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_SEEDS_LOCKED = tuple(range(12027, 12035))


def test_stage6e_f1_gradients_and_identities() -> None:
    gv = verify_stage6e_gradients(seed=12018, seq_len=10, eps=1e-6)
    assert gv["all_passed"] is True, gv["checks"]
    assert gv["rtrl_vs_fd"]["max_abs_err"] < 1e-7
    assert gv["rtrl_vs_fd"]["max_rel_err"] < 1e-6
    assert gv["diag_wrec_diagjac_vs_rtrl"]["max_abs_err"] < 1e-12
    assert gv["diag_wrec_diagjac_vs_fd"]["max_abs_err"] < 1e-7
    assert gv["bptt1_vs_trunc1_rtrl"]["max_abs_err"] < 1e-12
    assert gv["diag_zero_reduction_max_abs_err"] == 0.0


def test_stage6e_seeds_budgets_nulls_and_causality() -> None:
    assert _ci_neg({"mean": -1.0, "ci95": [-2.0, -0.5]}) is True
    assert _ci_neg({"mean": -0.1, "ci95": [-0.5, 0.2]}) is False
    assert _ci_pos({"mean": 1.0, "ci95": [0.5, 2.0]}) is True
    assert _ci_pos({"mean": 0.1, "ci95": [-0.2, 0.5]}) is False

    assert not (set(CAL_SEEDS_4) & set(DEV_SEEDS_8))
    assert not (set(CAL_SEEDS_4) & set(CONF_SEEDS_LOCKED))
    assert not (set(DEV_SEEDS_8) & set(CONF_SEEDS_LOCKED))

    b12 = budget_6e(hidden_dim=12)
    for a in ("RTRL_Exact", "RTRL_DFA", "DiagJac_Sym", "DiagJac_DFA", "CA_DFA_Imm", "B_online_rnn_bptt1"):
        assert b12[a]["active_plastic_params"] == 396
    assert b12["DiagJac_DFA"]["extra_state_floats"] == 348
    assert b12["B_lag_buffer_k2"]["total_state_floats"] == 224
    assert b12["B_lag_buffer_k6"]["total_state_floats"] == 544

    b4 = budget_6e(hidden_dim=4)
    assert b4["DiagJac_DFA"]["total_state_floats"] == 184 <= R4_BUDGET_CAP_FLOATS
    assert b4["DiagJac_DFA"]["over_budget_for_r4"] is False
    assert b4["B_lag_buffer_k2"]["total_state_floats"] == 224 <= R4_BUDGET_CAP_FLOATS
    assert b4["RTRL_Exact"]["over_budget_for_r4"] is True
    assert b4["RTRL_DFA"]["over_budget_for_r4"] is True
    assert b4["B_lag_buffer_k6"]["over_budget_for_r4"] is True

    cfg = Stage6EConfig(stream_len=240, shift_step=60)
    pk = _prep_6e(12018, "R3_distractor_latch", cfg, hidden_dim=12)

    # Exact d_t = 0 reduction
    r_imm = _roll_6e("CA_DFA_Imm", pk, 12018, cfg, eta=0.10)
    r_d0 = _roll_6e("DiagJac_DFA", pk, 12018, cfg, eta=0.10, diag_override=0.0)
    assert float(np.max(np.abs(r_imm["nll"] - r_d0["nll"]))) == 0.0

    # Exact alpha=0 identity and norm-matched random null
    r_z = _roll_6e("N_alpha0_null", pk, 12018, cfg)
    assert r_z["max_abs_vs_host"] == 0.0
    r_dj = _roll_6e("DiagJac_DFA", pk, 12018, cfg, eta=0.10)
    r_rn = _roll_6e("N_rand_norm_matched", pk, 12018, cfg, jdna_delta_norms=r_dj["delta_norms"])
    assert r_rn["rand_norm_err"] < 1e-12

    # Strict causality: mutating y_ev[120:] produces 0.0 change on nll[:120]
    pk_mut = dict(pk)
    st_mut = dict(pk["stream"])
    y_mut = pk["stream"]["y_ev"].copy()
    y_mut[120:] = (y_mut[120:] + 1) % cfg.vocab_size
    st_mut["y_ev"] = y_mut
    pk_mut["stream"] = st_mut
    for arm in ("RTRL_Exact", "DiagJac_DFA", "B_lag_buffer_k6"):
        r1 = _roll_6e(arm, pk, 12018, cfg, eta=0.10)
        r2 = _roll_6e(arm, pk_mut, 12018, cfg, eta=0.10)
        assert float(np.max(np.abs(r1["nll"][:120] - r2["nll"][:120]))) == 0.0


def test_stage6e_receipt_schema() -> None:
    p = REPO_ROOT / "results" / "jdna_learn_stage6e_jacobian_eligibility_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.stage6e_jacobian_eligibility.v1"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    assert d["gradient_verification"]["all_passed"] is True
    for reg in REGIMES_6E:
        assert set(d["summary"][reg].keys()) == set(ALL_ARMS_6E)
        assert d["summary"][reg]["N_alpha0_null"]["max_abs_vs_host"] == 0.0
        assert d["summary"][reg]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12
        for arm in ALL_ARMS_6E:
            assert d["summary"][reg][arm]["has_nan_inf"] == 0.0
