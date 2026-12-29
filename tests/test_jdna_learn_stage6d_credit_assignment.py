"""Unit & receipt tests for Stage 6D recurrent credit assignment & XOR ladder."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.jdna_learn.rung1_benchmark import DEV_SEEDS_8
from jomission.jdna_learn.stage6d_credit_assignment import (
    ALL_ARMS_6D,
    CAL_SEEDS_4,
    REGIMES_6D,
    Stage6DConfig,
    _prep_6d,
    _roll_6d,
    budget_6d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_SEEDS_LOCKED = tuple(range(12027, 12035))


def test_stage6d_beta0_equiv_causality_nulls_and_budgets() -> None:
    assert not (set(CAL_SEEDS_4) & set(DEV_SEEDS_8))
    assert not (set(CAL_SEEDS_4) & set(CONF_SEEDS_LOCKED))
    assert not (set(DEV_SEEDS_8) & set(CONF_SEEDS_LOCKED))

    b = budget_6d()
    for a in ("CA_Sym_Imm", "CA_Sym_Elig", "CA_DFA_Imm", "CA_DFA_Elig", "B_online_rnn_bptt1"):
        assert b[a]["active_plastic_params"] == 396
    assert b["CA_DFA_Elig"]["extra_state_floats"] == 348
    assert b["B_lag_buffer_k2"]["active_plastic_params"] == 192

    cfg = Stage6DConfig(stream_len=260, shift_step=60)
    pk = _prep_6d(12018, "N2_lag2", cfg)

    # Exact beta=0 equivalence: CA_DFA_Imm == CA_DFA_Elig(beta_override=0.0)
    r_imm = _roll_6d("CA_DFA_Imm", pk, 12018, cfg, eta=0.2)
    r_b0 = _roll_6d("CA_DFA_Elig", pk, 12018, cfg, eta=0.2, beta_override=0.0)
    assert float(np.max(np.abs(r_imm["nll"] - r_b0["nll"]))) == 0.0

    # Exact alpha=0 identity & exact norm matching
    r_z = _roll_6d("N_alpha0_null", pk, 12018, cfg)
    assert r_z["max_abs_vs_host"] == 0.0
    r_el = _roll_6d("CA_DFA_Elig", pk, 12018, cfg, eta=0.2)
    r_rn = _roll_6d("N_rand_norm_matched", pk, 12018, cfg, jdna_delta_norms=r_el["delta_norms"])
    assert r_rn["rand_norm_err"] < 1e-12

    # Strict causality
    pk_mut = dict(pk)
    st_mut = dict(pk["stream"])
    y_mut = pk["stream"]["y_ev"].copy()
    y_mut[120:] = (y_mut[120:] + 1) % cfg.vocab_size
    st_mut["y_ev"] = y_mut
    pk_mut["stream"] = st_mut
    for arm in ("CA_DFA_Elig", "CA_Sym_Elig", "B_lag_buffer_k2"):
        r1 = _roll_6d(arm, pk, 12018, cfg, eta=0.2)
        r2 = _roll_6d(arm, pk_mut, 12018, cfg, eta=0.2)
        assert float(np.max(np.abs(r1["nll"][:120] - r2["nll"][:120]))) == 0.0


def test_stage6d_receipt_schema() -> None:
    p = REPO_ROOT / "results" / "jdna_learn_stage6d_credit_assignment_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.stage6d_credit_assignment.v1"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    for reg in REGIMES_6D:
        assert set(d["summary"][reg].keys()) == set(ALL_ARMS_6D)
        assert d["summary"][reg]["N_alpha0_null"]["max_abs_vs_host"] == 0.0
        assert d["summary"][reg]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12
        for arm in ALL_ARMS_6D:
            assert d["summary"][reg][arm]["has_nan_inf"] == 0.0
