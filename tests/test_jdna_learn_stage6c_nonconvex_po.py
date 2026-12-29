"""Unit & receipt tests for Stage 6C non-convex & partially-observable causal assay."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from jomission.jdna_learn.rung1_benchmark import DEV_SEEDS_8
from jomission.jdna_learn.stage6c_nonconvex_po_assay import (
    ALL_ARMS_6C,
    CAL_SEEDS_4,
    REGIMES_6C,
    Stage6CConfig,
    _prep_6c,
    _roll_6c,
    analytical_stage6c_ceilings,
    budget_6c,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_SEEDS_LOCKED = tuple(range(12027, 12035))


def test_stage6c_ceilings_causality_nulls_and_budgets() -> None:
    assert not (set(CAL_SEEDS_4) & set(DEV_SEEDS_8))
    assert not (set(CAL_SEEDS_4) & set(CONF_SEEDS_LOCKED))
    assert not (set(DEV_SEEDS_8) & set(CONF_SEEDS_LOCKED))

    c = analytical_stage6c_ceilings(vocab_size=4, p_dom=0.85)
    assert math.isclose(c["acc_bayes"], 0.85, rel_tol=1e-12)
    assert math.isclose(c["acc_chance"], 0.25, rel_tol=1e-12)
    assert math.isclose(c["acc_memoryless_lag"], 0.45, rel_tol=1e-12)
    assert c["nll_bayes"] < c["nll_memoryless_lag"] < c["nll_chance"]

    b = budget_6c()
    assert b["JDNA_rec_dfa"]["active_plastic_params"] == b["B_online_rnn_bp"]["active_plastic_params"] == 396
    assert b["JDNA_no_rec"]["active_plastic_params"] == b["B_online_mlp_bp"]["active_plastic_params"] == 252

    cfg = Stage6CConfig(stream_len=260, shift_step=60)
    pk = _prep_6c(12018, "N3_spatiotemporal_xor", cfg)

    rn = _roll_6c("N_alpha0_null", pk, 12018, cfg)
    assert rn["max_abs_vs_host"] == 0.0

    rj = _roll_6c("JDNA_rec_dfa", pk, 12018, cfg, eta=0.2)
    rr = _roll_6c("N_rand_norm_matched", pk, 12018, cfg, jdna_delta_norms=rj["delta_norms"])
    assert rr["rand_norm_err"] < 1e-12

    pk_mut = dict(pk)
    st_mut = dict(pk["stream"])
    y_mut = pk["stream"]["y_ev"].copy()
    y_mut[120:] = (y_mut[120:] + 1) % cfg.vocab_size
    st_mut["y_ev"] = y_mut
    pk_mut["stream"] = st_mut
    for arm in ("B_online_rnn_bp", "JDNA_rec_dfa"):
        r1 = _roll_6c(arm, pk, 12018, cfg, eta=0.2)
        r2 = _roll_6c(arm, pk_mut, 12018, cfg, eta=0.2)
        assert float(np.max(np.abs(r1["nll"][:120] - r2["nll"][:120]))) == 0.0


def test_stage6c_receipt_schema() -> None:
    p = REPO_ROOT / "results" / "jdna_learn_stage6c_nonconvex_po_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.stage6c_nonconvex_po.v1"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    for reg in REGIMES_6C:
        assert set(d["summary"][reg].keys()) == set(ALL_ARMS_6C)
        assert d["summary"][reg]["N_alpha0_null"]["max_abs_vs_host"] == 0.0
        assert d["summary"][reg]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12
        for arm in ALL_ARMS_6C:
            assert d["summary"][reg][arm]["has_nan_inf"] == 0.0
