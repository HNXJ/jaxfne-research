"""Unit & receipt tests for Stage 6A minimal shared causal JDNA benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from jomission.jdna_learn.causal_shift_bench import (
    REGIMES,
    SIX_ARMS,
    BenchConfig,
    _build_jdna_projection,
    _fit_multinomial_l2,
    _roll_arm,
    analytical_bayes_bounds,
    analytical_plasticity_stability_tradeoff,
    generate_stream,
    parameter_and_compute_budget,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_analytical_bayes_bounds_and_tradeoff() -> None:
    b = analytical_bayes_bounds(vocab_size=8, p_dom=0.85)
    assert math.isclose(b["acc_bayes"], 0.85, rel_tol=1e-12)
    assert math.isclose(b["acc_static_disjoint"], 0.15 / 7.0, rel_tol=1e-12)
    assert b["nll_static_disjoint"] > b["nll_bayes"] + 2.5

    tr = analytical_plasticity_stability_tradeoff(0.35, 0.04, 0.015, 160)
    assert tr["spectral_radius"] < 1.0
    assert math.isclose(tr["non_returning_anchor_drag"], 0.04 / 0.39, rel_tol=1e-12)
    assert tr["two_timescale_ws_remaining"] > tr["single_timescale_remaining"]
    assert math.isfinite(tr["var_noise_two_fast"])


def test_exact_nulls_causality_and_budgets() -> None:
    cfg = BenchConfig()
    budgets = parameter_and_compute_budget(cfg)
    assert set(budgets.keys()) == set(SIX_ARMS)
    assert budgets["JDNA_online_plasticity_fb"]["active_plastic_params"] <= budgets["B_online_lora"]["active_plastic_params"]

    stream = generate_stream(12018, "S1_transition_shift", cfg)
    w0 = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=0.5)
    w_probe = _fit_multinomial_l2(stream["h_cal"], stream["y_cal"], cfg.vocab_size, l2=0.5) - w0
    p_in = _build_jdna_projection(12018, cfg)
    r_rand = np.random.default_rng(12018 + 991).normal(0.0, 1.0, size=(cfg.vocab_size, cfg.d_model))

    # Exact algebraic alpha=0 identity
    r_null = _roll_arm("N_alpha0_null", stream, w0, w_probe, w_probe, p_in, r_rand, cfg)
    assert r_null["max_abs_vs_host"] == 0.0
    assert r_null["max_delta_norm"] == 0.0

    # Exact step-for-step Frobenius/L2 norm match on N_rand_norm_matched
    r_jdna = _roll_arm("JDNA_online_plasticity_fb", stream, w0, w_probe, w_probe, p_in, r_rand, cfg)
    r_rand_res = _roll_arm(
        "N_rand_norm_matched", stream, w0, w_probe, w_probe, p_in, r_rand, cfg,
        jdna_delta_norms=r_jdna["delta_norms"],
    )
    assert r_rand_res["rand_norm_err"] < 1e-12

    # Strict causality: perturbing future target y[t'] (t' >= 200) must have 0.0 effect on steps 0..199
    stream_mut = dict(stream)
    y_mut = stream["y_ev"].copy()
    y_mut[200:] = (y_mut[200:] + 3) % cfg.vocab_size
    stream_mut["y_ev"] = y_mut
    for arm in ("JDNA_online_plasticity_fb", "B_online_lora"):
        r1 = _roll_arm(arm, stream, w0, w_probe, w_probe, p_in, r_rand, cfg)
        r2 = _roll_arm(arm, stream_mut, w0, w_probe, w_probe, p_in, r_rand, cfg)
        assert float(np.max(np.abs(r1["nll"][:200] - r2["nll"][:200]))) == 0.0


def test_stage6a_receipt_schema_and_assay_gates() -> None:
    p = REPO_ROOT / "results" / "jdna_learn_stage6a_causal_shift_assay_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.stage6a_causal_shift_assay.v1"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    assert d["assay_sensitivity"]["all_passed"] is True
    for reg in REGIMES:
        assert set(d["summary"][reg].keys()) == set(SIX_ARMS)
        assert d["summary"][reg]["N_alpha0_null"]["max_abs_vs_host"] == 0.0
        assert d["summary"][reg]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12
        for arm in SIX_ARMS:
            assert d["summary"][reg][arm]["has_nan_inf"] == 0.0
