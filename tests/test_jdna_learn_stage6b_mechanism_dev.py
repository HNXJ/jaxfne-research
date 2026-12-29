"""Unit & receipt tests for Stage 6B fair-comparator synthetic mechanism development."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from jomission.jdna_learn.causal_shift_bench import REGIMES
from jomission.jdna_learn.rung1_benchmark import DEV_SEEDS_8
from jomission.jdna_learn.stage6b_mechanism_dev import (
    ALL_EVAL_ARMS,
    CAL_SEEDS_4,
    Stage6BConfig,
    _prep_seed_regime,
    _roll_arm_6b,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF_SEEDS_LOCKED = tuple(range(12027, 12035))


def test_stage6b_disjoint_seeds_distinct_static_lora_and_causality() -> None:
    assert not (set(CAL_SEEDS_4) & set(DEV_SEEDS_8))
    assert not (set(CAL_SEEDS_4) & set(CONF_SEEDS_LOCKED))
    assert not (set(DEV_SEEDS_8) & set(CONF_SEEDS_LOCKED))

    cfg = Stage6BConfig()
    p1 = _prep_seed_regime(12018, "S1_transition_shift", cfg)
    assert float(np.max(np.abs(p1["w_static_lora"] - p1["w_probe"]))) > 1e-3

    # Exact alpha=0 identity
    rn = _roll_arm_6b(
        "N_alpha0_null", p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
        p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg,
    )
    assert rn["max_abs_vs_host"] == 0.0

    # Exact norm match on N_rand_norm_matched
    rj = _roll_arm_6b(
        "JDNA_F1_P1", p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
        p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg, eta=0.35,
    )
    rr = _roll_arm_6b(
        "N_rand_norm_matched", p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
        p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg, jdna_delta_norms=rj["delta_norms"],
    )
    assert rr["rand_norm_err"] < 1e-12

    # Strict causality: perturbing y[200:] produces 0.0 change on steps 0..199
    mut_stream = dict(p1["stream"])
    y_mut = p1["stream"]["y_ev"].copy()
    y_mut[200:] = (y_mut[200:] + 3) % cfg.vocab_size
    mut_stream["y_ev"] = y_mut
    for arm in ("B_online_linear_256", "B_online_lora", "JDNA_F1_P1"):
        r_a = _roll_arm_6b(
            arm, p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
            p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg, eta=0.35,
        )
        r_b = _roll_arm_6b(
            arm, mut_stream, p1["w0"], p1["w_static_lora"], p1["w_probe"],
            p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg, eta=0.35,
        )
        assert float(np.max(np.abs(r_a["nll"][:200] - r_b["nll"][:200]))) == 0.0

    # Per-seed randomized a_lora check (different seeds yield different LoRA trajectories)
    rl1 = _roll_arm_6b(
        "B_online_lora", p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
        p1["p_in"], p1["b_dfa"], p1["r_rand"], 12018, cfg, eta=0.35,
    )
    rl2 = _roll_arm_6b(
        "B_online_lora", p1["stream"], p1["w0"], p1["w_static_lora"], p1["w_probe"],
        p1["p_in"], p1["b_dfa"], p1["r_rand"], 12019, cfg, eta=0.35,
    )
    assert float(np.max(np.abs(rl1["nll"] - rl2["nll"]))) > 1e-3


def test_stage6b_receipt_schema_and_c1_gate() -> None:
    p = REPO_ROOT / "results" / "jdna_learn_stage6b_mechanism_dev_v1.json"
    if not p.exists():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["schema"] == "jomission.jdna_learn.stage6b_mechanism_dev.v1"
    assert d["seal_test_accessed"] is False
    assert d["conf_seeds_accessed"] is False
    assert d["empirical_omission_data_accessed"] is False
    assert d["static_lora_vs_probe_max_diff"] > 1e-3
    # Record exact frozen outcome honestly (no post-hoc threshold lowering):
    # A1-A3 and A5-A7 pass; A4_online_solvable is False solely because calibrated
    # B_online_lora (eta*=0.35) reached S2 post_acc=0.4776 < 0.50 (B_online_linear_256 reached 0.5133).
    ac = d["criteria"]["assay_checks"]
    for k in (
        "A1_stationary_ceiling",
        "A2_shift_headroom",
        "A3_static_fails_shift",
        "A5_rand_null_nonbeneficial",
        "A6_exact_alpha0_identity",
        "A7_stability_no_nan",
    ):
        assert ac[k] is True
    assert ac["A4_online_solvable"] is False
    cr = d["criteria"]["criteria"]
    assert cr["C1_assay_and_nulls"] is False
    assert cr["C2_s2_rule_switch_repaired"] is True
    assert cr["C3_no_s0_s1_s3_regression"] is False
    assert cr["C4_wslow_pareto_benefit"] is False
    assert cr["C5_downstream_promotion_gate"] is False
    for reg in REGIMES:
        assert set(d["summary"][reg].keys()) == set(ALL_EVAL_ARMS)
        assert d["summary"][reg]["N_alpha0_null"]["max_abs_vs_host"] == 0.0
        assert d["summary"][reg]["N_rand_norm_matched"]["rand_norm_err"] < 1e-12
        for arm in ALL_EVAL_ARMS:
            assert d["summary"][reg][arm]["has_nan_inf"] == 0.0
