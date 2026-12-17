"""Verification tests for AGSDR-W, AGSDR-X, and AGSDR-P4b continual learning benchmark."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np

from jomission.agsdr_theory import (
    AdaptiveRuleStats,
    NestedOptimizer,
    compute_activity_adaptive_alpha,
    compute_candidate_alpha,
    compute_weight_adaptive_alpha,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
P4B_JSON = ROOT / "results" / "agsdr" / "agsdr_p4b_continual_v1.json"
P4B_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p4b_continual.png"


def test_agsdr_w_and_x_bounds_and_supervised_equivalence() -> None:
    stats = AdaptiveRuleStats(ema_decay=0.9)
    rng = np.random.default_rng(42)
    st = stats.update(rng.normal(size=8), rng.normal(size=8))
    st = stats.update(rng.normal(size=8), rng.normal(size=8))

    a_b = compute_candidate_alpha("AGSDR-B", st)
    w = rng.normal(size=(4, 4))
    w_ref = np.ones((4, 4))

    # Bounds [0, 1] across weight norm and drift regimes
    a_w1 = compute_weight_adaptive_alpha(st, w, w_ref=w_ref, weight_scale=1.5)
    a_w2 = compute_weight_adaptive_alpha(st, w, w_ref=None, weight_scale=2.0)
    a_w0 = compute_weight_adaptive_alpha(st, w, w_ref=w_ref, weight_scale=0.0)
    assert 0.0 <= a_w1 <= 1.0
    assert 0.0 <= a_w2 <= 1.0
    assert math.isclose(a_w0, a_b, rel_tol=1e-12)

    # Bounds [0, 1] across activation variance and sparsity regimes
    a_x1 = compute_activity_adaptive_alpha(st, act_var=2.5, act_sparsity=0.4, target_var=1.0, activity_scale=0.8)
    a_x2 = compute_activity_adaptive_alpha(st, act_var=0.0, act_sparsity=1.0, target_var=0.5, activity_scale=1.0)
    a_x0 = compute_activity_adaptive_alpha(st, act_var=2.5, act_sparsity=0.4, activity_scale=0.0)
    assert 0.0 <= a_x1 <= 1.0
    assert 0.0 <= a_x2 <= 1.0
    assert math.isclose(a_x0, a_b, rel_tol=1e-12)

    # compute_candidate_alpha dispatch
    assert 0.0 <= compute_candidate_alpha("AGSDR-W", {**st, "weight_ratio": 0.3}) <= 1.0
    assert 0.0 <= compute_candidate_alpha("AGSDR-X", {**st, "activity_dev": 0.6}) <= 1.0

    # Bit-exact supervised equivalence at alpha = 1.0
    w_a = np.ones(8)
    w_b = w_a.copy()
    o_a = NestedOptimizer("adamw", (8,), lr=0.015, weight_decay=1e-4)
    o_b = NestedOptimizer("adamw", (8,), lr=0.015, weight_decay=1e-4)
    s = rng.normal(size=8)
    r = rng.normal(size=8)
    assert np.allclose(o_a.step(w_a, s, r, 1.0), o_b.step(w_b, s, np.zeros_like(r), 1.0), atol=0.0, rtol=0.0)


def test_agsdr_p4b_continual_receipt_and_figure() -> None:
    assert P4B_JSON.exists()
    assert P4B_FIG.exists() and P4B_FIG.stat().st_size > 20_000
    d = json.loads(P4B_JSON.read_text(encoding="utf-8"))
    assert d["schema_version"] == "agsdr.p4b_continual.v1"
    assert d["n_seeds"] == 5
    assert "label-free" in d["unsupervised_objective"]

    expected_methods = (
        "Supervised-AdamW",
        "Static-GSDR-0.50",
        "Practical-AGSDR-B",
        "AGSDR-W",
        "AGSDR-X",
    )
    methods = d["methods"]
    for m in expected_methods:
        assert m in methods
        row = methods[m]
        for key in (
            "acc_a_after_a_mean",
            "acc_a_retention_mean",
            "acc_b_acquisition_mean",
            "forgetting_mean",
            "avg_continual_acc_mean",
            "wall_s_mean",
        ):
            assert math.isfinite(row[key])
        assert row["wall_s_mean"] > 0.0
        assert 0.0 <= row["mean_alpha"] <= 1.0
        assert math.isclose(
            row["forgetting_mean"],
            row["acc_a_after_a_mean"] - row["acc_a_retention_mean"],
            abs_tol=1e-12,
        )
        assert math.isclose(
            row["avg_continual_acc_mean"],
            0.5 * (row["acc_a_retention_mean"] + row["acc_b_acquisition_mean"]),
            abs_tol=1e-12,
        )
