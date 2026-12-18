"""Verification tests for AGSDR theory, Lean 4 formalization (T1-T13), and P3 landscapes."""
from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np

from jomission.agsdr_theory import (
    AdaptiveRuleStats,
    LayerwiseAdaptiveStats,
    NestedOptimizer,
    alpha_mse_opt,
    alpha_var_opt,
    combined_mse,
    compute_candidate_alpha,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
LEAN_DIR = ROOT / "formal" / "agsdr_lean"
P3_JSON = ROOT / "results" / "agsdr" / "agsdr_p3_synthetic_validation_v1.json"
P3_FIG = ROOT / "results" / "agsdr" / "fig_agsdr_p3_landscapes.png"


def test_agsdr_lean_formalization_integrity() -> None:
    assert (LEAN_DIR / "lean-toolchain").read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.28.0"
    for fname in ("AdaptiveMixing.lean", "StochasticOscillatory.lean"):
        src = (LEAN_DIR / "AgsdrLean" / fname).read_text(encoding="utf-8")
        assert not re.search(r"\bsorry\b", src)
        assert not re.search(r"\badmit\b", src)
        assert not re.search(r"^axiom\b", src, flags=re.MULTILINE)

    receipt = (LEAN_DIR / "VERIFICATION_RECEIPT.md").read_text(encoding="utf-8")
    assert "Build completed successfully" in receipt
    for thm in (
        "AgsdrLean.supervised_equivalence",
        "AgsdrLean.unsupervised_equivalence",
        "AgsdrLean.static_gsdr_equivalence",
        "AgsdrLean.descent_preservation",
        "AgsdrLean.adaptive_update_boundedness",
        "AgsdrLean.combined_variance_identity",
        "AgsdrLean.combined_mse_identity",
        "AgsdrLean.optimal_variance_weighting",
        "AgsdrLean.optimal_mse_weighting",
        "AgsdrLean.mse_reduction_uncorrelated",
        "AgsdrLean.conditional_superiority_mse",
        "AgsdrLean.smooth_expected_step_bound",
        "AgsdrLean.telescoping_convergence_bound",
        "AgsdrLean.conditional_superiority_step",
        "AgsdrLean.agsdr_c_cosine_safety",
        "AgsdrLean.biased_s_mse_identity",
        "AgsdrLean.optimal_dual_bias_weighting",
        "AgsdrLean.layerwise_mse_le_global",
        "AgsdrLean.lsmooth_descent_from_norm",
        "AgsdrLean.avg_progress_rate",
        "AgsdrLean.cosine_gate_violates_retention_on_conflict",
        "AgsdrLean.joint_descent_on_preserving_conflict",
        "AgsdrLean.harmful_vs_preserving_conflict_separation",
        "AgsdrLean.deterministic_rule_indistinguishable",
        "AgsdrLean.gradient_only_impossibility_regret",
        "AgsdrLean.stale_mixGrad_error_bound",
        "AgsdrLean.stale_mse_error_bound",
        "AgsdrLean.augmented_state_distinguishes_zero_regret",
        "AgsdrLean.state_insufficiency_reverts_to_impossibility",
        "AgsdrLean.adaptive_recompute_budget_invariant",
        "AgsdrLean.budget_enforced_mse_staleness_bound",
        "AgsdrLean.fixed_alpha_covariance_decomposition",
        "AgsdrLean.adaptive_alpha_expectation_covariance_shift",
        "AgsdrLean.quadratic_curvature_noise_expansion",
        "AgsdrLean.positive_curvature_increases_expected_loss",
        "AgsdrLean.negative_curvature_noise_facilitates_escape",
        "AgsdrLean.accumulated_fluctuation_autocovariance",
        "AgsdrLean.persistent_updates_amplify_displacement",
        "AgsdrLean.oscillatory_alpha_admissible",
        "AgsdrLean.cycle_averaged_oscillatory_identity",
        "AgsdrLean.phase_dependent_learning_advantage",
        "AgsdrLean.endogenous_coherence_attenuates_coupling",
        "AgsdrLean.coupled_oscillatory_step_contraction",
        "AgsdrLean.coupled_ergodic_convergence_rate",
        "AgsdrLean.endogenous_phase_slip_degradation",
        "AgsdrLean.closed_loop_feedback_phase_margin",
    ):
        assert f"'{thm}' depends on axioms: [propext, Classical.choice, Quot.sound]" in receipt


def test_agsdr_analytical_and_nested_equivalence() -> None:
    # V_S=0.60, V_R=0.50, ||b||=0.50 (b^2=0.25), C_SR=0 -> alpha*=0.556, 44.4% reduction
    a_opt = alpha_mse_opt(0.60, 0.50, 0.25, 0.0)
    assert math.isclose(a_opt, 0.75 / 1.35, rel_tol=1e-12)
    mse_sup = combined_mse(1.0, 0.60, 0.50, 0.25, 0.0)
    mse_opt = combined_mse(a_opt, 0.60, 0.50, 0.25, 0.0)
    assert math.isclose((mse_sup - mse_opt) / mse_sup, 4.0 / 9.0, rel_tol=1e-12)
    assert 0.0 <= alpha_var_opt(0.60, 0.50, 0.10) <= 1.0

    # Bit-exact supervised equivalence at alpha = 1.0
    rng = np.random.default_rng(7)
    for kind in ("sgd", "adam", "adamw"):
        w1 = np.ones(6)
        w2 = w1.copy()
        o1 = NestedOptimizer(kind, (6,), lr=0.03, weight_decay=0.01)
        o2 = NestedOptimizer(kind, (6,), lr=0.03, weight_decay=0.01)
        for _ in range(10):
            s = rng.normal(size=6)
            r = rng.normal(size=6)
            w1 = o1.step(w1, s, r, alpha_t=1.0)
            w2 = o2.step(w2, s, np.zeros_like(r), alpha_t=1.0)
        assert np.allclose(w1, w2, atol=0.0, rtol=0.0)


def test_agsdr_p3_receipt_and_safety() -> None:
    assert P3_JSON.exists()
    assert P3_FIG.exists() and P3_FIG.stat().st_size > 20_000
    d = json.loads(P3_JSON.read_text(encoding="utf-8"))
    assert d["nested_supervised_equivalence_max_diff"] == 0.0
    adv = d["regimes"]["adversarial_bias"]
    # AGSDR-B and AGSDR-C must beat static_gsdr and naive AGSDR-V under opposing bias
    assert adv["AGSDR-B"]["final_loss_mean"] < adv["static_gsdr"]["final_loss_mean"]
    assert adv["AGSDR-C"]["final_loss_mean"] < adv["AGSDR-V"]["final_loss_mean"]


def test_agsdr_debiased_ema_layerwise_and_history_smoothing() -> None:
    # Step-1 debiased EMA starts at exact zero variance (not 0.1 * ||s||^2)
    stats = AdaptiveRuleStats(ema_decay=0.9, alpha_ema_decay=0.8)
    s1 = np.array([1.0, -2.0, 0.5])
    r1 = np.array([0.5, 1.0, -0.5])
    st1 = stats.update(s1, r1)
    assert st1["v_s"] == 0.0 and st1["v_r"] == 0.0 and st1["c_sr"] == 0.0

    # Step-2 debiased EMA recovers exact sample squared difference (1 - d) / (1 - d) = 1.0 * ||ds||^2
    s2 = np.array([2.0, -2.0, 0.5])
    r2 = np.array([0.5, 2.0, -0.5])
    st2 = stats.update(s2, r2)
    assert math.isclose(st2["v_s"], 1.0, rel_tol=1e-12)
    assert math.isclose(st2["v_r"], 1.0, rel_tol=1e-12)

    # History smoothing (AGSDR-H)
    a1 = stats.smooth_alpha(0.2)
    a2 = stats.smooth_alpha(0.8)
    assert math.isclose(a1, 0.2, rel_tol=1e-12)
    assert math.isclose(a2, 0.8 * 0.2 + 0.2 * 0.8, rel_tol=1e-12)
    assert 0.0 <= compute_candidate_alpha("AGSDR-H", st2) <= 1.0

    # LayerwiseAdaptiveStats produces per-group alphas in [0, 1]
    lstats = LayerwiseAdaptiveStats(["w1", "b1"], ema_decay=0.9, alpha_ema_decay=0.8)
    lstats.update({"w1": s1, "b1": s1[:2]}, {"w1": r1, "b1": r1[:2]})
    st_l = lstats.update({"w1": s2, "b1": s2[:2]}, {"w1": r2, "b1": r2[:2]})
    alphas = lstats.compute_alphas("AGSDR-B", st_l)
    assert set(alphas.keys()) == {"w1", "b1"}
    assert all(0.0 <= v <= 1.0 for v in alphas.values())
