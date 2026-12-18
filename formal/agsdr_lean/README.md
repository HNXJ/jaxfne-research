# AGSDR Lean 4 Formalization (`formal/agsdr_lean/`)

Machine-checked Lean 4.28.0 + Mathlib v4.28.0 formalization of Theorems **T1–T27** (46 theorems across `AdaptiveMixing.lean`, `StochasticOscillatory.lean`, and `CoupledOscillatoryStability.lean`) for Adaptive GSDR (`G_t = α_t S_t + (1 - α_t) R_t`), as specified in `docs/programme/SPEC_AGSDR_P0_P6.md`.

## Theorem Mapping (T1–T27)

| Theorem | Lean Identifier(s) | Statement |
| --- | --- | --- |
| T1 (Supervised equiv.) | `supervised_equivalence` | `α = 1 ⟹ mixGrad 1 S R = S` |
| T2 (GSDR equiv.) | `unsupervised_equivalence`, `static_gsdr_equivalence` | `α = 0 ⟹ R`; constant `α = c` recovers static GSDR |
| T3 (Covariance / MSE) | `combined_variance_identity`, `combined_mse_identity` | Completed-square variance & MSE quadratic identities |
| T4 (Optimal var.) | `optimal_variance_weighting` | `alphaOptVar` globally minimizes `varQuad` on `[0, 1]` |
| T5 (Optimal MSE) | `optimal_mse_weighting`, `mse_reduction_uncorrelated` | `alphaOptMSE` globally minimizes `mseQuad` on `[0, 1]` |
| T6 (Descent) | `descent_preservation` | `α⟨g, μ_S⟩ + (1-α)⟨g, μ_R⟩ > 0 ⟹ ⟨g, μ_G⟩ > 0` |
| T7 (Boundedness) | `adaptive_update_boundedness` | `α ∈ [0, 1] ⟹ ‖mixGrad α S R‖ ≤ max M_S M_R` |
| T8 (Convergence) | `smooth_expected_step_bound`, `telescoping_convergence_bound` | `L`-smooth one-step & `T`-step telescoping descent bounds |
| T9 (Conditional sup.) | `conditional_superiority_mse`, `conditional_superiority_step` | `C_SR < V_S ⟹` strict MSE and one-step bound improvement |
| T10 (Cosine safety) | `agsdr_c_cosine_safety` | `⟨μ_S, μ_R⟩ < 0` gate (`α = 1`) preserves `⟨g, μ_G⟩ > 0` |
| T11 (Dual-bias MSE) | `biased_s_mse_identity`, `optimal_dual_bias_weighting` | Dual-bias (`B_S2 ≠ 0`) MSE identity & optimal `[0, 1]` weight |
| T12 (Layerwise MSE) | `layerwise_mse_le_global` | Sum of layer-wise minimized MSEs `≤` global minimized MSE |
| T13 (Progress rate) | `lsmooth_descent_from_norm`, `avg_progress_rate` | `L`-smooth norm descent & `O(1/T)` average progress rate |
| T14–T19 (Conflict, T15, K_R) | `AdaptiveMixing.lean` (11 theorems) | Conflict separation, gradient-only minimax regret, state resolution, adaptive `K_R(t)` budget |
| T20–T25 (Stochastic & osc.) | `StochasticOscillatory.lean` (10 theorems) | Second-order `tr(H Σ_G)`, autocovariance persistence, cycle-averaged oscillatory identity |
| T26 (Coupled coherence & stability) | `endogenous_coherence_attenuates_coupling`, `coupled_oscillatory_step_contraction`, `coupled_ergodic_convergence_rate` | Endogenous PLV `r` attenuation, one-step Lyapunov contraction, `O(1/T)` ergodic rate |
| T27 (Phase slip & feedback margin) | `endogenous_phase_slip_degradation`, `closed_loop_feedback_phase_margin` | Phase-slip degradation falsifier (`cos < 0`) & closed-loop Lipschitz phase-basin margin |
