# AGSDR Lean 4 Verification Receipt

- **Lean toolchain:** `leanprover/lean4:v4.28.0`
- **Mathlib:** `v4.28.0`
- **Build command:** `lake build && lake env lean AgsdrLean/AxiomCheck.lean`
- **Result:** `Build completed successfully (3104 jobs).`
- **Forbidden constructs (`sorry`, `admit`, `axiom`):** `0`

## Verified Theorems (31 theorems covering T1–T19)

```text
'AgsdrLean.supervised_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.unsupervised_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.static_gsdr_equivalence' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.descent_preservation' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.adaptive_update_boundedness' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.combined_variance_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.combined_mse_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.optimal_variance_weighting' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.optimal_mse_weighting' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.mse_reduction_uncorrelated' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.conditional_superiority_mse' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.smooth_expected_step_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.telescoping_convergence_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.conditional_superiority_step' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.agsdr_c_cosine_safety' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.biased_s_mse_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.optimal_dual_bias_weighting' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.layerwise_mse_le_global' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.lsmooth_descent_from_norm' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.avg_progress_rate' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.cosine_gate_violates_retention_on_conflict' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.joint_descent_on_preserving_conflict' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.harmful_vs_preserving_conflict_separation' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.deterministic_rule_indistinguishable' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.gradient_only_impossibility_regret' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.stale_mixGrad_error_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.stale_mse_error_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.augmented_state_distinguishes_zero_regret' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.state_insufficiency_reverts_to_impossibility' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.adaptive_recompute_budget_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
'AgsdrLean.budget_enforced_mse_staleness_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
```
