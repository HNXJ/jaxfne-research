# AGSDR Lean 4 Verification Receipt

- **Lean toolchain:** `leanprover/lean4:v4.28.0`
- **Mathlib:** `v4.28.0`
- **Build command:** `lake build && lake env lean AgsdrLean/AxiomCheck.lean`
- **Result:** `Build completed successfully (3104 jobs).`
- **Forbidden constructs (`sorry`, `admit`, `axiom`):** `0`

## Verified Theorems (14 theorems covering T1–T9)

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
```
