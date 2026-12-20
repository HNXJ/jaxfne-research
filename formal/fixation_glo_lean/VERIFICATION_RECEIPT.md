# Fixation-GLO Lean 4 Formalization Verification Receipt

- **Date:** 2026-12-20
- **Toolchain:** Lean 4 (`lake build` inside `formal/fixation_glo_lean`)
- **Build result:** `Build completed successfully (3104 jobs).`
- **Sorry / admit / custom axiom count:** `0`
- **Theorem count:** `22` (17 prior closed-loop/plasticity/decoupling/integrator theorems + 5 new homogeneous motor-pool covariance–variance floor theorems)

## Axiom Check Output (`lake env lean FixationGloLean/AxiomCheck.lean`)

```text
'FixationGloLean.lyapunovEnergy_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.lyapunovEnergy_eq_zero_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.lyapunovEnergy_deriv_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.lyapunovEnergy_deriv_nonpos' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.lyapunovEnergy_deriv_neg_of_vel_ne_zero' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.clip_mem_box' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.clip_nonexpansive' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.wPredStep_mem_box' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.wPredStep_contraction' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.wPredDeltaStep_mem_box' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.wPredDeltaStep_contraction' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.neuralInput_decoupled' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.trajectory_decoupled' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.exact_exp_decay_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.exact_exp_decay_strict' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.euler_step_pos_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.euler_step_le_exact_exp' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.homogPoolVar_decomp' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.homogPoolVar_ge_cov_floor' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.homogPoolVar_lockstep_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.homogPoolVar_strictly_monotone_rho' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.homogPoolVar_cov_share' depends on axioms: [propext, Classical.choice, Quot.sound]
```
