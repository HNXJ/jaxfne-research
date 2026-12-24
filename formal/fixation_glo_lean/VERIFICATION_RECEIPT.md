# Fixation-GLO & Fixation-OGLO Lean 4 Formalization Verification Receipt

- **Date:** 2026-12-23
- **Toolchain:** Lean 4.28.0 (`lake build` inside `formal/fixation_glo_lean`)
- **Build result:** `Build completed successfully (3105 jobs).`
- **Sorry / admit / custom axiom count:** `0`
- **Theorem count:** `37` (`22` prior closed-loop/plasticity/decoupling/integrator/covariance-floor theorems in `ClosedLoopStability.lean` + `15` Fixation-OGLO theorems `OGLO-1..6` in `OgloTheorems.lean`)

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
'FixationGloLean.linear_l1_blind_vs_quadratic_sharpness' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.divnorm_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.divnorm_lt_one' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.divnorm_strictMono' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ampSeq_pos' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.envSeq_ge_geom' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ampSeq_closed' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.relenv_iti_quench_ratio_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.relenv_iti_quench_scale_invariant' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ema_ioi_clean_contraction' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ema_ioi_stationary_downward_bias' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ema_capture_boundary_iff' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.ema_stage6_1p50_trapped' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.first_beat_init_captures_all' depends on axioms: [propext, Classical.choice, Quot.sound]
'FixationGloLean.causal_omit_kernel_separates_delay' depends on axioms: [propext, Classical.choice, Quot.sound]
```
