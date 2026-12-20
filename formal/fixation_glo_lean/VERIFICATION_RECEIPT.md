# Fixation-GLO Lean 4 Verification Receipt

- **Date:** 2026-12-20
- **Lean toolchain:** `leanprover/lean4:v4.28.0` (`Lean (version 4.28.0, x86_64-unknown-linux-gnu, commit 7e01a1bf5c70fc6167d49c345d3bf80596e9a79b, Release)`)
- **Lake:** `Lake version 5.0.0-src+7e01a1b`
- **Mathlib4 pinned tag:** `v4.28.0` (commit `8f9d9cff6bd728b17a24e163c9402775d9e6a365`, recorded in `lake-manifest.json`)
- **Build command:** `lake build` -> `Build completed successfully (3104 jobs).` (exit code `0`, zero warnings/errors)
- **Sorry/Axiom scan:** 0 `sorry`, 0 `admit`, 0 custom `axiom` declarations in `FixationGloLean/*.lean`

## Axiom Inspection (`lake env lean FixationGloLean/AxiomCheck.lean`)

Every theorem depends exclusively on Lean's three standard foundational axioms `[propext, Classical.choice, Quot.sound]`:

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
```
