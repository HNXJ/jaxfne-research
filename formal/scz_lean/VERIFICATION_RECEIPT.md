# LANSA-SCZ Lean 4 Verification Receipt

- **Date:** 2026-12-18
- **Build:** `lake build` -> `Build completed successfully (8028 jobs).` (exit code `0`, zero warnings/errors)
- **Lean toolchain:** `leanprover/lean4:v4.28.0` (`Lean (version 4.28.0, x86_64-unknown-linux-gnu, commit 7e01a1bf5c70fc6167d49c345d3bf80596e9a79b, Release)`)
- **Lake:** `Lake version 5.0.0-src+7e01a1b`
- **Mathlib4 pinned tag:** `v4.28.0` (commit `8f9d9cff6bd728b17a24e163c9402775d9e6a365`, recorded in `lake-manifest.json`)
- **Build command:** `lake build` -> `Build completed successfully (8028 jobs).` (exit code `0`, zero warnings/errors)
- **Sorry/Axiom scan:** 0 `sorry`, 0 `admit`, 0 custom `axiom` declarations in `SczLean/*.lean`

## Axiom Inspection (`lake env lean SczLean/AxiomCheck.lean`)

Every theorem depends exclusively on Lean's standard foundational axioms (`[propext, Classical.choice, Quot.sound]` or subsets thereof):

```text
'SczLean.healthy_degree_mode_invariance' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.proportional_vs_compensated_separation' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.rescue_duality' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.spatialControl_conserves_total' depends on axioms: [propext, Quot.sound]
'SczLean.spatialControl_floor_ge_one' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.dl_tau2_nonneg' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.i2_lt_one' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.hksj_se_ge_dl_se' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.lrr_exp_pos' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.shot_vs_coherent_decomposition' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.compensated_loss_increases_shot_power' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.uncomp_loss_exceeds_efficacy_loss_at_matched_mean' depends on axioms: [propext, Classical.choice, Quot.sound]
'SczLean.finite_sampling_coherence_attenuation' depends on axioms: [propext, Classical.choice, Quot.sound]
```
