# LANSA Lean 4 Verification Receipt

- **Date:** 2026-12-18
- **Lean toolchain:** `leanprover/lean4:v4.28.0` (`Lean (version 4.28.0, x86_64-unknown-linux-gnu, commit 7e01a1bf5c70fc6167d49c345d3bf80596e9a79b, Release)`)
- **Lake:** `Lake version 5.0.0-src+7e01a1b`
- **Mathlib4 pinned tag:** `v4.28.0` (commit `8f9d9cff6bd728b17a24e163c9402775d9e6a365`, recorded in `lake-manifest.json`)
- **Build command:** `lake build` -> `Build completed successfully (8029 jobs).` (exit code `0`, zero warnings/errors)
- **Sorry/Axiom scan:** 0 `sorry`, 0 `admit`, 0 custom `axiom` declarations in `LansaLean/*.lean`

## Axiom Inspection (`lake env lean LansaLean/AxiomCheck.lean`)

Every theorem depends exclusively on Lean's three standard foundational axioms `[propext, Classical.choice, Quot.sound]`:

```text
'LansaLean.spectralRatio_strictMonoOn' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.nonoscillatory_spectral_crossover_formula' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.nonoscillatory_spectral_crossover' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.admissibleSLRegion_nonempty' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.admissibleSLRegion_isOpen' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.admissibleSLRegion_robust' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.bandSLRegion_subset_admissible' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.bandSLRegion_isOpen' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.bandSpecific_spectral_crossover' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.bandSLRegion_nonempty' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.quadraticForm_nonneg_of_posSemidef' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.covariance_layer_partition' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.modal_projection_identity' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.modal_nullspace_invisibility' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.modal_observability_dominance_of_null' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.modal_observability_dominance_exists' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.independent_source_additivity' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.normalized_density_scaling_invariance' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.uniform_correlation_scaling' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.participationRatio_bounds' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.sampleCov_rank_le_min' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.sampleCov_dimensionality_bound' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.opposite_dipole_constructive_iff_antiphase' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.opposite_dipole_destructive_iff_inphase' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.same_dipole_constructive_iff_inphase' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.dipolar_band_contrast_amplification' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.operator_two_channel_hermitian_expansion' depends on axioms: [propext, Classical.choice, Quot.sound]
'LansaLean.operator_cross_interference_cauchy_schwarz' depends on axioms: [propext, Classical.choice, Quot.sound]
```
