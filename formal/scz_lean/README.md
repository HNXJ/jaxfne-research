# LANSA-SCZ Lean 4 Formalization (`formal/scz_lean`)

Formal verification of the core mathematical and statistical invariants of the prospective LANSA-SCZ pipeline (`jomission/lansa_scz.py`), built on Lean `v4.28.0` and Mathlib `v4.28.0`.

## Modules

- `SczLean/SczInvariants.lean`:
  - **Density-vs-strength separation**:
    - `SczLean.healthy_degree_mode_invariance`: Under the Healthy reference (`n_pre = ref_pre`), `proportional` and `compensated` degree modes yield identical Campbell PSDs.
    - `SczLean.proportional_vs_compensated_separation`: Whenever `n_pre ≠ ref_pre` with strictly positive biophysical factors, `proportional` and `compensated` degree modes strictly separate.
    - `SczLean.rescue_duality`: `Rescue-D = SCZ-F`, `Rescue-F = SCZ-D`, and when `0 < scz_pre < ref_pre` and `0 < s_scz < 1` in proportional mode, `SCZ-DF` is strictly below both `SCZ-D` and `SCZ-F`.
  - **`Spatial-Control` conservation**:
    - `SczLean.spatialControl_conserves_total`: 3-layer Hamilton/largest-remainder apportionment above a 1-cell/layer floor conserves `scz_tot` exactly (`cS + cM + cD = scz_tot`).
    - `SczLean.spatialControl_floor_ge_one`: Every layer in `Spatial-Control` retains at least 1 cell (`1 ≤ cS ∧ 1 ≤ cM ∧ 1 ≤ cD`).
  - **Meta-analysis LRR invariants**:
    - `SczLean.dl_tau2_nonneg`: DerSimonian-Laird `τ² ≥ 0`.
    - `SczLean.i2_lt_one`: Higgins' `I² < 1` for `df > 0`.
    - `SczLean.hksj_se_ge_dl_se`: Hartung-Knapp-Sidik-Jonkman truncated standard error satisfies `hksj_se ≥ dl_se`.
    - `SczLean.lrr_exp_pos`: Back-transformed ratio `exp θ > 0`.
- `SczLean/AxiomCheck.lean`: Prints axiom dependencies for all 9 theorems.

## Build & Verify

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd formal/scz_lean
lake build
lake env lean SczLean/AxiomCheck.lean
```

See [VERIFICATION_RECEIPT.md](VERIFICATION_RECEIPT.md) for the full build and `#print axioms` output.
