# Fixation-GLO Lean 4 Formalization (`FixationGloLean`)

Machine-checked Lean 4.28.0 + Mathlib proofs for the structural, plasticity, decoupling, and numerical-integration invariants of the three-area Fixation-GLO architecture (`paper/jomission_fixation_glo_v2_wx/main.tex`).

## Theorem Inventory (`FixationGloLean/ClosedLoopStability.lean`)

1. **Closed-loop PD + damping plant Lyapunov stability** (`m, k_p, k_d > 0`, `β ≥ 0`):
   - `lyapunovEnergy_nonneg`, `lyapunovEnergy_eq_zero_iff`
   - `lyapunovEnergy_deriv_identity`, `lyapunovEnergy_deriv_nonpos`, `lyapunovEnergy_deriv_neg_of_vel_ne_zero`
2. **`W_pred` box invariance and contraction** (`W_t ∈ [0, W_max]` under `clip`, contraction rate `1 - γ` under fixed slow traces):
   - `clip_mem_box`, `clip_nonexpansive`
   - `wPredStep_mem_box`, `wPredStep_contraction`
3. **Visual–mechanical decoupling** (`k_v = 0` implies identical neural input and identical `n`-step trajectories across arbitrary fixation states):
   - `neuralInput_decoupled`, `trajectory_decoupled`
4. **Exact exponential vs. forward-Euler step stability**:
   - `exact_exp_decay_bounds`, `exact_exp_decay_strict` (`0 < exp(-dt/tau) ≤ 1`)
   - `euler_step_pos_iff`, `euler_step_le_exact_exp` (`0 < 1 - dt/tau ↔ dt < tau`, `1 - dt/tau ≤ exp(-dt/tau)`)

## Build and Axiom Verification

```bash
export PATH="$HOME/.elan/bin:$PATH"
cd formal/fixation_glo_lean
lake build
lake env lean FixationGloLean/AxiomCheck.lean
```

See [VERIFICATION_RECEIPT.md](VERIFICATION_RECEIPT.md) for the full axiom audit (`[propext, Classical.choice, Quot.sound]`, 0 `sorry`, 0 `admit`).
