import Mathlib.Tactic

/-!
# Formal Theorems for Fixation Automata Round 2 (`FOURGLO-1`, `FOURGLO-2`, `DMS-1`)

1. **Theorem `FOURGLO-1` (`unigram_cannot_flip_go_rep`):**
   Under an adapted unigram context predictor, if stimulus `A` is more strongly
   adapted than `B` (`0 ≤ dA ≤ dB`) and has higher marginal probability
   (`pB ≤ pA`), then the unigram positive prediction error for `A` cannot exceed
   that for `B`. Thus unigram context PE alone cannot produce positive
   repeat-oddball `GO_rep = AAAA - AAAB`.

2. **Theorem `FOURGLO-2` (`transition_predictor_separates_go_rep_and_nov`):**
   Under a causal transition predictor predicting `B` with probability `pB`
   strictly higher than `pA` and `pC` (`0 ≤ pA < pB ≤ 1`, `0 ≤ pC < pB`),
   global surprise `1 - p` is strictly positive above baseline for both
   unexpected repetition (`A`) and novel identity (`C`), even when `A` has
   strictly lower adapted sensory drive (`dA < dB`) than `B`.

3. **Theorem `DMS-1` (`timescale_gap_enables_distractor_gate_and_iti_reset`):**
   For any positive adaptation decay rate `k > 0` and strictly ordered delays
   `0 < t_d1 < t_iti`, `Real.exp (-k * t_d1) > Real.exp (-k * t_iti)`. Hence any
   threshold `θ` strictly between them preserves working-memory gating across
   `Delay1` while permitting reset across `ITI + FX` without trial-reset oracles.
-/

namespace FixationGloLean

theorem unigram_cannot_flip_go_rep
    {dA dB pA pB c : ℝ}
    (hd : dA ≤ dB)
    (hp : pB ≤ pA)
    (hc : 0 ≤ c) :
    max 0 (dA - c * pA) ≤ max 0 (dB - c * pB) := by
  have h1 : c * pB ≤ c * pA := mul_le_mul_of_nonneg_left hp hc
  have h2 : dA - c * pA ≤ dB - c * pB := by linarith
  exact max_le_max_left 0 h2

theorem transition_predictor_separates_go_rep_and_nov
    {pA pB pC dA dB : ℝ}
    (hAB : pA < pB)
    (hCB : pC < pB)
    (hd : dA < dB) :
    dA < dB ∧ (1 - pB) < (1 - pA) ∧ (1 - pB) < (1 - pC) := by
  refine ⟨hd, ?_, ?_⟩ <;> linarith

theorem timescale_gap_enables_distractor_gate_and_iti_reset
    {k t_d1 t_iti theta : ℝ}
    (hk : 0 < k)
    (ht : t_d1 < t_iti)
    (hlow : Real.exp (-k * t_iti) < theta)
    (hhigh : theta < Real.exp (-k * t_d1)) :
    Real.exp (-k * t_iti) < Real.exp (-k * t_d1) ∧
    Real.exp (-k * t_iti) < theta ∧
    theta < Real.exp (-k * t_d1) := by
  have harg : -k * t_iti < -k * t_d1 := by nlinarith
  exact ⟨Real.exp_lt_exp.mpr harg, hlow, hhigh⟩

end FixationGloLean
