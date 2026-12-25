import Mathlib.Tactic

/-!
# Formal Theorems for Fixation Automata Round 4 (`DMS-2`, `OGLO-8`, `OGLO-9`)

1. **Theorem `DMS-2` (`dynamic_silence_gate_separates_distractor_from_sample`):**
   For a decaying slow dendritic inhibitory trace `b_gate` with `b0 > 0`,
   short-silence retention `0 < r_short < 1` (e.g., 500 ms `Delay 1`), and
   long-silence retention `r_long = r_short ^ 2` (e.g., 1000 ms `ITI + FX`),
   any threshold `θ_b` strictly between `b0 * r_long` and `b0 * r_short` leaves
   the gate open at sample onset (`b0 * r_long < θ_b`) and closed at distractor
   onset (`θ_b < b0 * r_short`).

2. **Theorem `OGLO-8` (`soa_robust_high_rep_window`):**
   For inter-slot repetition retention `α ∈ [0.84, 0.92]` (covering
   `SOA ∈ [1.00, 1.50] s` at `τ_rep = 9.0 s`), the pre-`p3` accumulator
   `α + α^2` stays strictly below `1.95` while the pre-`p4` accumulator
   `α + α^2 + α^3` stays strictly above `1.95`.

3. **Theorem `OGLO-9` (`stf_aware_omission_cancels_wm_perseveration`):**
   Given sharp predictive probability `pB` (`pA + pB = 1`, `pB ≥ 0`), non-negative
   expected-token WM drive `wB ≥ 0`, and gain `G` satisfying
   `pA * wA < G * (pB - pA)`, subtracting `(1 - p) * w` cancels STF-amplified
   perseveration `wA` on the unpredicted token `A` so the expected identity `B`
   strictly dominates.
-/

namespace FixationGloLean

theorem dynamic_silence_gate_separates_distractor_from_sample
    {b0 r_short r_long theta_b : ℝ}
    (hb0 : 0 < b0)
    (hrs_pos : 0 < r_short)
    (hrs_lt : r_short < 1)
    (hrl : r_long = r_short ^ 2)
    (hth_lo : b0 * r_long < theta_b)
    (hth_hi : theta_b < b0 * r_short) :
    b0 * r_long < theta_b ∧ theta_b < b0 * r_short ∧ b0 * r_long < b0 * r_short := by
  refine ⟨hth_lo, hth_hi, ?_⟩
  rw [hrl]
  nlinarith

theorem soa_robust_high_rep_window
    {α : ℝ}
    (hlo : (84 : ℝ) / 100 ≤ α)
    (hhi : α ≤ (92 : ℝ) / 100) :
    α + α ^ 2 < (195 : ℝ) / 100 ∧ (195 : ℝ) / 100 < α + α ^ 2 + α ^ 3 := by
  constructor <;> nlinarith

theorem stf_aware_omission_cancels_wm_perseveration
    {G pA pB wA wB : ℝ}
    (hsum : pA + pB = 1)
    (hpB : 0 ≤ pB)
    (hwB : 0 ≤ wB)
    (hcond : pA * wA < G * (pB - pA)) :
    wA + G * pA - (1 - pA) * wA < wB + G * pB - (1 - pB) * wB := by
  have h1 : 1 - pA = pB := by linarith
  have h2 : 1 - pB = pA := by linarith
  nlinarith

end FixationGloLean
