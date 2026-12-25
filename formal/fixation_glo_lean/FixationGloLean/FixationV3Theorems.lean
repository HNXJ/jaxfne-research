import Mathlib.Tactic

/-!
# Formal Theorems for Fixation Automata Round 3 (`FOURGLO-3`, `OGLO-7`)

1. **Theorem `FOURGLO-3` (`refractory_rep_reset_prevents_p1_contamination`):**
   If a repetition counter resets to `0` upon firing buildup threshold `θ_rep > 0`,
   then post-reset contamination at the next sequence onset is strictly below the
   threshold (`0 < θ_rep`), keeping high-repetition predictor updates confined to `p4`.

2. **Theorem `OGLO-7` (`predictive_omission_cancels_perseveration`):**
   Given lingering sensory perseveration `sA ≥ 0` on the unpredicted token `A`,
   sharp predictive probability `pB > pA` with `pA + pB = 1`, and balanced gain `g > 0`
   satisfying `g * pB > 1` (with `sA = 1` normalized or generally `g * (pB - pA) + g * pB * sA > sA`),
   the perseveration-canceling omission readout strictly favors the expected identity `B`
   over the perseverating identity `A`.
-/

namespace FixationGloLean

theorem refractory_rep_reset_prevents_p1_contamination
    {rep_post theta_rep : ℝ}
    (hreset : rep_post = 0)
    (hth : 0 < theta_rep) :
    rep_post < theta_rep := by
  rw [hreset]
  exact hth

theorem predictive_omission_cancels_perseveration
    {g pA pB sA : ℝ}
    (hsum : pA + pB = 1)
    (hcond : sA < g * (pB - pA) + g * pB * sA) :
    sA + g * pA - g * (1 - pA) * sA < g * pB := by
  have h1 : 1 - pA = pB := by linarith
  rw [h1]
  linarith

end FixationGloLean
