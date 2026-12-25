import Mathlib.Tactic

/-!
# Formal Theorems for Fixation Automata Round 6 (`DMS-5`, `DMS-6`)

1. **Theorem `DMS-5` (`subcritical_gate_beats_distractor_threshold`):**
   If effective distractor transmission `g > 0` lies below the WM-to-distractor
   drive ratio `wS / fX` (with `wS > 0`, `fX > 0`), then the gated distractor
   input `g * fX` stays strictly below the maintained sample WM drive `wS`.

2. **Theorem `DMS-6` (`lower_deadzone_strictly_strengthens_subcritical_gate`):**
   For any numerator `N > 0`, positive gain `K > 0`, and subcritical trace `m`
   strictly above the lowered dead-zone threshold `theta_lo < m`, the engaged
   gate strictly attenuates feedforward drive relative to the unengaged floor `N`.
-/

namespace FixationGloLean

theorem subcritical_gate_beats_distractor_threshold
    {wS fX g : ℝ}
    (hfX : 0 < fX)
    (hg_lt : g < wS / fX) :
    g * fX < wS :=
  (lt_div_iff₀ hfX).mp hg_lt

theorem lower_deadzone_strictly_strengthens_subcritical_gate
    {N K m theta_lo : ℝ}
    (hN : 0 < N)
    (hK : 0 < K)
    (hgt : theta_lo < m) :
    N / (1 + K * (m - theta_lo)) < N := by
  have hsub : 0 < m - theta_lo := by linarith
  have hterm : 0 < K * (m - theta_lo) := by positivity
  have hden : 0 < 1 + K * (m - theta_lo) := by positivity
  rw [div_lt_iff₀ hden]
  nlinarith

end FixationGloLean
