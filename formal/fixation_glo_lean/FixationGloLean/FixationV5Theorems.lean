import Mathlib.Tactic

/-!
# Formal Theorems for Fixation Automata Round 5 (`DMS-3`, `DMS-4`, `OGLO-10`)

1. **Theorem `DMS-3` (`subcritical_wm_prevents_attractor_lockin`):**
   If effective recurrent WM gain `λ ∈ [0, 1)` is strictly subcritical, any
   positive silent-interval trace `s0 > 0` contracts strictly (`λ * s0 < s0`),
   preventing cross-trial self-sustained attractor lock-in.

2. **Theorem `DMS-4` (`d1_d2_inverted_u_distractor_gate`):**
   With positive hierarchical position `hk > 0`, active WM trace `m > 0`,
   non-negative baseline gain `k0 ≥ 0`, positive D1 inhibitory sharpening `k1 > 0`,
   optimal D1 boost `d1_opt > 0`, and D2 gating satisfying `0 < d2_opt ≤ d2_exc`,
   the distractor transmission factor at optimal DA is strictly smaller than
   under excess DA (loss of D1 sharpening).

3. **Theorem `OGLO-10` (`upstream_and_wm_omission_cancel_preserves_identity`):**
   When omission cancellation subtracts `(1 - p) * (ff + w)` covering both
   residual upstream feedforward drive `ff` and local recurrent WM drive `w`,
   the expected identity `B` (`pA + pB = 1`, `pB ≥ 0`, `ffB + wB ≥ 0`) strictly
   dominates `A` whenever `pA * (ffA + wA) < G * (pB - pA)`.
-/

namespace FixationGloLean

theorem subcritical_wm_prevents_attractor_lockin
    {lam s0 : ℝ}
    (hlam_nn : 0 ≤ lam)
    (hlam_lt : lam < 1)
    (hs0 : 0 < s0) :
    lam * s0 < s0 := by
  nlinarith

theorem d1_d2_inverted_u_distractor_gate
    {d2_opt d2_exc hk m k0 k1 d1_opt : ℝ}
    (hd2_pos : 0 < d2_opt)
    (hd2_le : d2_opt ≤ d2_exc)
    (hhk : 0 < hk)
    (hm : 0 < m)
    (hk0 : 0 ≤ k0)
    (hk1 : 0 < k1)
    (hd1 : 0 < d1_opt) :
    d2_opt ^ 2 / (1 + hk * (k0 + k1 * d1_opt) * m) <
      d2_exc ^ 2 / (1 + hk * k0 * m) := by
  have hden_lo : 0 < 1 + hk * k0 * m := by positivity
  have hden_hi : 0 < 1 + hk * (k0 + k1 * d1_opt) * m := by positivity
  have hsq : d2_opt ^ 2 ≤ d2_exc ^ 2 := by nlinarith
  have hterm : 0 < hk * k1 * d1_opt * m := by positivity
  rw [div_lt_div_iff₀ hden_hi hden_lo]
  have hd2_sq_pos : 0 < d2_opt ^ 2 := by positivity
  nlinarith

theorem upstream_and_wm_omission_cancel_preserves_identity
    {G pA pB ffA ffB wA wB : ℝ}
    (hsum : pA + pB = 1)
    (hpB : 0 ≤ pB)
    (hB_nn : 0 ≤ ffB + wB)
    (hcond : pA * (ffA + wA) < G * (pB - pA)) :
    (ffA + wA) + G * pA - (1 - pA) * (ffA + wA) <
      (ffB + wB) + G * pB - (1 - pB) * (ffB + wB) := by
  have h1 : 1 - pA = pB := by linarith
  have h2 : 1 - pB = pA := by linarith
  nlinarith

end FixationGloLean
