import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

namespace AgsdrLean

noncomputable section

section CoupledOscillatoryStability

/-- Cycle-averaged directional signal under endogenous oscillatory mixing with
phase-locking coherence (PLV) `r ∈ [0, 1]` and mean relative phase `relPhase = φ̄ - ψ`. -/
def endogCycleAvg (Rbar alpha0 A d0 d1 r relPhase : ℝ) : ℝ :=
  Rbar + alpha0 * d0 + (A * d1 / 2) * r * Real.cos relPhase

/-- **Theorem T26a (Endogenous Coherence Attenuation & Monotone Interpolation):**
For positive oscillatory modulation `A > 0`, `d1 > 0` and aligned mean phase `cos(relPhase) > 0`:
1. In the asynchronous irregular limit (`r = 0`), endogenous mixing collapses exactly to
   constant mixing `Rbar + alpha0 * d0`.
2. For `0 ≤ r1 ≤ r2 ≤ 1`, effective directional signal increases monotonically in coherence `r`
   and is bounded above by the exogenous (`r = 1`) ceiling.
3. Strictly higher coherence (`r1 < r2`) yields strictly higher cycle-averaged signal. -/
theorem endogenous_coherence_attenuates_coupling
    (Rbar alpha0 A d0 d1 r1 r2 relPhase : ℝ)
    (hA : 0 < A) (hd1 : 0 < d1) (hcos : 0 < Real.cos relPhase)
    (_hr1 : 0 ≤ r1) (hr12 : r1 ≤ r2) (hr2 : r2 ≤ 1) :
    endogCycleAvg Rbar alpha0 A d0 d1 0 relPhase = Rbar + alpha0 * d0 ∧
    endogCycleAvg Rbar alpha0 A d0 d1 r1 relPhase ≤
      endogCycleAvg Rbar alpha0 A d0 d1 r2 relPhase ∧
    endogCycleAvg Rbar alpha0 A d0 d1 r2 relPhase ≤
      endogCycleAvg Rbar alpha0 A d0 d1 1 relPhase ∧
    (r1 < r2 →
      endogCycleAvg Rbar alpha0 A d0 d1 r1 relPhase <
        endogCycleAvg Rbar alpha0 A d0 d1 r2 relPhase) := by
  have hc : 0 < (A * d1 / 2) * Real.cos relPhase := by positivity
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp [endogCycleAvg]
  · unfold endogCycleAvg
    have hdiff : 0 ≤ (A * d1 / 2) * Real.cos relPhase * (r2 - r1) :=
      mul_nonneg (le_of_lt hc) (sub_nonneg.mpr hr12)
    linarith
  · unfold endogCycleAvg
    have hdiff : 0 ≤ (A * d1 / 2) * Real.cos relPhase * (1 - r2) :=
      mul_nonneg (le_of_lt hc) (sub_nonneg.mpr hr2)
    linarith
  · intro hlt
    unfold endogCycleAvg
    have hdiff : 0 < (A * d1 / 2) * Real.cos relPhase * (r2 - r1) :=
      mul_pos hc (sub_pos.mpr hlt)
    linarith

/-- **Theorem T26b (Coupled Oscillatory-Weight One-Step Lyapunov Contraction):**
Under L-smoothness with coupled endogenous-oscillator descent margin
`ip ≥ c1 * gSq - c2` (`c1 > 0`) and bounded second moment `eG2 ≤ M1 * gSq + M2`
(`L > 0, M1 > 0`), any step size `0 < eta < 2 * c1 / (L * M1)` yields a strictly
positive contraction rate `gamma = eta * (c1 - L * eta * M1 / 2) > 0` and one-step
Lyapunov descent up to the bounded noise/bias floor `eta * c2 + (L * eta^2 / 2) * M2`. -/
theorem coupled_oscillatory_step_contraction
    (fCur fNext eta L ip eG2 gSq c1 c2 M1 M2 : ℝ)
    (hL : 0 < L) (_hc1 : 0 < c1) (hM1 : 0 < M1)
    (heta_pos : 0 < eta) (heta_lt : eta < 2 * c1 / (L * M1))
    (hsmooth : fNext ≤ fCur - eta * ip + (L * eta ^ 2 / 2) * eG2)
    (hmargin : c1 * gSq - c2 ≤ ip)
    (hvar : eG2 ≤ M1 * gSq + M2) :
    0 < eta * (c1 - L * eta * M1 / 2) ∧
    fNext ≤ fCur - (eta * (c1 - L * eta * M1 / 2)) * gSq +
      (eta * c2 + (L * eta ^ 2 / 2) * M2) := by
  have hLM : 0 < L * M1 := mul_pos hL hM1
  have hprod : eta * (L * M1) < 2 * c1 := (lt_div_iff₀ hLM).mp heta_lt
  have hcoef : 0 < c1 - L * eta * M1 / 2 := by linarith
  have hgamma : 0 < eta * (c1 - L * eta * M1 / 2) := mul_pos heta_pos hcoef
  have hterm1 : -eta * ip ≤ -eta * (c1 * gSq - c2) := by nlinarith
  have hquad_nn : 0 ≤ L * eta ^ 2 / 2 := by positivity
  have hterm2 : (L * eta ^ 2 / 2) * eG2 ≤ (L * eta ^ 2 / 2) * (M1 * gSq + M2) :=
    mul_le_mul_of_nonneg_left hvar hquad_nn
  refine ⟨hgamma, ?_⟩
  linarith

/-- **Theorem T26c (Coupled Ergodic O(1/T) Convergence Rate):**
Telescoping the one-step Lyapunov bound `f (t + 1) ≤ f t - gamma * gSq t + noiseFloor`
over `T ≥ 1` steps with `fMin ≤ f t` and `gamma > 0` guarantees an `O(1/T)` ergodic
average bound `(1/T) ∑_{t<T} gSq t ≤ (f 0 - fMin) / (T * gamma) + noiseFloor / gamma`,
independent of the specific bounded endogenous oscillator trajectory. -/
theorem coupled_ergodic_convergence_rate
    (f gSq : ℕ → ℝ) (fMin gamma noiseFloor : ℝ) (T : ℕ)
    (hgamma : 0 < gamma) (hT : 0 < T)
    (hfMin : ∀ t, fMin ≤ f t)
    (hstep : ∀ t, f (t + 1) ≤ f t - gamma * gSq t + noiseFloor) :
    (∑ t ∈ Finset.range T, gSq t) / (T : ℝ) ≤
      (f 0 - fMin) / ((T : ℝ) * gamma) + noiseFloor / gamma := by
  have htele : ∀ n : ℕ,
      gamma * (∑ t ∈ Finset.range n, gSq t) ≤ f 0 - f n + (n : ℝ) * noiseFloor := by
    intro n
    induction n with
    | zero =>
      simp
    | succ k ih =>
      rw [Finset.sum_range_succ, mul_add, Nat.cast_succ]
      have hk := hstep k
      linarith
  have hsum : gamma * (∑ t ∈ Finset.range T, gSq t) ≤
      (f 0 - fMin) + (T : ℝ) * noiseFloor := by
    have h1 := htele T
    have h2 := hfMin T
    linarith
  have hT_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
  have hTg_pos : 0 < (T : ℝ) * gamma := mul_pos hT_pos hgamma
  have hdiv : (∑ t ∈ Finset.range T, gSq t) / (T : ℝ) ≤
      ((f 0 - fMin) + (T : ℝ) * noiseFloor) / ((T : ℝ) * gamma) := by
    rw [div_le_div_iff₀ hT_pos hTg_pos]
    nlinarith
  calc
    (∑ t ∈ Finset.range T, gSq t) / (T : ℝ)
        ≤ ((f 0 - fMin) + (T : ℝ) * noiseFloor) / ((T : ℝ) * gamma) := hdiv
    _ = (f 0 - fMin) / ((T : ℝ) * gamma) + noiseFloor / gamma := by
      have hT_ne : (T : ℝ) ≠ 0 := ne_of_gt hT_pos
      have hg_ne : gamma ≠ 0 := ne_of_gt hgamma
      field_simp [hT_ne, hg_ne]

/-- **Theorem T27a (Endogenous Phase-Slip Degradation Falsifier):**
Whenever endogenous recurrent phase slip pushes `cos(relPhase) < 0` (i.e. `|φ̄ - ψ| > π/2`)
with `A > 0`, `d1 > 0`, `r > 0`, endogenous phase-locked mixing strictly underperforms
constant mixing `alpha0`. -/
theorem endogenous_phase_slip_degradation
    (Rbar alpha0 A d0 d1 r relPhase : ℝ)
    (hA : 0 < A) (hd1 : 0 < d1) (hr : 0 < r) (hcos_neg : Real.cos relPhase < 0) :
    endogCycleAvg Rbar alpha0 A d0 d1 r relPhase < Rbar + alpha0 * d0 := by
  unfold endogCycleAvg
  have hcoef : 0 < (A * d1 / 2) * r := by positivity
  have hneg : (A * d1 / 2) * r * Real.cos relPhase < 0 :=
    mul_neg_of_pos_of_neg hcoef hcos_neg
  linarith

/-- **Theorem T27b (Closed-Loop Feedback Phase-Stability Margin):**
If synaptic learning feeds back into oscillator phase with Lipschitz sensitivity
`|phiNext - phiCur| ≤ kappaW * eta * gNorm`, and the current phase lies inside the
positive-alignment basin `|phiCur - psi| < π / 2` with step perturbation strictly within
the remaining margin `kappaW * eta * gNorm < π / 2 - |phiCur - psi|`, then the updated
phase strictly remains in the positive-alignment basin (`|phiNext - psi| < π / 2` and
`cos(phiNext - psi) > 0`). -/
theorem closed_loop_feedback_phase_margin
    (phiCur phiNext psi kappaW eta gNorm : ℝ)
    (_hbasin : |phiCur - psi| < Real.pi / 2)
    (hlip : |phiNext - phiCur| ≤ kappaW * eta * gNorm)
    (hmargin : kappaW * eta * gNorm < Real.pi / 2 - |phiCur - psi|) :
    |phiNext - psi| < Real.pi / 2 ∧ 0 < Real.cos (phiNext - psi) := by
  have htri : |phiNext - psi| ≤ |phiNext - phiCur| + |phiCur - psi| := by
    have hsplit : phiNext - psi = (phiNext - phiCur) + (phiCur - psi) := by ring
    rw [hsplit]
    exact abs_add_le (phiNext - phiCur) (phiCur - psi)
  have hnext : |phiNext - psi| < Real.pi / 2 := by linarith
  have hmem : phiNext - psi ∈ Set.Ioo (-(Real.pi / 2)) (Real.pi / 2) := by
    exact abs_lt.mp hnext
  exact ⟨hnext, Real.cos_pos_of_mem_Ioo hmem⟩

end CoupledOscillatoryStability

end

end AgsdrLean
