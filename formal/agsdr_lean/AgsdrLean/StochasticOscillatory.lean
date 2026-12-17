import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic

/-!
# AGSDR Extended Programme: Stochasticity, Curvature, Persistence, and Oscillatory Mixing

Reconciled numbering preserving committed T1--T19 in `AgsdrLean/AdaptiveMixing.lean`:
- T20 (Provisional T17): Fixed covariance decomposition & adaptive mixing covariance shift
- T21 (Provisional T18--T19): Second-order quadratic loss expansion & noise-curvature `tr(H Sigma_G)` sign
- T22 (Provisional T20): Accumulated fluctuation covariance via temporal autocovariance lags
- T23 (Provisional T21): Bounded oscillatory mixing `alpha(t) = alpha_0 + A cos(w t + phi) in [0, 1]`
- T24 (Provisional T22): Exact cycle-averaged oscillatory learning identity over `[0, 2*pi]`
- T25 (Provisional T23): Phase-dependent advantage under matched mean and amplitude
-/

namespace AgsdrLean

noncomputable section

section StochasticDispersion

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open scoped BigOperators

/-- **Theorem T20a (Fixed-Coefficient Empirical Covariance Trace Decomposition):**
For zero-mean fluctuations `eS i, eR i` (`i : Fin n`), the trace variance of `a • eS i + (1 - a) • eR i`
decomposes into `a^2 * V_S + (1 - a)^2 * V_R + 2 * a * (1 - a) * C_SR`. -/
theorem fixed_alpha_covariance_decomposition {n : ℕ} (a : ℝ) (eS eR : Fin n → E) :
    (∑ i : Fin n, ‖a • eS i + (1 - a) • eR i‖ ^ 2) =
      a ^ 2 * (∑ i : Fin n, ‖eS i‖ ^ 2) +
        (1 - a) ^ 2 * (∑ i : Fin n, ‖eR i‖ ^ 2) +
        2 * a * (1 - a) * (∑ i : Fin n, @inner ℝ E _ (eS i) (eR i)) := by
  have hpoint : ∀ i : Fin n,
      ‖a • eS i + (1 - a) • eR i‖ ^ 2 =
        a ^ 2 * ‖eS i‖ ^ 2 + (1 - a) ^ 2 * ‖eR i‖ ^ 2 +
          2 * a * (1 - a) * @inner ℝ E _ (eS i) (eR i) := by
    intro i
    rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      inner_smul_left, inner_smul_right, conj_trivial]
    nlinarith [sq_abs a, sq_abs (1 - a)]
  simp_rw [hpoint, Finset.sum_add_distrib, ← Finset.mul_sum]

/-- **Theorem T20b (Adaptive-Mixing Expectation Covariance Shift):**
When mixing weights `a : Fin n → ℝ` depend on state or instantaneous signals `d : Fin n → E`,
the ensemble average `((n : ℝ)⁻¹) • ∑ i, a i • d i` equals `(a_bar • d_bar)` plus the
exact weight-signal covariance `((n : ℝ)⁻¹) • ∑ i, (a i - a_bar) • (d i - d_bar)`,
showing why fixed-coefficient expectations cannot be reused unconditionally. -/
theorem adaptive_alpha_expectation_covariance_shift {n : ℕ} (hn : (n : ℝ) ≠ 0)
    (a : Fin n → ℝ) (d : Fin n → E) :
    let a_bar : ℝ := (n : ℝ)⁻¹ * (∑ i : Fin n, a i)
    let d_bar : E := (n : ℝ)⁻¹ • (∑ i : Fin n, d i)
    ((n : ℝ)⁻¹ • (∑ i : Fin n, a i • d i)) =
      a_bar • d_bar + ((n : ℝ)⁻¹ • (∑ i : Fin n, (a i - a_bar) • (d i - d_bar))) := by
  intro a_bar d_bar
  have h_sum_a : ∑ i : Fin n, (a i - a_bar) = 0 := by
    simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, a_bar]
    field_simp [hn]
    ring
  have h_sum_d : ∑ i : Fin n, (d i - d_bar) = 0 := by
    simp only [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [← Nat.cast_smul_eq_nsmul ℝ n d_bar, smul_smul, mul_inv_cancel₀ hn, one_smul, sub_self]
  have h_expand : ∀ i : Fin n,
      (a i - a_bar) • (d i - d_bar) =
        a i • d i - a i • d_bar - a_bar • d i + a_bar • d_bar := by
    intro i
    rw [sub_smul, smul_sub, smul_sub]
    abel
  have h_cov :
      (∑ i : Fin n, (a i - a_bar) • (d i - d_bar)) =
        (∑ i : Fin n, a i • d i) - ((∑ i : Fin n, a i) • d_bar) := by
    simp_rw [h_expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_smul,
      ← Finset.smul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    rw [nsmul_eq_mul]
    have hd_tot : (n : ℝ) • d_bar = ∑ i : Fin n, d i := by
      simp only [d_bar, smul_smul, mul_inv_cancel₀ hn, one_smul]
    rw [mul_comm (n : ℝ) a_bar, ← smul_smul a_bar (n : ℝ) d_bar, hd_tot]
    abel
  rw [h_cov, smul_sub]
  simp only [a_bar, smul_smul]
  rw [show (n : ℝ)⁻¹ * ∑ i : Fin n, a i = (∑ i : Fin n, a i) * (n : ℝ)⁻¹ by ring]
  abel

/-- Second-order Taylor remainder along `-η G` for Hessian operator `H`. -/
def quadStepLoss (g : E) (H : E →ₗ[ℝ] E) (η : ℝ) (G : E) : ℝ :=
  -η * @inner ℝ E _ g G + (η ^ 2 / 2) * @inner ℝ E _ G (H G)

/-- **Theorem T21a (Stochastic Second-Order Loss Expansion & Curvature Trace Term):**
For any symmetric linear Hessian `H` (`∀ u v, ⟨u, H v⟩ = ⟨v, H u⟩`) and zero-mean perturbations
`∑ i, eps i = 0`, averaging `quadStepLoss` over `G i = muG + eps i` yields the exact deterministic
descent/curvature value plus `(η^2 / (2n)) ∑ i ⟨eps i, H (eps i)⟩` (`tr(H Σ_G)`). -/
theorem quadratic_curvature_noise_expansion {n : ℕ} (hn : (n : ℝ) ≠ 0)
    (g : E) (H : E →ₗ[ℝ] E) (hSymm : ∀ u v : E, @inner ℝ E _ u (H v) = @inner ℝ E _ v (H u))
    (η : ℝ) (muG : E) (eps : Fin n → E) (hZeroMean : ∑ i : Fin n, eps i = 0) :
    (n : ℝ)⁻¹ * (∑ i : Fin n, quadStepLoss g H η (muG + eps i)) =
      quadStepLoss g H η muG +
        (η ^ 2 / 2) * ((n : ℝ)⁻¹ * (∑ i : Fin n, @inner ℝ E _ (eps i) (H (eps i)))) := by
  have h_pt : ∀ i : Fin n,
      quadStepLoss g H η (muG + eps i) =
        quadStepLoss g H η muG - η * @inner ℝ E _ g (eps i) +
          η ^ 2 * @inner ℝ E _ (eps i) (H muG) +
          (η ^ 2 / 2) * @inner ℝ E _ (eps i) (H (eps i)) := by
    intro i
    dsimp [quadStepLoss]
    rw [inner_add_right, map_add, inner_add_left, inner_add_right, inner_add_right, hSymm muG (eps i)]
    ring
  simp_rw [h_pt, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← inner_sum, hZeroMean,
    inner_zero_right]
  rw [show (∑ i : Fin n, @inner ℝ E _ (eps i) (H muG)) = @inner ℝ E _ (∑ i : Fin n, eps i) (H muG)
    from (sum_inner _ _ _).symm, hZeroMean, inner_zero_left]
  field_simp [hn]
  ring

/-- **Theorem T21b (Positive vs. Negative Curvature Noise Orientation):**
1. Under uniform positive curvature (`m ≥ 0`, `⟨v, H v⟩ ≥ m ‖v‖^2`), noise never lowers
   expected quadratic loss (`E[ΔL] ≥ quadStepLoss(μ_G) + (η^2 m / 2n) ∑ ‖ε_i‖^2`).
2. Conversely, if noise aligns with negative curvature directions (`∑ ⟨ε_i, H ε_i⟩ < 0`)
   with `η > 0`, stochastic updates achieve strictly lower expected loss than the
   deterministic mean update (`E[ΔL] < quadStepLoss(μ_G)`). -/
theorem positive_curvature_increases_expected_loss {n : ℕ} (hn_pos : 0 < n)
    (g : E) (H : E →ₗ[ℝ] E) (hSymm : ∀ u v : E, @inner ℝ E _ u (H v) = @inner ℝ E _ v (H u))
    (m : ℝ) (hPos : ∀ v : E, m * ‖v‖ ^ 2 ≤ @inner ℝ E _ v (H v))
    (η : ℝ) (muG : E) (eps : Fin n → E) (hZeroMean : ∑ i : Fin n, eps i = 0) :
    quadStepLoss g H η muG +
        (η ^ 2 * m / 2) * ((n : ℝ)⁻¹ * (∑ i : Fin n, ‖eps i‖ ^ 2)) ≤
      (n : ℝ)⁻¹ * (∑ i : Fin n, quadStepLoss g H η (muG + eps i)) := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn_pos)
  rw [quadratic_curvature_noise_expansion hn g H hSymm η muG eps hZeroMean]
  have hn_pos_r : (0 : ℝ) < n := Nat.cast_pos.mpr hn_pos
  have hsum : m * (∑ i : Fin n, ‖eps i‖ ^ 2) ≤ ∑ i : Fin n, @inner ℝ E _ (eps i) (H (eps i)) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hPos (eps i)
  have h1 : (n : ℝ)⁻¹ * (m * ∑ i : Fin n, ‖eps i‖ ^ 2) ≤
      (n : ℝ)⁻¹ * ∑ i : Fin n, @inner ℝ E _ (eps i) (H (eps i)) :=
    mul_le_mul_of_nonneg_left hsum (inv_nonneg.mpr hn_pos_r.le)
  have hη : 0 ≤ η ^ 2 / 2 := by positivity
  have h2 := mul_le_mul_of_nonneg_left h1 hη
  linarith [show η ^ 2 / 2 * ((n : ℝ)⁻¹ * (m * ∑ i : Fin n, ‖eps i‖ ^ 2)) =
      η ^ 2 * m / 2 * ((n : ℝ)⁻¹ * ∑ i : Fin n, ‖eps i‖ ^ 2) by ring]

theorem negative_curvature_noise_facilitates_escape {n : ℕ} (hn_pos : 0 < n)
    (g : E) (H : E →ₗ[ℝ] E) (hSymm : ∀ u v : E, @inner ℝ E _ u (H v) = @inner ℝ E _ v (H u))
    (η : ℝ) (hη : η ≠ 0) (muG : E) (eps : Fin n → E) (hZeroMean : ∑ i : Fin n, eps i = 0)
    (hNegCurv : ∑ i : Fin n, @inner ℝ E _ (eps i) (H (eps i)) < 0) :
    (n : ℝ)⁻¹ * (∑ i : Fin n, quadStepLoss g H η (muG + eps i)) < quadStepLoss g H η muG := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hn_pos)
  rw [quadratic_curvature_noise_expansion hn g H hSymm η muG eps hZeroMean]
  have hn_pos_r : (0 : ℝ) < n := Nat.cast_pos.mpr hn_pos
  have h_inv_neg : (n : ℝ)⁻¹ * ∑ i : Fin n, @inner ℝ E _ (eps i) (H (eps i)) < 0 :=
    mul_neg_of_pos_of_neg (inv_pos.mpr hn_pos_r) hNegCurv
  have hη2_pos : 0 < η ^ 2 / 2 := by positivity
  linarith [mul_neg_of_pos_of_neg hη2_pos h_inv_neg]

/-- **Theorem T22 (Accumulated Covariance under Temporally Correlated Updates):**
The squared norm of a `T`-step accumulated fluctuation decomposes exactly into the diagonal
zero-lag energy `∑_t ‖ε_t‖^2` plus twice the strictly ordered cross-lag inner products
`∑_{t < s} ⟨ε_t, ε_s⟩`. Consequently, positively autocorrelated (persistent) updates strictly
exceed independent-step variance (`> ∑_t ‖ε_t‖^2`), while negatively autocorrelated updates damp it. -/
theorem accumulated_fluctuation_autocovariance {T : ℕ} (eps : Fin T → E) :
    ‖∑ t : Fin T, eps t‖ ^ 2 =
      (∑ t : Fin T, ‖eps t‖ ^ 2) +
        2 * ∑ p ∈ (Finset.univ : Finset (Fin T × Fin T)).filter (fun p => p.1 < p.2),
          @inner ℝ E _ (eps p.1) (eps p.2) := by
  rw [norm_sq_eq_re_inner (𝕜 := ℝ)]
  simp only [RCLike.re_to_real]
  rw [inner_sum]
  simp_rw [sum_inner]
  rw [← Finset.sum_product']
  have h_comm_lhs :
      ∑ x ∈ (Finset.univ : Finset (Fin T)) ×ˢ (Finset.univ : Finset (Fin T)),
          @inner ℝ E _ (eps x.2) (eps x.1) =
        ∑ p : Fin T × Fin T, @inner ℝ E _ (eps p.1) (eps p.2) := by
    rw [Finset.univ_product_univ]
    exact Finset.sum_congr rfl fun p _ => real_inner_comm (eps p.1) (eps p.2)
  rw [h_comm_lhs]
  have hsplit :
      (Finset.univ : Finset (Fin T × Fin T)) =
        (Finset.univ.filter fun p : Fin T × Fin T => p.1 = p.2) ∪
          ((Finset.univ.filter fun p : Fin T × Fin T => p.1 < p.2) ∪
            (Finset.univ.filter fun p : Fin T × Fin T => p.2 < p.1)) := by
    ext p
    simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff]
    rcases lt_trichotomy p.1 p.2 with h | h | h
    · exact Or.inr (Or.inl h)
    · exact Or.inl h
    · exact Or.inr (Or.inr h)
  have hd1 : Disjoint
      (Finset.univ.filter fun p : Fin T × Fin T => p.1 = p.2)
      ((Finset.univ.filter fun p : Fin T × Fin T => p.1 < p.2) ∪
        (Finset.univ.filter fun p : Fin T × Fin T => p.2 < p.1)) := by
    rw [Finset.disjoint_left]
    intro p hp1 hp2
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_univ, true_and] at hp1 hp2
    rcases hp2 with hlt | hgt <;> omega
  have hd2 : Disjoint
      (Finset.univ.filter fun p : Fin T × Fin T => p.1 < p.2)
      (Finset.univ.filter fun p : Fin T × Fin T => p.2 < p.1) := by
    rw [Finset.disjoint_left]
    intro p hp1 hp2
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hp1 hp2
    omega
  conv_lhs => rw [hsplit]
  rw [Finset.sum_union hd1, Finset.sum_union hd2]
  have h_diag :
      ∑ p ∈ Finset.univ.filter (fun p : Fin T × Fin T => p.1 = p.2),
        @inner ℝ E _ (eps p.1) (eps p.2) = ∑ t : Fin T, ‖eps t‖ ^ 2 := by
    refine Finset.sum_bij (fun p _ => p.1) (fun p _ => Finset.mem_univ _)
      (fun a ha b hb heq => by
        rcases a with ⟨a1, a2⟩; rcases b with ⟨b1, b2⟩
        rw [Finset.mem_filter] at ha hb
        dsimp only at heq ha hb
        exact Prod.ext heq (ha.2.symm.trans (heq.trans hb.2)))
      (fun t _ => ⟨(t, t), Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩, rfl⟩)
      (fun p hp => by
        rw [Finset.mem_filter] at hp
        dsimp only
        rw [← hp.2, real_inner_self_eq_norm_sq])
  have h_upper :
      ∑ p ∈ Finset.univ.filter (fun p : Fin T × Fin T => p.2 < p.1),
        @inner ℝ E _ (eps p.1) (eps p.2) =
      ∑ p ∈ Finset.univ.filter (fun p : Fin T × Fin T => p.1 < p.2),
        @inner ℝ E _ (eps p.1) (eps p.2) := by
    refine Finset.sum_bij (fun p _ => (p.2, p.1))
      (fun p hp => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hp ⊢
        exact hp)
      (fun a _ b _ heq => by
        cases a; cases b; simp only [Prod.mk.injEq] at heq; exact Prod.ext heq.2 heq.1)
      (fun p hp => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hp
        exact ⟨(p.2, p.1), by simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact hp, rfl⟩)
      (fun p _ => real_inner_comm (eps p.2) (eps p.1))
  rw [h_diag, h_upper]
  ring

theorem persistent_updates_amplify_displacement {T : ℕ} (eps : Fin T → E)
    (hPosCross : 0 < ∑ p ∈ (Finset.univ : Finset (Fin T × Fin T)).filter (fun p => p.1 < p.2),
      @inner ℝ E _ (eps p.1) (eps p.2)) :
    (∑ t : Fin T, ‖eps t‖ ^ 2) < ‖∑ t : Fin T, eps t‖ ^ 2 := by
  rw [accumulated_fluctuation_autocovariance]
  linarith

end StochasticDispersion

section OscillatoryMixing

/-- **Theorem T23 (Bounded Oscillatory Mixing Preserves Admissible `[0, 1]`):**
If `0 ≤ alpha0 - |A|` and `alpha0 + |A| ≤ 1`, then `alpha0 + A * cos (omega * t + phi) ∈ [0, 1]`
for all `t, omega, phi : ℝ`. -/
def oscAlpha (alpha0 A omega phi t : ℝ) : ℝ :=
  alpha0 + A * Real.cos (omega * t + phi)

theorem oscillatory_alpha_admissible (alpha0 A omega phi t : ℝ)
    (hLow : 0 ≤ alpha0 - |A|) (hHigh : alpha0 + |A| ≤ 1) :
    0 ≤ oscAlpha alpha0 A omega phi t ∧ oscAlpha alpha0 A omega phi t ≤ 1 := by
  have hcos : |Real.cos (omega * t + phi)| ≤ 1 := Real.abs_cos_le_one _
  have hmul : |A * Real.cos (omega * t + phi)| ≤ |A| := by
    rw [abs_mul]
    nlinarith [abs_nonneg A]
  have hbd := abs_le.mp hmul
  dsimp [oscAlpha]
  constructor <;> linarith

/-- **Theorem T24 (Cycle-Averaged Oscillatory Learning Identity over `[0, 2π]`):**
For `G(θ) = R̄ + (α0 + A cos(θ + φ)) * (d0 + d1 cos(θ + ψ))`, integrating over a complete
cycle `[0, 2π]` and dividing by `2π` yields
`(2π)⁻¹ ∫_0^{2π} G(θ) dθ = R̄ + α0 d0 + (A d1 / 2) cos(φ - ψ)`. -/
theorem cycle_averaged_oscillatory_identity (Rbar alpha0 A d0 d1 phi psi : ℝ) :
    (2 * Real.pi)⁻¹ *
        ∫ theta in (0 : ℝ)..(2 * Real.pi),
          (Rbar + (alpha0 + A * Real.cos (theta + phi)) * (d0 + d1 * Real.cos (theta + psi))) =
      Rbar + alpha0 * d0 + (A * d1 / 2) * Real.cos (phi - psi) := by
  have h_eq : ∀ theta : ℝ,
      Rbar + (alpha0 + A * Real.cos (theta + phi)) * (d0 + d1 * Real.cos (theta + psi)) =
        (Rbar + alpha0 * d0) +
          A * d0 * Real.cos (theta + phi) +
          alpha0 * d1 * Real.cos (theta + psi) +
          (A * d1 / 2) * Real.cos (phi - psi) +
          (A * d1 / 2) * Real.cos (2 * theta + (phi + psi)) := by
    intro theta
    have htrig : Real.cos (theta + phi) * Real.cos (theta + psi) =
        (Real.cos (phi - psi) + Real.cos (2 * theta + (phi + psi))) / 2 := by
      have hsub : Real.cos ((theta + phi) - (theta + psi)) =
          Real.cos (theta + phi) * Real.cos (theta + psi) + Real.sin (theta + phi) * Real.sin (theta + psi) :=
        Real.cos_sub (theta + phi) (theta + psi)
      have hadd : Real.cos ((theta + phi) + (theta + psi)) =
          Real.cos (theta + phi) * Real.cos (theta + psi) - Real.sin (theta + phi) * Real.sin (theta + psi) :=
        Real.cos_add (theta + phi) (theta + psi)
      rw [show (theta + phi) - (theta + psi) = phi - psi by ring] at hsub
      rw [show (theta + phi) + (theta + psi) = 2 * theta + (phi + psi) by ring] at hadd
      linarith
    linear_combination A * d1 * htrig
  simp_rw [h_eq]
  have hi_const1 : IntervalIntegrable (fun _ : ℝ => Rbar + alpha0 * d0) MeasureTheory.volume 0 (2 * Real.pi) :=
    intervalIntegrable_const
  have hi_cos1 : IntervalIntegrable (fun theta : ℝ => A * d0 * Real.cos (theta + phi))
      MeasureTheory.volume 0 (2 * Real.pi) :=
    ((Real.continuous_cos.comp (continuous_id.add continuous_const)).const_smul (A * d0)).intervalIntegrable _ _
  have hi_cos2 : IntervalIntegrable (fun theta : ℝ => alpha0 * d1 * Real.cos (theta + psi))
      MeasureTheory.volume 0 (2 * Real.pi) :=
    ((Real.continuous_cos.comp (continuous_id.add continuous_const)).const_smul (alpha0 * d1)).intervalIntegrable _ _
  have hi_const2 : IntervalIntegrable (fun _ : ℝ => (A * d1 / 2) * Real.cos (phi - psi))
      MeasureTheory.volume 0 (2 * Real.pi) :=
    intervalIntegrable_const
  have hi_cos3 : IntervalIntegrable (fun theta : ℝ => (A * d1 / 2) * Real.cos (2 * theta + (phi + psi)))
      MeasureTheory.volume 0 (2 * Real.pi) :=
    ((Real.continuous_cos.comp ((continuous_const.mul continuous_id).add continuous_const)).const_smul
      (A * d1 / 2)).intervalIntegrable _ _
  rw [intervalIntegral.integral_add (hi_const1.add hi_cos1 |>.add hi_cos2 |>.add hi_const2) hi_cos3,
    intervalIntegral.integral_add (hi_const1.add hi_cos1 |>.add hi_cos2) hi_const2,
    intervalIntegral.integral_add (hi_const1.add hi_cos1) hi_cos2,
    intervalIntegral.integral_add hi_const1 hi_cos1]
  have hIntC1 : ∫ _theta in (0 : ℝ)..(2 * Real.pi), (Rbar + alpha0 * d0) = (2 * Real.pi) * (Rbar + alpha0 * d0) := by
    simp [intervalIntegral.integral_const, smul_eq_mul]
  have hIntC2 : ∫ _theta in (0 : ℝ)..(2 * Real.pi), ((A * d1 / 2) * Real.cos (phi - psi)) =
      (2 * Real.pi) * ((A * d1 / 2) * Real.cos (phi - psi)) := by
    simp [intervalIntegral.integral_const, smul_eq_mul]
    ring
  have hZeroShift (c : ℝ) : ∫ theta in (0 : ℝ)..(2 * Real.pi), Real.cos (theta + c) = 0 := by
    have hF : ∀ x : ℝ, HasDerivAt (fun u => Real.sin (u + c)) (Real.cos (x + c)) x := by
      intro x
      have h1 : HasDerivAt (fun u : ℝ => u + c) 1 x := (hasDerivAt_id x).add_const c
      simpa using (Real.hasDerivAt_sin (x + c)).comp x h1
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hF x)
      ((Real.continuous_cos.comp (continuous_id.add continuous_const)).intervalIntegrable _ _)]
    have hp : Real.sin (2 * Real.pi + c) = Real.sin c := by
      rw [add_comm, Real.sin_add_two_pi]
    simp [hp]
  have hZeroDouble (c : ℝ) : ∫ theta in (0 : ℝ)..(2 * Real.pi), Real.cos (2 * theta + c) = 0 := by
    have hF : ∀ x : ℝ, HasDerivAt (fun u => Real.sin (2 * u + c) / 2) (Real.cos (2 * x + c)) x := by
      intro x
      have h1 : HasDerivAt (fun u : ℝ => 2 * u + c) 2 x := by
        simpa using ((hasDerivAt_id x).const_mul 2).add_const c
      have h2 := (Real.hasDerivAt_sin (2 * x + c)).comp x h1
      convert h2.div_const 2 using 1
      ring
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hF x)
      ((Real.continuous_cos.comp ((continuous_const.mul continuous_id).add continuous_const)).intervalIntegrable _ _)]
    have hp : Real.sin (2 * (2 * Real.pi) + c) = Real.sin c := by
      rw [show 2 * (2 * Real.pi) + c = c + 2 * (2 * Real.pi) by ring]
      simpa using Real.sin_add_nat_mul_two_pi c 2
    simp [hp]
  have hI1 : ∫ theta in (0 : ℝ)..(2 * Real.pi), A * d0 * Real.cos (theta + phi) = 0 := by
    rw [intervalIntegral.integral_const_mul, hZeroShift phi, mul_zero]
  have hI2 : ∫ theta in (0 : ℝ)..(2 * Real.pi), alpha0 * d1 * Real.cos (theta + psi) = 0 := by
    rw [intervalIntegral.integral_const_mul, hZeroShift psi, mul_zero]
  have hI3 : ∫ theta in (0 : ℝ)..(2 * Real.pi), (A * d1 / 2) * Real.cos (2 * theta + (phi + psi)) = 0 := by
    rw [intervalIntegral.integral_const_mul, hZeroDouble (phi + psi), mul_zero]
  rw [hIntC1, hIntC2, hI1, hI2, hI3]
  have hpi : (2 * Real.pi : ℝ) ≠ 0 := by positivity
  field_simp [hpi]
  ring

/-- **Theorem T25 (Phase-Dependent Advantage under Matched Mean and Amplitude):**
Under matched `Rbar, alpha0, d0` and positive amplitude `A > 0, d1 > 0`:
1. In-phase modulation (`phi = psi`) strictly increases cycle-averaged directional signal
   over constant mixing (`A = 0`) by `A * d1 / 2 > 0`.
2. In-phase modulation strictly dominates anti-phase modulation (`phi = psi + π`) by `A * d1 > 0`. -/
theorem phase_dependent_learning_advantage (Rbar alpha0 A d0 d1 psi : ℝ)
    (hA : 0 < A) (hd1 : 0 < d1) :
    (Rbar + alpha0 * d0 + (A * d1 / 2) * Real.cos ((psi + Real.pi) - psi) <
      Rbar + alpha0 * d0 + (A * d1 / 2) * Real.cos (psi - psi)) ∧
    (Rbar + alpha0 * d0 <
      Rbar + alpha0 * d0 + (A * d1 / 2) * Real.cos (psi - psi)) := by
  have h_in : Real.cos (psi - psi) = 1 := by simp
  have h_anti : Real.cos ((psi + Real.pi) - psi) = -1 := by
    rw [show (psi + Real.pi) - psi = Real.pi by ring, Real.cos_pi]
  rw [h_in, h_anti]
  have hpos : 0 < A * d1 / 2 := by positivity
  constructor <;> linarith

end OscillatoryMixing

end

end AgsdrLean
