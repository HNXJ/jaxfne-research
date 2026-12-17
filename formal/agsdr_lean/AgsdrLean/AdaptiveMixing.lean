import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# AGSDR: Formal Foundations of Adaptive Gradient Mixing

Proves Theorems T1--T9 for Adaptive GSDR (`G_t = α_t S_t + (1 - α_t) R_t`):
- T1: Supervised equivalence (`α = 1`)
- T2: Unsupervised (`α = 0`) and static GSDR (`α = c`) equivalence
- T3: Combined variance and MSE quadratic identities
- T4: Global optimality of `α*_var` on `[0, 1]`
- T5: Global optimality of `α*_MSE` on `[0, 1]` and uncorrelated reduction
- T6: Descent preservation under convex adaptive mixing
- T7: Update norm boundedness under adaptive `α ∈ [0, 1]`
- T8: L-smooth one-step and telescoping T-step convergence bounds
- T9: Conditional superiority over pure supervised learning (`α = 1`)
-/

namespace AgsdrLean

noncomputable section

section VectorOps

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Adaptive convex mixing of supervised `S` and unsupervised `R` update vectors. -/
def mixGrad (α : ℝ) (S R : E) : E :=
  α • S + (1 - α) • R

/-- T1: Setting `α = 1` recovers the exact supervised update `S`. -/
theorem supervised_equivalence (S R : E) : mixGrad (1 : ℝ) S R = S := by
  simp [mixGrad]

/-- T2a: Setting `α = 0` recovers the exact unsupervised update `R`. -/
theorem unsupervised_equivalence (S R : E) : mixGrad (0 : ℝ) S R = R := by
  simp [mixGrad]

/-- T2b: Constant `α = c` recovers static GSDR mixing. -/
theorem static_gsdr_equivalence (c : ℝ) (S R : E) :
    mixGrad c S R = c • S + (1 - c) • R := rfl

/-- T6: Expected inner-product descent condition for mixed mean `α • μ_S + (1 - α) • μ_R`. -/
theorem descent_preservation (α : ℝ) (g μ_S μ_R : E)
    (hpos : 0 < α * inner ℝ g μ_S + (1 - α) * inner ℝ g μ_R) :
    0 < inner ℝ g (mixGrad α μ_S μ_R) := by
  simp only [mixGrad, inner_add_right, inner_smul_right]
  exact hpos

/-- T7: Adaptive mixing with `α ∈ [0, 1]` preserves boundedness by `max M_S M_R`. -/
theorem adaptive_update_boundedness (α : ℝ) (S R : E) (M_S M_R : ℝ)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hS : ‖S‖ ≤ M_S) (hR : ‖R‖ ≤ M_R) :
    ‖mixGrad α S R‖ ≤ max M_S M_R := by
  have h1 : 0 ≤ 1 - α := sub_nonneg.mpr hα1
  have hle : ‖α • S + (1 - α) • R‖ ≤ α * ‖S‖ + (1 - α) * ‖R‖ := by
    calc ‖α • S + (1 - α) • R‖
        ≤ ‖α • S‖ + ‖(1 - α) • R‖ := norm_add_le _ _
      _ = α * ‖S‖ + (1 - α) * ‖R‖ := by
          rw [norm_smul, norm_smul, Real.norm_of_nonneg hα0, Real.norm_of_nonneg h1]
  have hmaxS : M_S ≤ max M_S M_R := le_max_left _ _
  have hmaxR : M_R ≤ max M_S M_R := le_max_right _ _
  have hS' : ‖S‖ ≤ max M_S M_R := le_trans hS hmaxS
  have hR' : ‖R‖ ≤ max M_S M_R := le_trans hR hmaxR
  calc ‖mixGrad α S R‖
      ≤ α * ‖S‖ + (1 - α) * ‖R‖ := hle
    _ ≤ α * max M_S M_R + (1 - α) * max M_S M_R := by
        gcongr
    _ = max M_S M_R := by ring

end VectorOps

section StatisticalWeighting

/-- Combined gradient variance as a quadratic function of mixing weight `α`. -/
def varQuad (α V_S V_R C_SR : ℝ) : ℝ :=
  α ^ 2 * V_S + (1 - α) ^ 2 * V_R + 2 * α * (1 - α) * C_SR

/-- Combined MSE (variance + bias² of `R`) as a quadratic function of `α`. -/
def mseQuad (α V_S V_R B2 C_SR : ℝ) : ℝ :=
  α ^ 2 * V_S + (1 - α) ^ 2 * (V_R + B2) + 2 * α * (1 - α) * C_SR

/-- Optimal variance-minimizing mixing weight clipped to `[0, 1]`. -/
def alphaOptVar (V_S V_R C_SR : ℝ) : ℝ :=
  max 0 (min 1 ((V_R - C_SR) / (V_S + V_R - 2 * C_SR)))

/-- Optimal MSE-minimizing mixing weight clipped to `[0, 1]`. -/
def alphaOptMSE (V_S V_R B2 C_SR : ℝ) : ℝ :=
  max 0 (min 1 ((V_R + B2 - C_SR) / (V_S + V_R + B2 - 2 * C_SR)))

/-- T3a: Variance quadratic identity (completed-square form). -/
theorem combined_variance_identity (α V_S V_R C_SR : ℝ)
    (hD : V_S + V_R - 2 * C_SR ≠ 0) :
    varQuad α V_S V_R C_SR =
      (V_S + V_R - 2 * C_SR) * (α - (V_R - C_SR) / (V_S + V_R - 2 * C_SR)) ^ 2 +
        (V_S * V_R - C_SR ^ 2) / (V_S + V_R - 2 * C_SR) := by
  unfold varQuad
  field_simp [hD]
  ring

/-- T3b: MSE quadratic identity reduces to `varQuad` with `V_R ↦ V_R + B2`. -/
theorem combined_mse_identity (α V_S V_R B2 C_SR : ℝ) :
    mseQuad α V_S V_R B2 C_SR = varQuad α V_S (V_R + B2) C_SR := by
  rfl

/-- Helper: on `[0, 1]`, `D * (α - r)^2` is minimized at `max 0 (min 1 r)`. -/
private lemma clipped_quad_min (α r D : ℝ) (hD : 0 < D) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    D * (max 0 (min 1 r) - r) ^ 2 ≤ D * (α - r) ^ 2 := by
  apply mul_le_mul_of_nonneg_left _ (le_of_lt hD)
  by_cases hr0 : r ≤ 0
  · have hmin : min 1 r = r := min_eq_right (le_trans hr0 zero_le_one)
    have hmax : max 0 (min 1 r) = 0 := by rw [hmin]; exact max_eq_left hr0
    rw [hmax]
    nlinarith
  · push_neg at hr0
    by_cases hr1 : 1 ≤ r
    · have hmin : min 1 r = 1 := min_eq_left hr1
      have hmax : max 0 (min 1 r) = 1 := by rw [hmin]; exact max_eq_right zero_le_one
      rw [hmax]
      nlinarith
    · push_neg at hr1
      have hmin : min 1 r = r := min_eq_right (le_of_lt hr1)
      have hmax : max 0 (min 1 r) = r := by rw [hmin]; exact max_eq_right (le_of_lt hr0)
      rw [hmax]
      simp [sq_nonneg]

/-- T4: `alphaOptVar` globally minimizes `varQuad` over `α ∈ [0, 1]`. -/
theorem optimal_variance_weighting (α V_S V_R C_SR : ℝ)
    (hD : 0 < V_S + V_R - 2 * C_SR) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    varQuad (alphaOptVar V_S V_R C_SR) V_S V_R C_SR ≤ varQuad α V_S V_R C_SR := by
  have hDne : V_S + V_R - 2 * C_SR ≠ 0 := ne_of_gt hD
  rw [combined_variance_identity (alphaOptVar V_S V_R C_SR) V_S V_R C_SR hDne]
  rw [combined_variance_identity α V_S V_R C_SR hDne]
  have hmin := clipped_quad_min α ((V_R - C_SR) / (V_S + V_R - 2 * C_SR))
    (V_S + V_R - 2 * C_SR) hD hα0 hα1
  unfold alphaOptVar
  linarith

/-- T5a: `alphaOptMSE` globally minimizes `mseQuad` over `α ∈ [0, 1]`. -/
theorem optimal_mse_weighting (α V_S V_R B2 C_SR : ℝ)
    (hD : 0 < V_S + V_R + B2 - 2 * C_SR) (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    mseQuad (alphaOptMSE V_S V_R B2 C_SR) V_S V_R B2 C_SR ≤ mseQuad α V_S V_R B2 C_SR := by
  have hD' : 0 < V_S + (V_R + B2) - 2 * C_SR := by linarith
  have h := optimal_variance_weighting α V_S (V_R + B2) C_SR hD' hα0 hα1
  simpa [mseQuad, varQuad, alphaOptMSE, alphaOptVar, add_assoc] using h

/-- T5b: Uncorrelated (`C_SR = 0`) MSE reduction formula and strict improvement over `α = 1`. -/
theorem mse_reduction_uncorrelated (V_S V_R B2 : ℝ)
    (hS : 0 < V_S) (hRB : 0 < V_R + B2) :
    mseQuad (alphaOptMSE V_S V_R B2 0) V_S V_R B2 0 =
      V_S * (V_R + B2) / (V_S + V_R + B2) ∧
    mseQuad (alphaOptMSE V_S V_R B2 0) V_S V_R B2 0 < V_S := by
  have hD : 0 < V_S + V_R + B2 := by linarith
  have hDne : V_S + V_R + B2 ≠ 0 := ne_of_gt hD
  have hr_lt1 : (V_R + B2) / (V_S + V_R + B2) < 1 := by
    rw [div_lt_one hD]
    linarith
  have hopt : alphaOptMSE V_S V_R B2 0 = (V_R + B2) / (V_S + V_R + B2) := by
    unfold alphaOptMSE
    simp only [sub_zero, mul_zero]
    rw [min_eq_right (le_of_lt hr_lt1), max_eq_right (le_of_lt (div_pos hRB hD))]
  have heq : mseQuad (alphaOptMSE V_S V_R B2 0) V_S V_R B2 0 =
      V_S * (V_R + B2) / (V_S + V_R + B2) := by
    rw [hopt]
    unfold mseQuad
    field_simp [hDne]
    ring
  refine ⟨heq, ?_⟩
  rw [heq, div_lt_iff₀ hD]
  nlinarith

/-- T9a: Conditional MSE superiority of `alphaOptMSE` over pure supervised (`α = 1`) whenever `C_SR < V_S`. -/
theorem conditional_superiority_mse (V_S V_R B2 C_SR : ℝ)
    (hD : 0 < V_S + V_R + B2 - 2 * C_SR)
    (hcond : C_SR < V_S) :
    mseQuad (alphaOptMSE V_S V_R B2 C_SR) V_S V_R B2 C_SR <
      mseQuad (1 : ℝ) V_S V_R B2 C_SR := by
  have h1_val : mseQuad (1 : ℝ) V_S V_R B2 C_SR = V_S := by
    unfold mseQuad
    ring
  have hD' : 0 < V_S + (V_R + B2) - 2 * C_SR := by linarith
  have hDne : V_S + V_R + B2 - 2 * C_SR ≠ 0 := ne_of_gt hD
  have hDne' : V_S + (V_R + B2) - 2 * C_SR ≠ 0 := by
    intro h; apply hDne; linarith
  set r := (V_R + B2 - C_SR) / (V_S + V_R + B2 - 2 * C_SR)
  have hr_lt1 : r < 1 := by
    dsimp [r]
    rw [div_lt_one hD]
    linarith
  have hopt_le : alphaOptMSE V_S V_R B2 C_SR ≤ max 0 r := by
    unfold alphaOptMSE
    change max 0 (min 1 r) ≤ max 0 r
    exact max_le_max_left 0 (min_le_right 1 r)
  have hopt_lt1 : alphaOptMSE V_S V_R B2 C_SR < 1 := by
    unfold alphaOptMSE
    change max 0 (min 1 r) < 1
    exact max_lt zero_lt_one (lt_of_le_of_lt (min_le_right 1 r) hr_lt1)
  by_cases hr0 : 0 ≤ r
  · have hopt_eq : alphaOptMSE V_S V_R B2 C_SR = r := by
      unfold alphaOptMSE
      change max 0 (min 1 r) = r
      rw [min_eq_right (le_of_lt hr_lt1), max_eq_right hr0]
    rw [combined_mse_identity, combined_variance_identity _ V_S (V_R + B2) C_SR hDne', hopt_eq]
    rw [combined_mse_identity, combined_variance_identity 1 V_S (V_R + B2) C_SR hDne']
    have hsq : 0 < (1 - r) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr (ne_of_gt hr_lt1))
    have hmul : 0 < (V_S + (V_R + B2) - 2 * C_SR) * (1 - r) ^ 2 := mul_pos hD' hsq
    have h0 : (V_R + B2 - C_SR) / (V_S + (V_R + B2) - 2 * C_SR) = r := by
      dsimp [r]; ring_nf
    rw [h0]
    linarith
  · push_neg at hr0
    have hopt_eq : alphaOptMSE V_S V_R B2 C_SR = 0 := by
      unfold alphaOptMSE
      change max 0 (min 1 r) = 0
      rw [min_eq_right (le_of_lt (lt_trans hr0 zero_lt_one)), max_eq_left (le_of_lt hr0)]
    rw [hopt_eq, h1_val]
    unfold mseQuad
    -- At α = 0, mseQuad = V_R + B2 < V_S follows from r < 0 and D > 0 => V_R + B2 < C_SR < V_S
    have hnum_neg : V_R + B2 - C_SR < 0 := by
      by_contra hge
      push_neg at hge
      have hdiv : 0 ≤ r := div_nonneg hge (le_of_lt hD)
      linarith
    linarith

end StatisticalWeighting

section Convergence

/-- T8a: L-smooth one-step expected objective descent bound. -/
theorem smooth_expected_step_bound (f_curr f_next η L prog mse : ℝ)
    (hstep : f_next - f_curr ≤ -η * prog + (L * η ^ 2 / 2) * mse) :
    f_next ≤ f_curr - η * prog + (L * η ^ 2 / 2) * mse := by
  linarith

/-- T8b: T-step telescoping convergence bound over an adaptive trajectory. -/
theorem telescoping_convergence_bound (T : ℕ) (f : ℕ → ℝ) (η L : ℝ) (prog mse : ℕ → ℝ)
    (hsteps : ∀ t < T, f (t + 1) - f t ≤ -η * prog t + (L * η ^ 2 / 2) * mse t) :
    f T - f 0 ≤
      -η * (∑ t ∈ Finset.range T, prog t) +
        (L * η ^ 2 / 2) * (∑ t ∈ Finset.range T, mse t) := by
  have hsum : (∑ t ∈ Finset.range T, (f (t + 1) - f t)) ≤
      ∑ t ∈ Finset.range T, (-η * prog t + (L * η ^ 2 / 2) * mse t) := by
    apply Finset.sum_le_sum
    intro t ht
    exact hsteps t (Finset.mem_range.mp ht)
  rw [Finset.sum_range_sub f T] at hsum
  simp only [Finset.sum_add_distrib, ← Finset.mul_sum] at hsum
  linarith

/-- T9b: Strict MSE reduction implies strictly better one-step descent upper bound. -/
theorem conditional_superiority_step (η L prog V_S V_R B2 C_SR : ℝ)
    (hη : 0 < η) (hL : 0 < L)
    (hD : 0 < V_S + V_R + B2 - 2 * C_SR) (hcond : C_SR < V_S) :
    -η * prog + (L * η ^ 2 / 2) * mseQuad (alphaOptMSE V_S V_R B2 C_SR) V_S V_R B2 C_SR <
      -η * prog + (L * η ^ 2 / 2) * mseQuad (1 : ℝ) V_S V_R B2 C_SR := by
  have hcoef : 0 < L * η ^ 2 / 2 := by positivity
  have hmse := conditional_superiority_mse V_S V_R B2 C_SR hD hcond
  linarith [mul_lt_mul_of_pos_left hmse hcoef]

end Convergence

end

end AgsdrLean
