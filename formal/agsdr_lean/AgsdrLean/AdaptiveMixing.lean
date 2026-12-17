import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# AGSDR: Formal Foundations of Adaptive Gradient Mixing

Proves Theorems T1--T13 for Adaptive GSDR (`G_t = α_t S_t + (1 - α_t) R_t`):
- T1: Supervised equivalence (`α = 1`)
- T2: Unsupervised (`α = 0`) and static GSDR (`α = c`) equivalence
- T3: Combined variance and MSE quadratic identities
- T4: Global optimality of `α*_var` on `[0, 1]`
- T5: Global optimality of `α*_MSE` on `[0, 1]` and uncorrelated reduction
- T6: Descent preservation under convex adaptive mixing
- T7: Update norm boundedness under adaptive `α ∈ [0, 1]`
- T8: L-smooth one-step and telescoping T-step convergence bounds
- T9: Conditional superiority over pure supervised learning (`α = 1`)
- T10: AGSDR-C cosine-alignment safety gate (`α = 1` when `⟨μ_S, μ_R⟩ < 0`)
- T11: Dual-bias MSE identity and optimal weighting (`B_S2 ≠ 0`)
- T12: Layer-wise minimized MSE ≤ global minimized MSE
- T13: L-smooth descent from norm and `O(1/T)` average progress rate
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

/-- T10: AGSDR-C cosine-alignment safety gate (`α = 1` when `inner ℝ μ_S μ_R < 0`)
preserves expected descent `0 < inner ℝ g (mixGrad 1 μ_S μ_R)` whenever `0 < inner ℝ g μ_S`. -/
theorem agsdr_c_cosine_safety (g μ_S μ_R : E)
    (hS : 0 < inner ℝ g μ_S)
    (_hneg : inner ℝ μ_S μ_R < 0) :
    0 < inner ℝ g (mixGrad (1 : ℝ) μ_S μ_R) := by
  rw [supervised_equivalence]
  exact hS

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

/-- Dual-bias MSE quadratic when `S_t` also has bias `b_S` (`B_S2 = ‖b_S‖²`, `B_R2 = ‖b_R‖²`,
`C_B = ⟨b_S, b_R⟩`). -/
def mseQuadDual (α V_S B_S2 V_R B_R2 C_SR C_B : ℝ) : ℝ :=
  α ^ 2 * (V_S + B_S2) + (1 - α) ^ 2 * (V_R + B_R2) + 2 * α * (1 - α) * (C_SR + C_B)

/-- Optimal dual-bias MSE-minimizing mixing weight clipped to `[0, 1]`. -/
def alphaOptMSEDual (V_S B_S2 V_R B_R2 C_SR C_B : ℝ) : ℝ :=
  max 0 (min 1 ((V_R + B_R2 - (C_SR + C_B)) / ((V_S + B_S2) + (V_R + B_R2) - 2 * (C_SR + C_B))))

/-- T11a: Dual-bias MSE quadratic reduces to `varQuad` with `V_S ↦ V_S + B_S2`, `V_R ↦ V_R + B_R2`,
and `C_SR ↦ C_SR + C_B`. -/
theorem biased_s_mse_identity (α V_S B_S2 V_R B_R2 C_SR C_B : ℝ) :
    mseQuadDual α V_S B_S2 V_R B_R2 C_SR C_B =
      varQuad α (V_S + B_S2) (V_R + B_R2) (C_SR + C_B) := by
  rfl

/-- T11b: `alphaOptMSEDual` globally minimizes `mseQuadDual` over `α ∈ [0, 1]`. -/
theorem optimal_dual_bias_weighting (α V_S B_S2 V_R B_R2 C_SR C_B : ℝ)
    (hD : 0 < (V_S + B_S2) + (V_R + B_R2) - 2 * (C_SR + C_B))
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    mseQuadDual (alphaOptMSEDual V_S B_S2 V_R B_R2 C_SR C_B) V_S B_S2 V_R B_R2 C_SR C_B ≤
      mseQuadDual α V_S B_S2 V_R B_R2 C_SR C_B := by
  exact optimal_variance_weighting α (V_S + B_S2) (V_R + B_R2) (C_SR + C_B) hD hα0 hα1

/-- T12: Sum of layer-wise minimized MSEs is at most the MSE under any shared global `α_glob ∈ [0, 1]`. -/
theorem layerwise_mse_le_global {ι : Type*} (s : Finset ι)
    (V_S V_R B2 C_SR : ι → ℝ) (α_glob : ℝ)
    (hD : ∀ l ∈ s, 0 < V_S l + V_R l + B2 l - 2 * C_SR l)
    (hα0 : 0 ≤ α_glob) (hα1 : α_glob ≤ 1) :
    (∑ l ∈ s, mseQuad (alphaOptMSE (V_S l) (V_R l) (B2 l) (C_SR l)) (V_S l) (V_R l) (B2 l) (C_SR l)) ≤
      ∑ l ∈ s, mseQuad α_glob (V_S l) (V_R l) (B2 l) (C_SR l) := by
  apply Finset.sum_le_sum
  intro l hl
  exact optimal_mse_weighting α_glob (V_S l) (V_R l) (B2 l) (C_SR l) (hD l hl) hα0 hα1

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

/-- T13a: L-smooth one-step descent from gradient norm squared under `L * η ≤ 1`. -/
theorem lsmooth_descent_from_norm (f_curr f_next η L gnorm2 mse : ℝ)
    (hη : 0 ≤ η) (hLη : L * η ≤ 1) (hgn : 0 ≤ gnorm2)
    (hstep : f_next - f_curr ≤ -η * gnorm2 + (L * η ^ 2 / 2) * (gnorm2 + mse)) :
    f_next - f_curr ≤ -(η / 2) * gnorm2 + (L * η ^ 2 / 2) * mse := by
  have hquad : L * η ^ 2 / 2 ≤ η / 2 := by
    have hmul : L * η ^ 2 = (L * η) * η := by ring
    nlinarith
  nlinarith

/-- T13b: `O(1/T)` average progress rate derived from `telescoping_convergence_bound`. -/
theorem avg_progress_rate (T : ℕ) (f : ℕ → ℝ) (f_star η L : ℝ) (prog mse : ℕ → ℝ)
    (hT : 0 < (T : ℝ)) (hη : 0 < η) (hf : f_star ≤ f T)
    (hsteps : ∀ t < T, f (t + 1) - f t ≤ -η * prog t + (L * η ^ 2 / 2) * mse t) :
    (∑ t ∈ Finset.range T, prog t) / (T : ℝ) ≤
      (f 0 - f_star) / (η * (T : ℝ)) +
        (L * η / 2) * ((∑ t ∈ Finset.range T, mse t) / (T : ℝ)) := by
  have htel := telescoping_convergence_bound T f η L prog mse hsteps
  have hbound : η * (∑ t ∈ Finset.range T, prog t) ≤
      (f 0 - f_star) + (L * η ^ 2 / 2) * (∑ t ∈ Finset.range T, mse t) := by
    linarith
  have hηT : 0 < η * (T : ℝ) := mul_pos hη hT
  have h1 : (∑ t ∈ Finset.range T, prog t) / (T : ℝ) =
      (η * (∑ t ∈ Finset.range T, prog t)) / (η * (T : ℝ)) := by
    field_simp [ne_of_gt hη, ne_of_gt hT]
  rw [h1, div_le_iff₀ hηT]
  have h2 : ((f 0 - f_star) / (η * (T : ℝ)) +
      (L * η / 2) * ((∑ t ∈ Finset.range T, mse t) / (T : ℝ))) * (η * (T : ℝ)) =
      (f 0 - f_star) + (L * η ^ 2 / 2) * (∑ t ∈ Finset.range T, mse t) := by
    field_simp [ne_of_gt hη, ne_of_gt hT]
  linarith

end Convergence

section ConflictSeparation

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- T14a: When current-task gradient `μS` and memory-consolidation gradient `μR` have
negative inner product (`inner ℝ μS μR < 0`), setting `α = 1` (e.g., AGSDR-C's cosine gate)
gives `inner ℝ μR (mixGrad 1 μS μR) < 0`, actively violating memory retention. -/
theorem cosine_gate_violates_retention_on_conflict (μS μR : E)
    (hconf : inner ℝ μS μR < 0) :
    inner ℝ μR (mixGrad (1 : ℝ) μS μR) < 0 := by
  rw [supervised_equivalence, real_inner_comm]
  exact hconf

/-- T14b: Under beneficial knowledge-preserving conflict (`inner ℝ μS μR < 0` with `μS + μR ≠ 0`),
balanced mixing (`α = 1/2`) achieves strictly positive descent along the joint objective
`μS + μR`, even when `inner ℝ μS μR < 0` causes pure supervised (`α = 1`) to violate
retention (`T14a`). -/
theorem joint_descent_on_preserving_conflict (μS μR : E)
    (hsum_pos : 0 < inner ℝ (μS + μR) (μS + μR)) :
    0 < inner ℝ (μS + μR) (mixGrad ((1 : ℝ) / 2) μS μR) := by
  have hmix : mixGrad ((1 : ℝ) / 2) μS μR = ((1 : ℝ) / 2) • (μS + μR) := by
    simp only [mixGrad, smul_add]
    congr 1
    norm_num
  rw [hmix, inner_smul_right]
  nlinarith

/-- T14c: Exact algebraic separation between harmful conflict (opposing a single true
objective `g`, where `inner ℝ g μR ≤ 0 < inner ℝ g μS` makes `α = 1` strictly superior to `α < 1`)
and knowledge-preserving conflict (`T14b`). -/
theorem harmful_vs_preserving_conflict_separation (g μS μR : E)
    (hS : 0 < inner ℝ g μS) (hR : inner ℝ g μR ≤ 0) (α : ℝ) (_hα0 : 0 ≤ α) (hα1 : α < 1) :
    inner ℝ g (mixGrad α μS μR) < inner ℝ g μS := by
  simp only [mixGrad, inner_add_right, inner_smul_right]
  have h1 : (1 - α) * inner ℝ g μR ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (by linarith) hR
  have h2 : α * inner ℝ g μS < inner ℝ g μS := by nlinarith
  linarith

end ConflictSeparation

section InformationAndStaleness

/-- T15a: Any deterministic adaptive rule reading only identical observable statistics
`O_A = O_B` necessarily outputs identical mixing weights `α_A = α_B`. -/
theorem deterministic_rule_indistinguishable {Obs : Type*} (ctrl : Obs → ℝ)
    (O_A O_B : Obs) (hobs : O_A = O_B) :
    ctrl O_A = ctrl O_B :=
  congrArg ctrl hobs

/-- T15b: Information-limitation impossibility bound. If two indistinguishable environments
share the same observable `O_A = O_B` (forcing a common `α = ctrl O_A = ctrl O_B`), yet
differ in their MSE-optimal weights `αA* ≠ αB*` with curvature bounds `cA, cB > 0`,
then the worst-case MSE regret is strictly bounded below by `min cA cB * (αA* - αB*)^2 / 4 > 0`. -/
theorem gradient_only_impossibility_regret {Obs : Type*} (ctrl : Obs → ℝ)
    (O_A O_B : Obs) (hobs : O_A = O_B)
    (regretA regretB : ℝ → ℝ) (αA αB cA cB : ℝ)
    (hcA : 0 < cA) (hcB : 0 < cB) (hne : αA ≠ αB)
    (hquadA : ∀ a, cA * (a - αA) ^ 2 ≤ regretA a)
    (hquadB : ∀ a, cB * (a - αB) ^ 2 ≤ regretB a) :
    0 < min cA cB * ((αA - αB) ^ 2 / 4) ∧
      min cA cB * ((αA - αB) ^ 2 / 4) ≤ max (regretA (ctrl O_A)) (regretB (ctrl O_B)) := by
  have hα : ctrl O_A = ctrl O_B := congrArg ctrl hobs
  set α := ctrl O_A
  have hdiff : αA - αB ≠ 0 := sub_ne_zero.mpr hne
  have hmin_pos : 0 < min cA cB := lt_min hcA hcB
  have hsq_pos : 0 < (αA - αB) ^ 2 / 4 := by positivity
  have hbound_pos : 0 < min cA cB * ((αA - αB) ^ 2 / 4) := mul_pos hmin_pos hsq_pos
  have hsum_sq : (αA - αB) ^ 2 / 2 ≤ (α - αA) ^ 2 + (α - αB) ^ 2 := by
    have hnn : 0 ≤ (2 * α - (αA + αB)) ^ 2 := sq_nonneg _
    linarith
  have hA : min cA cB * (α - αA) ^ 2 ≤ regretA α := by
    have h1 : min cA cB ≤ cA := min_le_left cA cB
    have h2 : min cA cB * (α - αA) ^ 2 ≤ cA * (α - αA) ^ 2 :=
      mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    exact h2.trans (hquadA α)
  have hB : min cA cB * (α - αB) ^ 2 ≤ regretB (ctrl O_B) := by
    rw [← hα]
    have h1 : min cA cB ≤ cB := min_le_right cA cB
    have h2 : min cA cB * (α - αB) ^ 2 ≤ cB * (α - αB) ^ 2 :=
      mul_le_mul_of_nonneg_right h1 (sq_nonneg _)
    exact h2.trans (hquadB α)
  have havg :
      min cA cB * ((αA - αB) ^ 2 / 4) ≤
        (min cA cB * (α - αA) ^ 2 + min cA cB * (α - αB) ^ 2) / 2 := by
    have : min cA cB * ((αA - αB) ^ 2 / 4) ≤
        min cA cB * (((α - αA) ^ 2 + (α - αB) ^ 2) / 2) :=
      mul_le_mul_of_nonneg_left (by linarith) (le_of_lt hmin_pos)
    linarith
  have hmax : (regretA α + regretB (ctrl O_B)) / 2 ≤ max (regretA α) (regretB (ctrl O_B)) :=
    by linarith [le_max_left (regretA α) (regretB (ctrl O_B)),
                 le_max_right (regretA α) (regretB (ctrl O_B))]
  exact ⟨hbound_pos, havg.trans (by linarith) |>.trans hmax⟩

section Staleness

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- T16a: Two-timescale sparse auxiliary error bound: reusing cached `R - δ` with `‖δ‖ ≤ Δ`
perturbs the mixed update `mixGrad α S R` by at most `(1 - α) * Δ` for `α ∈ [0, 1]`. -/
theorem stale_mixGrad_error_bound (α : ℝ) (S R δ : E) (Δ : ℝ)
    (hα1 : α ≤ 1) (hδ : ‖δ‖ ≤ Δ) :
    ‖mixGrad α S (R - δ) - mixGrad α S R‖ ≤ (1 - α) * Δ := by
  have hdiff : mixGrad α S (R - δ) - mixGrad α S R = -(1 - α) • δ := by
    simp only [mixGrad]
    module
  rw [hdiff, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_nonneg (sub_nonneg.mpr hα1)]
  exact mul_le_mul_of_nonneg_left hδ (sub_nonneg.mpr hα1)

/-- T16b: Quadratic MSE staleness bound: `‖mixGrad α S (R - δ) - g‖^2 ≤ 2‖mixGrad α S R - g‖^2 + 2(1 - α)^2 Δ^2`. -/
theorem stale_mse_error_bound (α : ℝ) (S R δ g : E) (Δ : ℝ)
    (hα1 : α ≤ 1) (hδ : ‖δ‖ ≤ Δ) :
    ‖mixGrad α S (R - δ) - g‖ ^ 2 ≤
      2 * ‖mixGrad α S R - g‖ ^ 2 + 2 * ((1 - α) * Δ) ^ 2 := by
  have htri :
      ‖mixGrad α S (R - δ) - g‖ ≤
        ‖mixGrad α S R - g‖ + ‖mixGrad α S (R - δ) - mixGrad α S R‖ := by
    have heq :
        mixGrad α S (R - δ) - g =
          (mixGrad α S R - g) + (mixGrad α S (R - δ) - mixGrad α S R) := by
      abel
    rw [heq]
    exact norm_add_le _ _
  have hstale := stale_mixGrad_error_bound α S R δ Δ hα1 hδ
  have hcomb : ‖mixGrad α S (R - δ) - g‖ ≤ ‖mixGrad α S R - g‖ + (1 - α) * Δ := by linarith
  have hsq :
      ‖mixGrad α S (R - δ) - g‖ ^ 2 ≤ (‖mixGrad α S R - g‖ + (1 - α) * Δ) ^ 2 := by
    have hnn : 0 ≤ ‖mixGrad α S (R - δ) - g‖ := norm_nonneg _
    nlinarith
  have h2ab :
      (‖mixGrad α S R - g‖ + (1 - α) * Δ) ^ 2 ≤
        2 * ‖mixGrad α S R - g‖ ^ 2 + 2 * ((1 - α) * Δ) ^ 2 := by
    have hnn2 : 0 ≤ (‖mixGrad α S R - g‖ - (1 - α) * Δ) ^ 2 := sq_nonneg _
    linarith
  exact hsq.trans h2ab

end Staleness

section StateResolutionAndAdaptiveCompute

/-- T17a: State-augmented sufficiency (resolving T15 impossibility). When gradient
observables match (`O_A = O_B`) yet augmented state observables separate environments
(`σ_A ≠ σ_B`), there exists a controller `ctrlPlus : Obs → State → ℝ` achieving zero
minimax regret across both environments (`regretA αA = 0` and `regretB αB = 0`). -/
theorem augmented_state_distinguishes_zero_regret {Obs State : Type*} [DecidableEq State]
    (O_A O_B : Obs) (σ_A σ_B : State) (hsep : σ_A ≠ σ_B)
    (regretA regretB : ℝ → ℝ) (αA αB : ℝ)
    (hzeroA : regretA αA = 0) (hzeroB : regretB αB = 0) :
    ∃ ctrlPlus : Obs → State → ℝ,
      max (regretA (ctrlPlus O_A σ_A)) (regretB (ctrlPlus O_B σ_B)) = 0 := by
  refine ⟨fun _ s => if s = σ_A then αA else αB, ?_⟩
  have hne : σ_B ≠ σ_A := hsep.symm
  simp [hne, hzeroA, hzeroB]

/-- T17b: Necessary separation boundary. If an augmented state proxy fails to separate
environments (`σ_A = σ_B` alongside `O_A = O_B`), then any state-augmented controller still
incurs the T15 minimax regret lower bound `min cA cB * ((αA - αB)^2 / 4) > 0`. -/
theorem state_insufficiency_reverts_to_impossibility {Obs State : Type*}
    (ctrlPlus : Obs → State → ℝ) (O_A O_B : Obs) (σ_A σ_B : State)
    (hobs : O_A = O_B) (hσ : σ_A = σ_B)
    (regretA regretB : ℝ → ℝ) (αA αB cA cB : ℝ)
    (hcA : 0 < cA) (hcB : 0 < cB) (hne : αA ≠ αB)
    (hquadA : ∀ a, cA * (a - αA) ^ 2 ≤ regretA a)
    (hquadB : ∀ a, cB * (a - αB) ^ 2 ≤ regretB a) :
    0 < min cA cB * ((αA - αB) ^ 2 / 4) ∧
      min cA cB * ((αA - αB) ^ 2 / 4) ≤
        max (regretA (ctrlPlus O_A σ_A)) (regretB (ctrlPlus O_B σ_B)) := by
  let ctrlPair : (Obs × State) → ℝ := fun p => ctrlPlus p.1 p.2
  have hpair : (O_A, σ_A) = (O_B, σ_B) := Prod.ext hobs hσ
  exact gradient_only_impossibility_regret ctrlPair (O_A, σ_A) (O_B, σ_B) hpair
    regretA regretB αA αB cA cB hcA hcB hne hquadA hquadB

/-- T18: Adaptive `K_R(t)` budget invariant. Whenever the `α`-weighted drift proxy satisfies
`(1 - α) * Δ ≤ ε` (recomputation budget `ε`), cached auxiliary perturbation is uniformly
bounded by `ε` regardless of the recomputation interval `K_R`. -/
theorem adaptive_recompute_budget_invariant {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E]
    (α : ℝ) (S R δ : E) (Δ ε : ℝ)
    (hα1 : α ≤ 1) (hδ : ‖δ‖ ≤ Δ) (hbudget : (1 - α) * Δ ≤ ε) :
    ‖mixGrad α S (R - δ) - mixGrad α S R‖ ≤ ε :=
  (stale_mixGrad_error_bound α S R δ Δ hα1 hδ).trans hbudget

/-- T19: Explicit `L`-smooth MSE staleness overhead bound linking T16b to budget `ε`.
Whenever `(1 - α) * Δ ≤ ε` (e.g., enforced by an adaptive `K_R(t)` trigger), the extra
staleness term `2 * ((1 - α) * Δ)^2` in `stale_mse_error_bound` is bounded by `2 * ε^2`. -/
theorem budget_enforced_mse_staleness_bound {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E]
    (α : ℝ) (S R δ g : E) (Δ ε : ℝ)
    (hα0 : 0 ≤ 1 - α) (hα1 : α ≤ 1) (hδ : ‖δ‖ ≤ Δ)
    (hΔ0 : 0 ≤ ‖δ‖) (hbudget : (1 - α) * Δ ≤ ε) :
    ‖mixGrad α S (R - δ) - g‖ ^ 2 ≤ 2 * ‖mixGrad α S R - g‖ ^ 2 + 2 * ε ^ 2 := by
  have h0Δ : 0 ≤ Δ := hΔ0.trans hδ
  have hprod0 : 0 ≤ (1 - α) * Δ := mul_nonneg hα0 h0Δ
  have hε0 : 0 ≤ ε := hprod0.trans hbudget
  have hsq : ((1 - α) * Δ) ^ 2 ≤ ε ^ 2 := by nlinarith
  have hbase := stale_mse_error_bound α S R δ g Δ hα1 hδ
  linarith

end StateResolutionAndAdaptiveCompute

end InformationAndStaleness

end

end AgsdrLean
