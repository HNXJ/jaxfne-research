import Mathlib

/-!
# Spectral Positivity, Layer Partition, Modal Projection, and Density Invariance

Formalizes Theorems T1–T5 for the finite-dimensional cortical current-covariance and
Campbell observation framework:
* `quadraticForm_nonneg_of_posSemidef` (T1): `Re(k† S k) ≥ 0` for Hermitian PSD `S`.
* `covariance_layer_partition` (T2): `P = P_self + P_within + P_between`.
* `modal_projection_identity`, `modal_nullspace_invisibility`,
  `modal_observability_dominance` (T3): `k† (∑ m, λ_m u_m u_m†) k = ∑ m, λ_m ‖k† u_m‖^2`.
* `independent_source_additivity` (T4): diagonal `S` reduces to `∑ i, S_ii ‖k_i‖^2`.
* `normalized_density_scaling_invariance` (T5): uniform scaling `ν_i ↦ c * ν_i` (`c > 0`)
  leaves column-normalized spectral maps strictly invariant.
* `uniform_correlation_scaling` (T5b): `N` equal-power sources with pairwise coherence `ρ`
  yield `N * P₀ * (1 + (N - 1) * ρ)`.
-/

namespace LansaLean

open scoped BigOperators ComplexConjugate ComplexOrder Matrix

/-- Complex quadratic form `k† S k = ∑ i, ∑ j, conj(k i) * S i j * k j`. -/
noncomputable def quadForm {n : ℕ} (k : Fin n → ℂ) (S : Matrix (Fin n) (Fin n) ℂ) : ℂ :=
  ∑ i : Fin n, ∑ j : Fin n, star (k i) * S i j * k j

/-- **Theorem T1 (Spectral positivity):** For any Hermitian positive-semidefinite matrix `S`,
`0 ≤ (quadForm k S).re` and `(quadForm k S).im = 0`. -/
theorem quadraticForm_nonneg_of_posSemidef {n : ℕ}
    {S : Matrix (Fin n) (Fin n) ℂ} (hS : S.PosSemidef) (k : Fin n → ℂ) :
    0 ≤ (quadForm k S).re ∧ (quadForm k S).im = 0 := by
  have h0 : 0 ≤ star k ⬝ᵥ S *ᵥ k := hS.dotProduct_mulVec_nonneg k
  have heq : quadForm k S = star k ⬝ᵥ S *ᵥ k := by
    unfold quadForm
    simp [dotProduct, Matrix.mulVec, Finset.mul_sum, mul_assoc]
  rw [heq]
  exact ⟨(Complex.nonneg_iff.mp h0).1, (Complex.nonneg_iff.mp h0).2.symm⟩

/-- **Theorem T2 (Covariance layer partition):**
For any partition of sources into layers `layer : Fin n → Fin L`, the quadratic form
decomposes exactly into single-cell auto-power (`P_self`), within-layer cross-power
(`P_within`), and between-layer cross-power (`P_between`). -/
theorem covariance_layer_partition {n L : ℕ}
    (layer : Fin n → Fin L) (k : Fin n → ℂ) (S : Matrix (Fin n) (Fin n) ℂ) :
    let P_self : ℂ := ∑ i : Fin n, star (k i) * S i i * k i
    let P_within : ℂ :=
      ∑ i : Fin n, ∑ j : Fin n,
        if i ≠ j ∧ layer i = layer j then star (k i) * S i j * k j else 0
    let P_between : ℂ :=
      ∑ i : Fin n, ∑ j : Fin n,
        if layer i ≠ layer j then star (k i) * S i j * k j else 0
    quadForm k S = P_self + P_within + P_between := by
  intro P_self P_within P_between
  unfold quadForm
  dsimp [P_self, P_within, P_between]
  have hsplit : ∀ i j : Fin n,
      star (k i) * S i j * k j =
        (if i = j then star (k i) * S i j * k j else 0) +
        (if i ≠ j ∧ layer i = layer j then star (k i) * S i j * k j else 0) +
        (if layer i ≠ layer j then star (k i) * S i j * k j else 0) := by
    intro i j
    by_cases hij : i = j
    · subst hij
      simp
    · by_cases hlay : layer i = layer j <;> simp [hij, hlay]
  calc
    ∑ i : Fin n, ∑ j : Fin n, star (k i) * S i j * k j
      = ∑ i : Fin n, ∑ j : Fin n,
          ((if i = j then star (k i) * S i j * k j else 0) +
           (if i ≠ j ∧ layer i = layer j then star (k i) * S i j * k j else 0) +
           (if layer i ≠ layer j then star (k i) * S i j * k j else 0)) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hsplit i j
    _ = (∑ i : Fin n, ∑ j : Fin n, if i = j then star (k i) * S i j * k j else 0) +
        (∑ i : Fin n, ∑ j : Fin n,
          if i ≠ j ∧ layer i = layer j then star (k i) * S i j * k j else 0) +
        (∑ i : Fin n, ∑ j : Fin n,
          if layer i ≠ layer j then star (k i) * S i j * k j else 0) := by
            simp only [Finset.sum_add_distrib]
    _ = (∑ i : Fin n, star (k i) * S i i * k i) + P_within + P_between := by
            simp only [Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
            rfl

/-- Complex inner product `k† u = ∑ i, conj(k i) * u i`. -/
noncomputable def modeOverlap {n : ℕ} (k u : Fin n → ℂ) : ℂ :=
  ∑ i : Fin n, star (k i) * u i

/-- **Theorem T3 (Modal projection identity):**
For any spectral expansion `S = ∑ m, λ_m * u_m u_m†`, the quadratic form equals
`∑ m, (λ_m : ℂ) * ‖k† u_m‖^2`. -/
theorem modal_projection_identity {n M : ℕ}
    (lam : Fin M → ℝ) (u : Fin M → Fin n → ℂ) (k : Fin n → ℂ) :
    let S : Matrix (Fin n) (Fin n) ℂ :=
      fun i j => ∑ m : Fin M, (lam m : ℂ) * u m i * star (u m j)
    quadForm k S = ∑ m : Fin M, (lam m : ℂ) * ((‖modeOverlap k (u m)‖ : ℂ) ^ 2) := by
  intro S
  have hnorm : ∀ m : Fin M,
      ((‖modeOverlap k (u m)‖ : ℂ) ^ 2) =
        modeOverlap k (u m) * star (modeOverlap k (u m)) := by
    intro m
    have hmc := Complex.mul_conj (modeOverlap k (u m))
    rw [Complex.normSq_eq_norm_sq] at hmc
    simpa [Complex.star_def] using hmc.symm
  have hterm : ∀ m : Fin M,
      (lam m : ℂ) * (modeOverlap k (u m) * star (modeOverlap k (u m))) =
        ∑ i : Fin n, ∑ j : Fin n, star (k i) * ((lam m : ℂ) * u m i * star (u m j)) * k j := by
    intro m
    unfold modeOverlap
    simp only [star_sum, star_mul, star_star, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  calc
    quadForm k S
      = ∑ i : Fin n, ∑ j : Fin n, ∑ m : Fin M,
          star (k i) * ((lam m : ℂ) * u m i * star (u m j)) * k j := by
            unfold quadForm
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            simp [S, Finset.mul_sum, Finset.sum_mul]
    _ = ∑ i : Fin n, ∑ m : Fin M, ∑ j : Fin n,
          star (k i) * ((lam m : ℂ) * u m i * star (u m j)) * k j :=
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ m : Fin M, ∑ i : Fin n, ∑ j : Fin n,
          star (k i) * ((lam m : ℂ) * u m i * star (u m j)) * k j :=
            Finset.sum_comm
    _ = ∑ m : Fin M, (lam m : ℂ) * (modeOverlap k (u m) * star (modeOverlap k (u m))) := by
            refine Finset.sum_congr rfl fun m _ => (hterm m).symm
    _ = ∑ m : Fin M, (lam m : ℂ) * ((‖modeOverlap k (u m)‖ : ℂ) ^ 2) := by
            refine Finset.sum_congr rfl fun m _ => by rw [hnorm m]

/-- **Theorem T3b (Nullspace invisibility):** A mode orthogonal to `k` (`modeOverlap k u = 0`)
contributes zero power regardless of its eigenvalue `λ`. -/
theorem modal_nullspace_invisibility {n : ℕ}
    (lam : ℝ) (u k : Fin n → ℂ) (hnull : modeOverlap k u = 0) :
    (lam : ℂ) * ((‖modeOverlap k u‖ : ℂ) ^ 2) = 0 := by
  simp [hnull]

/-- **Theorem T3c (Observability dominance via nullspace alignment):**
If a strong mode `u₁` lies in the nullspace of `k` (`modeOverlap k u₁ = 0`) while a
weaker mode `u₂` (`0 < lam₂ < lam₁`) has nonzero alignment (`modeOverlap k u₂ ≠ 0`),
then `u₂` strictly dominates `u₁` in extracellular LFP power. -/
theorem modal_observability_dominance_of_null {n : ℕ}
    (lam₁ lam₂ : ℝ) (hlam₂ : 0 < lam₂) (u₁ u₂ k : Fin n → ℂ)
    (hnull₁ : modeOverlap k u₁ = 0) (halign₂ : modeOverlap k u₂ ≠ 0) :
    lam₁ * (‖modeOverlap k u₁‖ ^ 2) < lam₂ * (‖modeOverlap k u₂‖ ^ 2) := by
  have h0 : lam₁ * (‖modeOverlap k u₁‖ ^ 2) = 0 := by simp [hnull₁]
  have hpos : 0 < ‖modeOverlap k u₂‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr halign₂)
  rw [h0]
  exact mul_pos hlam₂ hpos

/-- **Theorem T3d (Constructive 2D observability dominance):** There exist modes
`u₁, u₂` and an observation vector `k` in `ℂ²` such that for every `0 < lam₂ < lam₁`,
the weaker intracellular mode `u₂` yields strictly greater extracellular power. -/
theorem modal_observability_dominance_exists :
    ∃ (u₁ u₂ k : Fin 2 → ℂ),
      ∀ lam₁ lam₂ : ℝ, 0 < lam₂ → lam₂ < lam₁ →
        lam₁ * (‖modeOverlap k u₁‖ ^ 2) < lam₂ * (‖modeOverlap k u₂‖ ^ 2) := by
  let u₁ : Fin 2 → ℂ := ![1, 0]
  let u₂ : Fin 2 → ℂ := ![0, 1]
  let k : Fin 2 → ℂ := ![0, 1]
  refine ⟨u₁, u₂, k, fun lam₁ lam₂ hlam₂ _ => ?_⟩
  have h1 : modeOverlap k u₁ = 0 := by
    simp [modeOverlap, Fin.sum_univ_two, u₁, k]
  have h2 : modeOverlap k u₂ = 1 := by
    simp [modeOverlap, Fin.sum_univ_two, u₂, k]
  simp [h1, h2, hlam₂]

/-- **Theorem T4 (Independent-source additivity):** When all off-diagonal cross-spectra
vanish (`i ≠ j → S i j = 0`), the quadratic form reduces to the incoherent sum of
individual source power contributions `∑ i, S i i * ‖k i‖^2`. -/
theorem independent_source_additivity {n : ℕ}
    (k : Fin n → ℂ) (S : Matrix (Fin n) (Fin n) ℂ)
    (hdiag : ∀ i j : Fin n, i ≠ j → S i j = 0) :
    quadForm k S = ∑ i : Fin n, S i i * ((‖k i‖ : ℂ) ^ 2) := by
  unfold quadForm
  have hrow : ∀ i : Fin n,
      (∑ j : Fin n, star (k i) * S i j * k j) = S i i * ((‖k i‖ : ℂ) ^ 2) := by
    intro i
    have hsingle : ∀ j : Fin n,
        star (k i) * S i j * k j = if j = i then star (k i) * S i i * k i else 0 := by
      intro j
      by_cases hji : j = i
      · subst hji; simp
      · simp [hji, hdiag i j (Ne.symm hji)]
    calc
      ∑ j : Fin n, star (k i) * S i j * k j
        = ∑ j : Fin n, if j = i then star (k i) * S i i * k i else 0 :=
            Finset.sum_congr rfl fun j _ => hsingle j
      _ = star (k i) * S i i * k i := by simp
      _ = S i i * (k i * star (k i)) := by ring
      _ = S i i * ((‖k i‖ : ℂ) ^ 2) := by
            have hk := Complex.mul_conj (k i)
            rw [Complex.normSq_eq_norm_sq] at hk
            simpa [Complex.star_def] using congrArg (fun z => S i i * z) hk
  exact Finset.sum_congr rfl fun i _ => hrow i

/-- Independent-source Campbell power at depth `z` and frequency `ω`:
`P_φ(z, ω) = ∑ i, ν_i * Ksq_i(z)`. -/
noncomputable def campbellPower {n Z : ℕ} (nu : Fin n → ℝ) (Ksq : Fin Z → Fin n → ℝ) (z : Fin Z) : ℝ :=
  ∑ i : Fin n, nu i * Ksq z i

/-- **Theorem T5 (Normalized density-scaling invariance):**
Scaling all source densities or firing rates uniformly by `c > 0` scales both
`campbellPower` and its column maximum `sup' z'` by `c`, leaving the actual
column-normalized spectrolaminar map `P(z) / max_{z'} P(z')` strictly invariant. -/
theorem normalized_density_scaling_invariance {n Z : ℕ}
    (hZ : (Finset.univ : Finset (Fin Z)).Nonempty)
    (nu : Fin n → ℝ) (Ksq : Fin Z → Fin n → ℝ)
    (c : ℝ) (hc : 0 < c) (z : Fin Z) :
    let nu_scaled : Fin n → ℝ := fun i => c * nu i
    let P_max := Finset.univ.sup' hZ (fun z' => campbellPower nu Ksq z')
    let P_max_scaled := Finset.univ.sup' hZ (fun z' => campbellPower nu_scaled Ksq z')
    P_max_scaled = c * P_max ∧
    campbellPower nu_scaled Ksq z / P_max_scaled = campbellPower nu Ksq z / P_max := by
  intro nu_scaled P_max P_max_scaled
  have hscale : ∀ z' : Fin Z, campbellPower nu_scaled Ksq z' = c * campbellPower nu Ksq z' := by
    intro z'
    unfold campbellPower nu_scaled
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  have hsup : P_max_scaled = c * P_max := by
    dsimp [P_max_scaled, P_max]
    apply le_antisymm
    · exact Finset.sup'_le hZ _ fun z' hz' => by
        rw [hscale z']
        exact mul_le_mul_of_nonneg_left (Finset.le_sup' (fun w => campbellPower nu Ksq w) hz') hc.le
    · obtain ⟨z0, hz0, hz0max⟩ := Finset.exists_mem_eq_sup' hZ (fun w => campbellPower nu Ksq w)
      rw [hz0max, ← hscale z0]
      exact Finset.le_sup' (fun w => campbellPower nu_scaled Ksq w) hz0
  refine ⟨hsup, ?_⟩
  rw [hscale z, hsup]
  exact mul_div_mul_left _ _ hc.ne'

/-- **Theorem T5b (Coherent vs. incoherent population scaling):**
For `N` equal-power sources (`S_ii = P₀`, `S_ij = ρ * P₀` for `i ≠ j`) with unit
projection (`k_i = 1`), total power equals `N * P₀ * (1 + (N - 1) * ρ)`. -/
theorem uniform_correlation_scaling (N : ℕ) (P₀ ρ : ℂ) :
    let k : Fin N → ℂ := fun _ => 1
    let S : Matrix (Fin N) (Fin N) ℂ := fun i j => if i = j then P₀ else ρ * P₀
    quadForm k S = (N : ℂ) * P₀ * (1 + ((N : ℂ) - 1) * ρ) := by
  intro k S
  unfold quadForm
  have hrow : ∀ i : Fin N,
      (∑ j : Fin N, star (k i) * S i j * k j) = P₀ + ((N : ℂ) - 1) * (ρ * P₀) := by
    intro i
    have hsplit : ∀ j : Fin N,
        star (k i) * S i j * k j = (ρ * P₀) + (if j = i then P₀ - ρ * P₀ else 0) := by
      intro j
      by_cases hji : j = i
      · subst hji; simp [k, S]
      · have hij : i ≠ j := Ne.symm hji
        simp [k, S, hij, hji]
    calc
      ∑ j : Fin N, star (k i) * S i j * k j
        = ∑ j : Fin N, ((ρ * P₀) + (if j = i then P₀ - ρ * P₀ else 0)) :=
            Finset.sum_congr rfl fun j _ => hsplit j
      _ = (N : ℂ) * (ρ * P₀) + (P₀ - ρ * P₀) := by
            simp [Finset.sum_add_distrib]
      _ = P₀ + ((N : ℂ) - 1) * (ρ * P₀) := by ring
  calc
    ∑ i : Fin N, ∑ j : Fin N, star (k i) * S i j * k j
      = ∑ _i : Fin N, (P₀ + ((N : ℂ) - 1) * (ρ * P₀)) :=
          Finset.sum_congr rfl fun i _ => hrow i
    _ = (N : ℂ) * (P₀ + ((N : ℂ) - 1) * (ρ * P₀)) := by
          simp only [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]
    _ = (N : ℂ) * P₀ * (1 + ((N : ℂ) - 1) * ρ) := by ring

end LansaLean
