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

/-- Participation ratio `PR(λ) = (∑ i, λ_i)^2 / ∑ i, λ_i^2`. -/
noncomputable def participationRatio {k : ℕ} (lam : Fin k → ℝ) : ℝ :=
  (∑ i : Fin k, lam i) ^ 2 / ∑ i : Fin k, (lam i) ^ 2

/-- Number of nonzero eigenvalues `#{i | λ_i ≠ 0}`. -/
noncomputable def supportCard {k : ℕ} (lam : Fin k → ℝ) : ℕ :=
  (Finset.univ.filter (fun i : Fin k => lam i ≠ 0)).card

/-- **Theorem T8a (Participation ratio bounds):** For any nonnegative eigenvalues
`lam : Fin k → ℝ` with positive total variance `0 < ∑ i, lam i`,
`1 ≤ PR(lam) ≤ #{i | lam i ≠ 0} ≤ k`. -/
theorem participationRatio_bounds {k : ℕ} (lam : Fin k → ℝ)
    (hnonneg : ∀ i : Fin k, 0 ≤ lam i) (hpos : 0 < ∑ i : Fin k, lam i) :
    1 ≤ participationRatio lam ∧
    participationRatio lam ≤ (supportCard lam : ℝ) ∧
    supportCard lam ≤ k := by
  classical
  let s : Finset (Fin k) := Finset.univ.filter (fun i : Fin k => lam i ≠ 0)
  have hsum_eq : ∑ i : Fin k, lam i = ∑ i ∈ s, lam i := by
    rw [← Finset.sum_filter_add_sum_filter_not (Finset.univ) (fun i : Fin k => lam i ≠ 0)]
    have hzero : ∑ i ∈ Finset.univ.filter (fun i : Fin k => ¬lam i ≠ 0), lam i = 0 :=
      Finset.sum_eq_zero fun i hi => by
        simp only [Finset.mem_filter, not_not] at hi
        exact hi.2
    rw [hzero, add_zero]
  have hsq_eq : ∑ i : Fin k, (lam i) ^ 2 = ∑ i ∈ s, (lam i) ^ 2 := by
    rw [← Finset.sum_filter_add_sum_filter_not (Finset.univ) (fun i : Fin k => lam i ≠ 0)]
    have hzero : ∑ i ∈ Finset.univ.filter (fun i : Fin k => ¬lam i ≠ 0), (lam i) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i hi => by
        simp only [Finset.mem_filter, not_not] at hi
        simp [hi.2]
    rw [hzero, add_zero]
  have hsq_pos : 0 < ∑ i : Fin k, (lam i) ^ 2 := by
    have hne : s.Nonempty := by
      by_contra hempty
      rw [Finset.not_nonempty_iff_eq_empty] at hempty
      rw [hsum_eq, hempty, Finset.sum_empty] at hpos
      exact lt_irrefl 0 hpos
    rcases hne with ⟨i₀, hi₀⟩
    have hi₀_ne : lam i₀ ≠ 0 := (Finset.mem_filter.mp hi₀).2
    have hterm_pos : 0 < (lam i₀) ^ 2 := sq_pos_iff.mpr hi₀_ne
    exact lt_of_lt_of_le hterm_pos
      (Finset.single_le_sum (fun i _ => sq_nonneg (lam i)) (Finset.mem_univ i₀))
  have hsum_sq_le_sq_sum : ∑ i : Fin k, (lam i) ^ 2 ≤ (∑ i : Fin k, lam i) ^ 2 := by
    have h1 : ∑ i : Fin k, (lam i) ^ 2 =
        (∑ i : Fin k, lam i) ^ 2 -
          ∑ i : Fin k, ∑ j : Fin k, if i ≠ j then lam i * lam j else 0 := by
      have hsq_expand : (∑ i : Fin k, lam i) ^ 2 =
          ∑ i : Fin k, ∑ j : Fin k, lam i * lam j := by
        rw [sq, Finset.sum_mul]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
      have hsplit : ∑ i : Fin k, ∑ j : Fin k, lam i * lam j =
          (∑ i : Fin k, (lam i) ^ 2) +
            ∑ i : Fin k, ∑ j : Fin k, if i ≠ j then lam i * lam j else 0 := by
        have hpt : ∀ i j : Fin k,
            lam i * lam j =
              (if i = j then (lam i) ^ 2 else 0) +
              (if i ≠ j then lam i * lam j else 0) := by
          intro i j
          by_cases hij : i = j
          · subst hij; simp [sq]
          · simp [hij]
        calc
          ∑ i : Fin k, ∑ j : Fin k, lam i * lam j
            = ∑ i : Fin k, ∑ j : Fin k,
                ((if i = j then (lam i) ^ 2 else 0) +
                 (if i ≠ j then lam i * lam j else 0)) :=
                Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hpt i j
          _ = (∑ i : Fin k, ∑ j : Fin k, if i = j then (lam i) ^ 2 else 0) +
              (∑ i : Fin k, ∑ j : Fin k, if i ≠ j then lam i * lam j else 0) := by
                simp only [Finset.sum_add_distrib]
          _ = (∑ i : Fin k, (lam i) ^ 2) +
              (∑ i : Fin k, ∑ j : Fin k, if i ≠ j then lam i * lam j else 0) := by
                simp
      linarith
    have hcross_nonneg :
        0 ≤ ∑ i : Fin k, ∑ j : Fin k, if i ≠ j then lam i * lam j else 0 :=
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => by
        by_cases hij : i ≠ j
        · simp [hij, mul_nonneg (hnonneg i) (hnonneg j)]
        · simp [hij]
    linarith
  have hcs : (∑ i ∈ s, lam i) ^ 2 ≤ (s.card : ℝ) * ∑ i ∈ s, (lam i) ^ 2 :=
    sq_sum_le_card_mul_sum_sq
  have h1 : 1 ≤ participationRatio lam := by
    unfold participationRatio
    exact (one_le_div hsq_pos).mpr hsum_sq_le_sq_sum
  have h2 : participationRatio lam ≤ (supportCard lam : ℝ) := by
    unfold participationRatio supportCard
    rw [div_le_iff₀ hsq_pos]
    dsimp [s] at hcs
    rw [hsum_eq, hsq_eq]
    simpa [s, mul_comm] using hcs
  have h3 : supportCard lam ≤ k := by
    unfold supportCard
    simpa [Fintype.card_fin] using Finset.card_filter_le (Finset.univ : Finset (Fin k)) (fun i : Fin k => lam i ≠ 0)
  exact ⟨h1, h2, h3⟩

/-- **Theorem T8b (Sample-covariance rank bound):** For any stacked data matrix
`Q : Matrix (Fin N) (Fin R) ℂ` of `N` variables across `R` spectral realizations,
`rank(Q * Q†) ≤ min N R`. -/
theorem sampleCov_rank_le_min {N R : ℕ} (Q : Matrix (Fin N) (Fin R) ℂ) :
    (Q * Q.conjTranspose).rank ≤ min N R := by
  have hleft : (Q * Q.conjTranspose).rank ≤ Q.rank :=
    Matrix.rank_mul_le_left Q Q.conjTranspose
  have hN : Q.rank ≤ N := by
    unfold Matrix.rank
    simpa [Fintype.card_fin] using Submodule.finrank_le (LinearMap.range Q.mulVecLin)
  have hR : Q.rank ≤ R := by
    unfold Matrix.rank
    simpa [Fintype.card_fin] using LinearMap.finrank_range_le Q.mulVecLin
  exact le_min (le_trans hleft hN) (le_trans hleft hR)

/-- **Theorem T8 (General dimensionality bound):** For any nonzero sample covariance
`Q * Q†` of `N` variables from `R` spectral realizations whose nonnegative eigenvalues
`lam` satisfy `supportCard lam ≤ (Q * Q†).rank`,
`1 ≤ PR(lam) ≤ #{i | lam i ≠ 0} ≤ rank(Q * Q†) ≤ min N R`. -/
theorem sampleCov_dimensionality_bound {N R k : ℕ}
    (Q : Matrix (Fin N) (Fin R) ℂ) (lam : Fin k → ℝ)
    (hnonneg : ∀ i : Fin k, 0 ≤ lam i) (hpos : 0 < ∑ i : Fin k, lam i)
    (hsupp : supportCard lam ≤ (Q * Q.conjTranspose).rank) :
    1 ≤ participationRatio lam ∧
    participationRatio lam ≤ (supportCard lam : ℝ) ∧
    (supportCard lam : ℝ) ≤ ((Q * Q.conjTranspose).rank : ℝ) ∧
    (Q * Q.conjTranspose).rank ≤ min N R ∧
    participationRatio lam ≤ (min N R : ℝ) := by
  have hpr := participationRatio_bounds lam hnonneg hpos
  have hrank := sampleCov_rank_le_min Q
  have hsuppR : (supportCard lam : ℝ) ≤ ((Q * Q.conjTranspose).rank : ℝ) := by exact_mod_cast hsupp
  have hrankR : ((Q * Q.conjTranspose).rank : ℝ) ≤ (min N R : ℝ) := by exact_mod_cast hrank
  refine ⟨hpr.1, hpr.2.1, hsuppR, hrank, le_trans hpr.2.1 (le_trans hsuppR hrankR)⟩

/-! ### Dipolar Two-Channel Phase-Interference Law (Theorems T9–T12) -/

/-- Cross-component extracellular power between two synaptic channels with real spatial
transfer weights `k₁, k₂`, cross-spectral magnitude `r`, and phase cosine `cφ = cos(φ)`. -/
def twoChannelCross (k₁ k₂ r cφ : ℝ) : ℝ :=
  2 * k₁ * k₂ * r * cφ

/-- Total extracellular power of two synaptic channels with self-powers `s₁, s₂`. -/
def twoChannelPower (k₁ k₂ s₁ s₂ r cφ : ℝ) : ℝ :=
  k₁ ^ 2 * s₁ + k₂ ^ 2 * s₂ + twoChannelCross k₁ k₂ r cφ

/-- **Theorem T9 (Opposite-dipole constructive interference iff anti-phase):**
When two compartments form an opposite extracellular dipole (`k₁ * k₂ < 0`, e.g.,
perisomatic PV vs apical SST) with nonzero coherence (`0 < r`), cross-component
interference is strictly constructive (`0 < twoChannelCross`) iff the currents are
anti-phase (`cφ < 0`). -/
theorem opposite_dipole_constructive_iff_antiphase
    (k₁ k₂ r cφ : ℝ) (hdip : k₁ * k₂ < 0) (hr : 0 < r) :
    0 < twoChannelCross k₁ k₂ r cφ ↔ cφ < 0 := by
  unfold twoChannelCross
  have hneg : 2 * k₁ * k₂ * r < 0 := by nlinarith
  constructor
  · intro hpos
    nlinarith
  · intro hlt
    nlinarith

/-- **Theorem T10 (Opposite-dipole destructive interference iff in-phase):**
Under an opposite extracellular dipole (`k₁ * k₂ < 0`) with nonzero coherence (`0 < r`),
cross-component interference is strictly destructive (`twoChannelCross < 0`) iff the
currents are in-phase (`0 < cφ`). -/
theorem opposite_dipole_destructive_iff_inphase
    (k₁ k₂ r cφ : ℝ) (hdip : k₁ * k₂ < 0) (hr : 0 < r) :
    twoChannelCross k₁ k₂ r cφ < 0 ↔ 0 < cφ := by
  unfold twoChannelCross
  have hneg : 2 * k₁ * k₂ * r < 0 := by nlinarith
  constructor
  · intro hlt
    nlinarith
  · intro hpos
    nlinarith

/-- **Theorem T11 (Same-sign dipole constructive interference iff in-phase):**
When two compartments share the same extracellular dipole polarity (`0 < k₁ * k₂`)
with nonzero coherence (`0 < r`), cross-component interference is strictly constructive
iff the currents are in-phase (`0 < cφ`). -/
theorem same_dipole_constructive_iff_inphase
    (k₁ k₂ r cφ : ℝ) (hdip : 0 < k₁ * k₂) (hr : 0 < r) :
    0 < twoChannelCross k₁ k₂ r cφ ↔ 0 < cφ := by
  unfold twoChannelCross
  have hpos : 0 < 2 * k₁ * k₂ * r := by nlinarith
  constructor
  · intro hlt
    nlinarith
  · intro hc
    nlinarith

/-- **Theorem T12 (Dipolar band-contrast amplification):**
If an opposite-dipole pair (`k₁ * k₂ < 0`) is anti-phase in θ (`cφ_θ < 0`) and in-phase
in α/β (`0 < cφ_ab`), then cross-component interference strictly amplifies the θ/(α/β)
power ratio above the independent-channel baseline `P_ind_θ / P_ind_ab`. -/
theorem dipolar_band_contrast_amplification
    (k₁ k₂ r_θ r_ab cφ_θ cφ_ab P_ind_θ P_ind_ab : ℝ)
    (hdip : k₁ * k₂ < 0) (hrθ : 0 < r_θ) (hrab : 0 < r_ab)
    (hcθ : cφ_θ < 0) (hcab : 0 < cφ_ab)
    (hPθ : 0 < P_ind_θ) (hPab : 0 < P_ind_ab)
    (hPab_tot : 0 < P_ind_ab + twoChannelCross k₁ k₂ r_ab cφ_ab) :
    P_ind_θ / P_ind_ab <
      (P_ind_θ + twoChannelCross k₁ k₂ r_θ cφ_θ) /
      (P_ind_ab + twoChannelCross k₁ k₂ r_ab cφ_ab) := by
  have hcross_θ : 0 < twoChannelCross k₁ k₂ r_θ cφ_θ :=
    (opposite_dipole_constructive_iff_antiphase k₁ k₂ r_θ cφ_θ hdip hrθ).mpr hcθ
  have hcross_ab : twoChannelCross k₁ k₂ r_ab cφ_ab < 0 :=
    (opposite_dipole_destructive_iff_inphase k₁ k₂ r_ab cφ_ab hdip hrab).mpr hcab
  rw [div_lt_div_iff₀ hPab hPab_tot]
  nlinarith

/-! ### Complex Hermitian Observation-Operator Generalization (Theorems T13–T14) -/

/-- **Theorem T13 (Exact complex Hermitian two-channel operator expansion):**
For any two complex projected channel fields `φ₁ φ₂ : Fin R → ℂ` (e.g.,
`φ_a r = (K_a† q_a(r))` across `R` spectral realizations), total extracellular power
expands exactly into the two diagonal powers plus `2 * Re(∑ r, φ₁ r * star (φ₂ r))`. -/
theorem operator_two_channel_hermitian_expansion {R : ℕ} (φ₁ φ₂ : Fin R → ℂ) :
    (∑ r : Fin R, ‖φ₁ r + φ₂ r‖ ^ 2) =
      (∑ r : Fin R, ‖φ₁ r‖ ^ 2) +
      (∑ r : Fin R, ‖φ₂ r‖ ^ 2) +
      2 * (∑ r : Fin R, (φ₁ r * star (φ₂ r)).re) := by
  have hterm : ∀ r : Fin R,
      ‖φ₁ r + φ₂ r‖ ^ 2 =
        ‖φ₁ r‖ ^ 2 + ‖φ₂ r‖ ^ 2 + 2 * (φ₁ r * star (φ₂ r)).re := by
    intro r
    rw [Complex.sq_norm, Complex.sq_norm, Complex.sq_norm]
    simp only [Complex.normSq_apply, Complex.add_re, Complex.add_im,
      Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.mul_sum]

/-- **Theorem T14 (Operator cross-interference Cauchy–Schwarz bound):**
For any two complex projected channel fields `φ₁ φ₂ : Fin R → ℂ`, the squared real
cross-power `(∑ r, (φ₁ r * star (φ₂ r)).re)^2` is bounded above by the product of the
two diagonal channel powers `(∑ r, ‖φ₁ r‖^2) * (∑ r, ‖φ₂ r‖^2)`. -/
theorem operator_cross_interference_cauchy_schwarz {R : ℕ} (φ₁ φ₂ : Fin R → ℂ) :
    (∑ r : Fin R, (φ₁ r * star (φ₂ r)).re) ^ 2 ≤
      (∑ r : Fin R, ‖φ₁ r‖ ^ 2) * (∑ r : Fin R, ‖φ₂ r‖ ^ 2) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin R))
    (fun r => ‖φ₁ r‖) (fun r => ‖φ₂ r‖)
  have hle : |∑ r : Fin R, (φ₁ r * star (φ₂ r)).re| ≤
      ∑ r : Fin R, ‖φ₁ r‖ * ‖φ₂ r‖ := by
    calc |∑ r : Fin R, (φ₁ r * star (φ₂ r)).re|
        ≤ ∑ r : Fin R, |(φ₁ r * star (φ₂ r)).re| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ r : Fin R, ‖φ₁ r * star (φ₂ r)‖ :=
          Finset.sum_le_sum (fun r _ => Complex.abs_re_le_norm _)
      _ = ∑ r : Fin R, ‖φ₁ r‖ * ‖φ₂ r‖ := by
          refine Finset.sum_congr rfl (fun r _ => ?_)
          rw [norm_mul, norm_star]
  have hnonneg : 0 ≤ ∑ r : Fin R, ‖φ₁ r‖ * ‖φ₂ r‖ :=
    Finset.sum_nonneg (fun r _ => mul_nonneg (norm_nonneg _) (norm_nonneg _))
  have hsq : (∑ r : Fin R, (φ₁ r * star (φ₂ r)).re) ^ 2 ≤
      (∑ r : Fin R, ‖φ₁ r‖ * ‖φ₂ r‖) ^ 2 := by
    rw [← sq_abs (∑ r : Fin R, (φ₁ r * star (φ₂ r)).re)]
    exact sq_le_sq' (by linarith [abs_nonneg (∑ r : Fin R, (φ₁ r * star (φ₂ r)).re)]) hle
  exact le_trans hsq hcs

end LansaLean
