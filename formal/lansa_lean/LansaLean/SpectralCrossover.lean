import Mathlib

/-!
# Nonoscillatory Two-Population Spectrolaminar Crossover and Robustness

Formalizes Theorems T6 and T7 for the two-population low-pass cortical source model:
* `nonoscillatory_spectral_crossover`: existence, uniqueness, and sign reversal of the
  crossover frequency `ω₀` without any oscillatory resonance.
* `nonoscillatory_spectral_crossover_formula`: explicit closed-form `ω₀ = √(crossoverSq As Ad τs τd)`.
* `admissibleSLRegion_nonempty`, `admissibleSLRegion_isOpen`, `admissibleSLRegion_robust`:
  the admissible parameter region is nonempty and open in `ℝ⁴`, so motif emergence is
  structurally robust under small parameter perturbations.
* `bandSLRegion`, `bandSpecific_spectral_crossover`, `bandSLRegion_nonempty`,
  `bandSLRegion_isOpen`: strengthening to arbitrary predefined `α/β` (`[0, ω_ab]`) and
  `γ` (`[ω_gm, ∞)`) frequency bands with `0 < ω_ab < ω_gm`.
-/

namespace LansaLean

/-- Nonoscillatory first-order low-pass population power spectrum
`P(ω) = A / (1 + ω^2 * τ^2)`. -/
noncomputable def spectralPower (A τ ω : ℝ) : ℝ :=
  A / (1 + ω ^ 2 * τ ^ 2)

/-- Squared crossover frequency `ω_*^2 = (Ad - As) / (As * τd^2 - Ad * τs^2)`. -/
noncomputable def crossoverSq (As Ad τs τd : ℝ) : ℝ :=
  (Ad - As) / (As * τd ^ 2 - Ad * τs ^ 2)

/-- Superficial-to-deep spectral power ratio `R(ω) = P_S(ω) / P_D(ω)`. -/
noncomputable def spectralRatio (As Ad τs τd ω : ℝ) : ℝ :=
  spectralPower As τs ω / spectralPower Ad τd ω

lemma one_add_sq_mul_sq_pos (ω τ : ℝ) : 0 < 1 + ω ^ 2 * τ ^ 2 := by
  positivity

lemma spectralPower_pos {A : ℝ} (hA : 0 < A) (τ ω : ℝ) :
    0 < spectralPower A τ ω :=
  div_pos hA (one_add_sq_mul_sq_pos ω τ)

lemma spectralPower_lt_iff {As Ad τs τd ω : ℝ}
    (hτs : 0 ≤ τs) (hτd : 0 ≤ τd) :
    spectralPower As τs ω < spectralPower Ad τd ω ↔
      As * (1 + ω ^ 2 * τd ^ 2) < Ad * (1 + ω ^ 2 * τs ^ 2) := by
  unfold spectralPower
  have hs : 0 < 1 + ω ^ 2 * τs ^ 2 := one_add_sq_mul_sq_pos ω τs
  have hd : 0 < 1 + ω ^ 2 * τd ^ 2 := one_add_sq_mul_sq_pos ω τd
  let _ := hτs
  let _ := hτd
  exact div_lt_div_iff₀ hs hd

lemma spectralPower_eq_iff {As Ad τs τd ω : ℝ} :
    spectralPower As τs ω = spectralPower Ad τd ω ↔
      As * (1 + ω ^ 2 * τd ^ 2) = Ad * (1 + ω ^ 2 * τs ^ 2) := by
  unfold spectralPower
  have hs : (1 + ω ^ 2 * τs ^ 2) ≠ 0 := (one_add_sq_mul_sq_pos ω τs).ne'
  have hd : (1 + ω ^ 2 * τd ^ 2) ≠ 0 := (one_add_sq_mul_sq_pos ω τd).ne'
  exact div_eq_div_iff hs hd

lemma spectralRatio_strictMonoOn
    {As Ad τs τd : ℝ} (hAs : 0 < As) (hAd : 0 < Ad)
    (hτs : 0 ≤ τs) (hτd : τs < τd) :
    StrictMonoOn (spectralRatio As Ad τs τd) (Set.Ici 0) := by
  intro ω₁ hω₁ ω₂ hω₂ hlt
  have hω₁' : 0 ≤ ω₁ := hω₁
  have hω₂' : 0 ≤ ω₂ := hω₂
  unfold spectralRatio spectralPower
  have hd₁ : 0 < 1 + ω₁ ^ 2 * τd ^ 2 := one_add_sq_mul_sq_pos ω₁ τd
  have hd₂ : 0 < 1 + ω₂ ^ 2 * τd ^ 2 := one_add_sq_mul_sq_pos ω₂ τd
  have hs₁ : 0 < 1 + ω₁ ^ 2 * τs ^ 2 := one_add_sq_mul_sq_pos ω₁ τs
  have hs₂ : 0 < 1 + ω₂ ^ 2 * τs ^ 2 := one_add_sq_mul_sq_pos ω₂ τs
  have hrew₁ : As / (1 + ω₁ ^ 2 * τs ^ 2) / (Ad / (1 + ω₁ ^ 2 * τd ^ 2)) =
      (As / Ad) * ((1 + ω₁ ^ 2 * τd ^ 2) / (1 + ω₁ ^ 2 * τs ^ 2)) := by
    field_simp [hAd.ne', hs₁.ne', hd₁.ne']
  have hrew₂ : As / (1 + ω₂ ^ 2 * τs ^ 2) / (Ad / (1 + ω₂ ^ 2 * τd ^ 2)) =
      (As / Ad) * ((1 + ω₂ ^ 2 * τd ^ 2) / (1 + ω₂ ^ 2 * τs ^ 2)) := by
    field_simp [hAd.ne', hs₂.ne', hd₂.ne']
  rw [hrew₁, hrew₂]
  rw [mul_lt_mul_iff_right₀ (div_pos hAs hAd)]
  have hsq : ω₁ ^ 2 < ω₂ ^ 2 := by nlinarith
  have hτsq : τs ^ 2 < τd ^ 2 := by nlinarith
  rw [div_lt_div_iff₀ hs₁ hs₂]
  nlinarith

lemma crossoverSq_pos {As Ad τs τd : ℝ}
    (hAd : As < Ad) (hcross : Ad * τs ^ 2 < As * τd ^ 2) :
    0 < crossoverSq As Ad τs τd := by
  unfold crossoverSq
  exact div_pos (sub_pos.mpr hAd) (sub_pos.mpr hcross)

/-- Explicit crossover frequency `ω₀ = √(crossoverSq As Ad τs τd)` satisfies the
crossover equality and strict sign reversal. -/
theorem nonoscillatory_spectral_crossover_formula
    (As Ad τs τd : ℝ)
    (hAd : As < Ad)
    (hτs : 0 ≤ τs)
    (hτd : τs ≤ τd)
    (hcross : Ad * τs ^ 2 < As * τd ^ 2) :
    let ω₀ := Real.sqrt (crossoverSq As Ad τs τd)
    0 < ω₀ ∧
    spectralPower As τs ω₀ = spectralPower Ad τd ω₀ ∧
    (∀ ω : ℝ, 0 ≤ ω → ω < ω₀ → spectralPower As τs ω < spectralPower Ad τd ω) ∧
    (∀ ω : ℝ, ω₀ < ω → spectralPower Ad τd ω < spectralPower As τs ω) := by
  intro ω₀
  have hcsq_pos : 0 < crossoverSq As Ad τs τd := crossoverSq_pos hAd hcross
  have hω₀_pos : 0 < ω₀ := Real.sqrt_pos.mpr hcsq_pos
  have hω₀_sq : ω₀ ^ 2 = crossoverSq As Ad τs τd := Real.sq_sqrt hcsq_pos.le
  have hdenom : As * τd ^ 2 - Ad * τs ^ 2 ≠ 0 := (sub_pos.mpr hcross).ne'
  refine ⟨hω₀_pos, ?_, ?_, ?_⟩
  · rw [spectralPower_eq_iff, hω₀_sq]
    unfold crossoverSq
    field_simp [hdenom]
    ring
  · intro ω hω0 hωlt
    rw [spectralPower_lt_iff hτs (le_trans hτs hτd)]
    have hsq : ω ^ 2 < ω₀ ^ 2 := by nlinarith
    rw [hω₀_sq] at hsq
    unfold crossoverSq at hsq
    have hlt' := (lt_div_iff₀ (sub_pos.mpr hcross)).mp hsq
    linarith
  · intro ω hωgt
    have hτd0 : 0 ≤ τd := le_trans hτs hτd
    have hs : 0 < 1 + ω ^ 2 * τs ^ 2 := one_add_sq_mul_sq_pos ω τs
    have hd : 0 < 1 + ω ^ 2 * τd ^ 2 := one_add_sq_mul_sq_pos ω τd
    unfold spectralPower
    rw [div_lt_div_iff₀ hd hs]
    have hsq : ω₀ ^ 2 < ω ^ 2 := by nlinarith
    rw [hω₀_sq] at hsq
    unfold crossoverSq at hsq
    have hlt' := (div_lt_iff₀ (sub_pos.mpr hcross)).mp hsq
    linarith

/-- **Theorem T6 (Nonoscillatory spectrolaminar crossover):**
Under `0 < As < Ad`, `0 < τs < τd`, and `Ad * τs^2 < As * τd^2`, there exists a
unique positive frequency `ω₀` where `P_S(ω₀) = P_D(ω₀)`, with deep dominance
(`P_S < P_D`) below `ω₀` and superficial dominance (`P_D < P_S`) above `ω₀`. -/
theorem nonoscillatory_spectral_crossover
    (As Ad τs τd : ℝ)
    (hAs : 0 < As)
    (hAd : As < Ad)
    (hτs : 0 < τs)
    (hτd : τs < τd)
    (hcross : Ad * τs ^ 2 < As * τd ^ 2) :
    ∃! ω₀ : ℝ,
      0 < ω₀ ∧
      spectralPower As τs ω₀ = spectralPower Ad τd ω₀ ∧
      (∀ ω : ℝ, 0 ≤ ω → ω < ω₀ → spectralPower As τs ω < spectralPower Ad τd ω) ∧
      (∀ ω : ℝ, ω₀ < ω → spectralPower Ad τd ω < spectralPower As τs ω) := by
  let _ := hAs
  let _ := hτs
  let _ := hτd
  refine ⟨Real.sqrt (crossoverSq As Ad τs τd),
    nonoscillatory_spectral_crossover_formula As Ad τs τd hAd hτs.le hτd.le hcross, ?_⟩
  intro ω₁ hω₁
  by_contra hne
  rcases lt_trichotomy ω₁ (Real.sqrt (crossoverSq As Ad τs τd)) with hlt | heq | hgt
  · have := (nonoscillatory_spectral_crossover_formula As Ad τs τd hAd hτs.le hτd.le hcross).2.2.1
      ω₁ hω₁.1.le hlt
    exact this.ne hω₁.2.1
  · exact hne heq
  · have := (nonoscillatory_spectral_crossover_formula As Ad τs τd hAd hτs.le hτd.le hcross).2.2.2 ω₁ hgt
    exact this.ne hω₁.2.1.symm

/-- Admissible two-population parameter set `Ω_SL ⊂ ℝ⁴` for `(As, Ad, τs, τd)`. -/
def admissibleSLRegion : Set (ℝ × ℝ × ℝ × ℝ) :=
  {θ | 0 < θ.1 ∧ θ.1 < θ.2.1 ∧ 0 < θ.2.2.1 ∧ θ.2.2.1 < θ.2.2.2 ∧
    θ.2.1 * θ.2.2.1 ^ 2 < θ.1 * θ.2.2.2 ^ 2}

lemma admissibleSLRegion_nonempty : admissibleSLRegion.Nonempty := by
  refine ⟨(1, 2, 1, 2), ?_⟩
  norm_num [admissibleSLRegion]

/-- **Theorem T7a:** `Ω_SL` is open in `ℝ⁴`. -/
theorem admissibleSLRegion_isOpen : IsOpen admissibleSLRegion := by
  have h1 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | 0 < θ.1} :=
    isOpen_lt continuous_const continuous_fst
  have h2 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | θ.1 < θ.2.1} :=
    isOpen_lt continuous_fst (continuous_fst.comp continuous_snd)
  have h3 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | 0 < θ.2.2.1} :=
    isOpen_lt continuous_const (continuous_fst.comp (continuous_snd.comp continuous_snd))
  have h4 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | θ.2.2.1 < θ.2.2.2} :=
    isOpen_lt (continuous_fst.comp (continuous_snd.comp continuous_snd))
      (continuous_snd.comp (continuous_snd.comp continuous_snd))
  have h5 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | θ.2.1 * θ.2.2.1 ^ 2 < θ.1 * θ.2.2.2 ^ 2} :=
    isOpen_lt
      ((continuous_fst.comp continuous_snd).mul
        ((continuous_fst.comp (continuous_snd.comp continuous_snd)).pow 2))
      (continuous_fst.mul
        ((continuous_snd.comp (continuous_snd.comp continuous_snd)).pow 2))
  simpa [admissibleSLRegion, Set.setOf_and] using
    h1.inter (h2.inter (h3.inter (h4.inter h5)))

/-- **Theorem T7b (Structural robustness):** Every parameter tuple in `Ω_SL` has an
open ball `B_ε(θ) ⊆ Ω_SL`. -/
theorem admissibleSLRegion_robust :
    ∀ θ ∈ admissibleSLRegion, ∃ ε > 0, Metric.ball θ ε ⊆ admissibleSLRegion :=
  fun θ hθ => Metric.isOpen_iff.mp admissibleSLRegion_isOpen θ hθ

/-- Band-specific admissible region `Ω_SL(ω_ab, ω_gm)` guaranteeing deep dominance
on `[0, ω_ab]` and superficial dominance on `[ω_gm, ∞)`. -/
def bandSLRegion (ω_ab ω_gm : ℝ) : Set (ℝ × ℝ × ℝ × ℝ) :=
  {θ | 0 < θ.1 ∧ θ.1 < θ.2.1 ∧ 0 < θ.2.2.1 ∧ θ.2.2.1 < θ.2.2.2 ∧
    θ.1 * (1 + ω_ab ^ 2 * θ.2.2.2 ^ 2) < θ.2.1 * (1 + ω_ab ^ 2 * θ.2.2.1 ^ 2) ∧
    θ.2.1 * (1 + ω_gm ^ 2 * θ.2.2.1 ^ 2) < θ.1 * (1 + ω_gm ^ 2 * θ.2.2.2 ^ 2)}

lemma bandSLRegion_subset_admissible {ω_ab ω_gm : ℝ} (hω_gm : 0 < ω_gm) :
    bandSLRegion ω_ab ω_gm ⊆ admissibleSLRegion := by
  intro θ hθ
  rcases hθ with ⟨hAs, hAd, hτs, hτd, _, hgm⟩
  refine ⟨hAs, hAd, hτs, hτd, ?_⟩
  have hωsq : 0 < ω_gm ^ 2 := sq_pos_of_pos hω_gm
  nlinarith

theorem bandSLRegion_isOpen (ω_ab ω_gm : ℝ) : IsOpen (bandSLRegion ω_ab ω_gm) := by
  have cAs : Continuous fun θ : ℝ × ℝ × ℝ × ℝ => θ.1 := continuous_fst
  have cAd : Continuous fun θ : ℝ × ℝ × ℝ × ℝ => θ.2.1 := continuous_fst.comp continuous_snd
  have cτs : Continuous fun θ : ℝ × ℝ × ℝ × ℝ => θ.2.2.1 :=
    continuous_fst.comp (continuous_snd.comp continuous_snd)
  have cτd : Continuous fun θ : ℝ × ℝ × ℝ × ℝ => θ.2.2.2 :=
    continuous_snd.comp (continuous_snd.comp continuous_snd)
  have h1 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | 0 < θ.1} := isOpen_lt continuous_const cAs
  have h2 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | θ.1 < θ.2.1} := isOpen_lt cAs cAd
  have h3 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | 0 < θ.2.2.1} := isOpen_lt continuous_const cτs
  have h4 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ | θ.2.2.1 < θ.2.2.2} := isOpen_lt cτs cτd
  have h5 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ |
      θ.1 * (1 + ω_ab ^ 2 * θ.2.2.2 ^ 2) < θ.2.1 * (1 + ω_ab ^ 2 * θ.2.2.1 ^ 2)} :=
    isOpen_lt
      (cAs.mul (continuous_const.add (continuous_const.mul (cτd.pow 2))))
      (cAd.mul (continuous_const.add (continuous_const.mul (cτs.pow 2))))
  have h6 : IsOpen {θ : ℝ × ℝ × ℝ × ℝ |
      θ.2.1 * (1 + ω_gm ^ 2 * θ.2.2.1 ^ 2) < θ.1 * (1 + ω_gm ^ 2 * θ.2.2.2 ^ 2)} :=
    isOpen_lt
      (cAd.mul (continuous_const.add (continuous_const.mul (cτs.pow 2))))
      (cAs.mul (continuous_const.add (continuous_const.mul (cτd.pow 2))))
  simpa [bandSLRegion, Set.setOf_and] using
    h1.inter (h2.inter (h3.inter (h4.inter (h5.inter h6))))

/-- **Theorem T7c (Band-specific nonoscillatory spectrolaminar emergence):**
For any `θ ∈ bandSLRegion ω_ab ω_gm` with `0 < ω_ab < ω_gm`, deep power dominates
across the entire `α/β` band `[0, ω_ab]`, superficial power dominates across `[ω_gm, ∞)`,
and the unique crossover frequency `ω₀` lies strictly inside `(ω_ab, ω_gm)`. -/
theorem bandSpecific_spectral_crossover
    {ω_ab ω_gm : ℝ} (hω_ab : 0 < ω_ab) (hband : ω_ab < ω_gm)
    {θ : ℝ × ℝ × ℝ × ℝ} (hθ : θ ∈ bandSLRegion ω_ab ω_gm) :
    let (As, Ad, τs, τd) := θ
    (∀ ω : ℝ, 0 ≤ ω → ω ≤ ω_ab → spectralPower As τs ω < spectralPower Ad τd ω) ∧
    (∀ ω : ℝ, ω_gm ≤ ω → spectralPower Ad τd ω < spectralPower As τs ω) ∧
    (∃! ω₀ : ℝ, ω_ab < ω₀ ∧ ω₀ < ω_gm ∧
      spectralPower As τs ω₀ = spectralPower Ad τd ω₀) := by
  rcases θ with ⟨As, Ad, τs, τd⟩
  have hω_gm : 0 < ω_gm := lt_trans hω_ab hband
  have h_adm := bandSLRegion_subset_admissible hω_gm hθ
  rcases h_adm with ⟨hAs, hAd, hτs, hτd, hcross⟩
  rcases hθ with ⟨_, _, _, _, hab, hgm⟩
  have hmain := nonoscillatory_spectral_crossover_formula As Ad τs τd hAd hτs.le hτd.le hcross
  set ω₀ := Real.sqrt (crossoverSq As Ad τs τd)
  have hab_lt : ω_ab < ω₀ := by
    by_contra hle
    push_neg at hle
    rcases eq_or_lt_of_le hle with rfl | hgt
    · have h1 := (spectralPower_eq_iff).mp hmain.2.1
      linarith
    · have h1 := hmain.2.2.2 ω_ab hgt
      have h2 := (spectralPower_lt_iff hτs.le (le_trans hτs.le hτd.le)).mpr hab
      linarith
  have hgm_gt : ω₀ < ω_gm := by
    by_contra hle
    push_neg at hle
    rcases eq_or_lt_of_le hle with rfl | hlt
    · have h1 := (spectralPower_eq_iff).mp hmain.2.1
      linarith
    · have h1 := hmain.2.2.1 ω_gm hω_gm.le hlt
      have hs : 0 < 1 + ω_gm ^ 2 * τs ^ 2 := one_add_sq_mul_sq_pos ω_gm τs
      have hd : 0 < 1 + ω_gm ^ 2 * τd ^ 2 := one_add_sq_mul_sq_pos ω_gm τd
      have h2 : spectralPower Ad τd ω_gm < spectralPower As τs ω_gm := by
        unfold spectralPower
        exact (div_lt_div_iff₀ hd hs).mpr hgm
      linarith
  refine ⟨?_, ?_, ?_⟩
  · intro ω hω0 hωle
    exact hmain.2.2.1 ω hω0 (lt_of_le_of_lt hωle hab_lt)
  · intro ω hωge
    exact hmain.2.2.2 ω (lt_of_lt_of_le hgm_gt hωge)
  · refine ⟨ω₀, ⟨hab_lt, hgm_gt, hmain.2.1⟩, ?_⟩
    intro ω₁ hω₁
    by_contra hne
    rcases lt_trichotomy ω₁ ω₀ with hlt | heq | hgt
    · have := hmain.2.2.1 ω₁ (le_trans hω_ab.le hω₁.1.le) hlt
      exact this.ne hω₁.2.2
    · exact hne heq
    · have := hmain.2.2.2 ω₁ hgt
      exact this.ne hω₁.2.2.symm

/-- For any nonempty frequency separation `0 < ω_ab < ω_gm`, `bandSLRegion ω_ab ω_gm`
is nonempty. -/
theorem bandSLRegion_nonempty
    {ω_ab ω_gm : ℝ} (hω_ab : 0 < ω_ab) (hband : ω_ab < ω_gm) :
    (bandSLRegion ω_ab ω_gm).Nonempty := by
  have hω_gm : 0 < ω_gm := lt_trans hω_ab hband
  let τs : ℝ := 1 / (2 * ω_gm)
  let τd : ℝ := 2 / ω_ab
  have hτs : 0 < τs := by positivity
  have hτd_gt : τs < τd := by
    dsimp [τs, τd]
    rw [div_lt_div_iff₀ (by positivity) hω_ab]
    nlinarith
  have hτsq : τs ^ 2 < τd ^ 2 := by nlinarith
  let lo : ℝ := (1 + ω_gm ^ 2 * τs ^ 2) / (1 + ω_gm ^ 2 * τd ^ 2)
  let hi : ℝ := (1 + ω_ab ^ 2 * τs ^ 2) / (1 + ω_ab ^ 2 * τd ^ 2)
  have hωsq : ω_ab ^ 2 < ω_gm ^ 2 := by nlinarith
  have h_lo_pos : 0 < lo := by positivity
  have h_hi_lt_one : hi < 1 := by
    dsimp [hi]
    rw [div_lt_one (one_add_sq_mul_sq_pos ω_ab τd)]
    nlinarith [sq_pos_of_pos hω_ab]
  have h_lo_lt_hi : lo < hi := by
    dsimp [lo, hi]
    rw [div_lt_div_iff₀ (one_add_sq_mul_sq_pos ω_gm τd) (one_add_sq_mul_sq_pos ω_ab τd)]
    nlinarith
  let As : ℝ := (lo + hi) / 2
  refine ⟨(As, 1, τs, τd), ?_⟩
  have hAs_pos : 0 < As := by dsimp [As]; linarith
  have hAs_lt_one : As < 1 := by dsimp [As]; linarith
  have h_lo_lt_As : lo < As := by dsimp [As]; linarith
  have h_As_lt_hi : As < hi := by dsimp [As]; linarith
  refine ⟨hAs_pos, hAs_lt_one, hτs, hτd_gt, ?_, ?_⟩
  · have h' := (lt_div_iff₀ (one_add_sq_mul_sq_pos ω_ab τd)).mp h_As_lt_hi
    simpa [one_mul] using h'
  · have h' := (div_lt_iff₀ (one_add_sq_mul_sq_pos ω_gm τd)).mp h_lo_lt_As
    simpa [one_mul] using h'

end LansaLean
