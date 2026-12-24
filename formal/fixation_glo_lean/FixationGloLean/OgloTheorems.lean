import Mathlib.Tactic

/-!
# Core Mathematical Theorems for Fixation-OGLO

Formalizes four core invariants of the Fixation-OGLO architecture (`OGLO-1..4`):
1. **Theorem OGLO-1:** Linear L1 negative prediction error is blind to sharpness
   under equal total mass, whereas quadratic error strictly detects sharpness.
2. **Theorem OGLO-2:** Divisive basis normalization `x / (x + ε)` is nonnegative,
   strictly bounded by `1`, and strictly increasing for `x ≥ 0, ε > 0`.
3. **Theorem OGLO-3:** Scale-free relative-envelope ITI quenching: when signal
   amplitude decays faster than its envelope (`0 < r_a < r_e < 1`), their ratio
   decays geometrically by `(r_a / r_e)^k` and is invariant under positive rescaling.
4. **Theorem OGLO-4:** EMA IOI period learning contracts geometrically on clean
   intervals and exhibits exact negative steady-state bias `-q (T* - I_sp)` under
   spurious short-IOI contamination rate `q > 0`.
-/

namespace FixationGloLean

/-! ## 1. Theorem OGLO-1: Linear L1 Blindness vs Quadratic Sharpness -/

theorem linear_l1_blind_vs_quadratic_sharpness
    {pA pB qA qB : ℝ}
    (hsum : pA + pB = qA + qB)
    (hsharp : |qA - qB| < |pA - pB|) :
    (pA + pB) - (qA + qB) = 0 ∧
    (pA ^ 2 + pB ^ 2) - (qA ^ 2 + qB ^ 2) = ((pA - pB) ^ 2 - (qA - qB) ^ 2) / 2 ∧
    0 < (pA ^ 2 + pB ^ 2) - (qA ^ 2 + qB ^ 2) := by
  have h1 : (pA + pB) - (qA + qB) = 0 := by linarith
  have h2 : (pA ^ 2 + pB ^ 2) - (qA ^ 2 + qB ^ 2) = ((pA - pB) ^ 2 - (qA - qB) ^ 2) / 2 := by
    have hsq : (pA + pB) ^ 2 = (qA + qB) ^ 2 := by rw [hsum]
    linarith [hsq]
  have hsq_lt : (qA - qB) ^ 2 < (pA - pB) ^ 2 := by
    have ha : 0 ≤ |qA - qB| := abs_nonneg _
    have hmul : |qA - qB| ^ 2 < |pA - pB| ^ 2 := by nlinarith
    simpa [sq_abs] using hmul
  have h3 : 0 < (pA ^ 2 + pB ^ 2) - (qA ^ 2 + qB ^ 2) := by linarith
  exact ⟨h1, h2, h3⟩

/-! ## 2. Theorem OGLO-2: Divisive Basis Normalization Bounds & Monotonicity -/

noncomputable def divnorm (x ε : ℝ) : ℝ := x / (x + ε)

theorem divnorm_nonneg {x ε : ℝ} (hx : 0 ≤ x) (hε : 0 < ε) :
    0 ≤ divnorm x ε := by
  unfold divnorm
  have hden : 0 < x + ε := by linarith
  exact div_nonneg hx (le_of_lt hden)

theorem divnorm_lt_one {x ε : ℝ} (hx : 0 ≤ x) (hε : 0 < ε) :
    divnorm x ε < 1 := by
  unfold divnorm
  have hden : 0 < x + ε := by linarith
  exact (div_lt_one hden).mpr (by linarith)

theorem divnorm_strictMono {x y ε : ℝ} (hx : 0 ≤ x) (hxy : x < y) (hε : 0 < ε) :
    divnorm x ε < divnorm y ε := by
  unfold divnorm
  have hdx : 0 < x + ε := by linarith
  have hdy : 0 < y + ε := by linarith
  rw [div_lt_div_iff₀ hdx hdy]
  nlinarith

/-! ## 3. Theorem OGLO-3: Scale-Free Relative-Envelope ITI Quenching -/

def ampSeq (r_a a0 : ℝ) : ℕ → ℝ
  | 0 => a0
  | k + 1 => r_a * ampSeq r_a a0 k

def envSeq (r_a r_e a0 e0 : ℝ) : ℕ → ℝ
  | 0 => e0
  | k + 1 => r_e * envSeq r_a r_e a0 e0 k + (1 - r_e) * ampSeq r_a a0 (k + 1)

theorem ampSeq_pos {r_a a0 : ℝ} (hra : 0 < r_a) (ha0 : 0 < a0) (k : ℕ) :
    0 < ampSeq r_a a0 k := by
  induction k with
  | zero => exact ha0
  | succ k ih => exact mul_pos hra ih

theorem envSeq_ge_geom {r_a r_e a0 e0 : ℝ}
    (hra : 0 < r_a) (hre : 0 < r_e) (hre1 : r_e < 1)
    (ha0 : 0 < a0) (k : ℕ) :
    r_e ^ k * e0 ≤ envSeq r_a r_e a0 e0 k := by
  induction k with
  | zero => simp [envSeq]
  | succ k ih =>
    have hamp : 0 < ampSeq r_a a0 (k + 1) := ampSeq_pos hra ha0 (k + 1)
    have hterm : 0 ≤ (1 - r_e) * ampSeq r_a a0 (k + 1) := mul_nonneg (by linarith) (le_of_lt hamp)
    simp only [envSeq, pow_succ']
    nlinarith

theorem ampSeq_closed (r_a a0 : ℝ) (k : ℕ) :
    ampSeq r_a a0 k = r_a ^ k * a0 := by
  induction k with
  | zero => simp [ampSeq]
  | succ k ih => simp [ampSeq, ih, pow_succ', mul_assoc]

theorem relenv_iti_quench_ratio_bound {r_a r_e a0 e0 : ℝ}
    (hra : 0 < r_a) (hre : 0 < r_e) (hre1 : r_e < 1)
    (ha0 : 0 < a0) (he0 : 0 < e0) (k : ℕ) :
    ampSeq r_a a0 k / envSeq r_a r_e a0 e0 k ≤ (r_a / r_e) ^ k * (a0 / e0) := by
  have he_lo : r_e ^ k * e0 ≤ envSeq r_a r_e a0 e0 k :=
    envSeq_ge_geom hra hre hre1 ha0 k
  have hlo_pos : 0 < r_e ^ k * e0 := mul_pos (pow_pos hre k) he0
  have ha_eq : ampSeq r_a a0 k = r_a ^ k * a0 := ampSeq_closed r_a a0 k
  calc
    ampSeq r_a a0 k / envSeq r_a r_e a0 e0 k
      ≤ ampSeq r_a a0 k / (r_e ^ k * e0) :=
        div_le_div_of_nonneg_left (le_of_lt (ampSeq_pos hra ha0 k)) hlo_pos he_lo
    _ = (r_a ^ k * a0) / (r_e ^ k * e0) := by rw [ha_eq]
    _ = (r_a / r_e) ^ k * (a0 / e0) := by
        rw [div_pow]
        ring

theorem relenv_iti_quench_scale_invariant {r_a r_e a0 e0 c : ℝ}
    (hc : c ≠ 0) (k : ℕ) :
    ampSeq r_a (c * a0) k / envSeq r_a r_e (c * a0) (c * e0) k =
    ampSeq r_a a0 k / envSeq r_a r_e a0 e0 k := by
  have hamp : ∀ n, ampSeq r_a (c * a0) n = c * ampSeq r_a a0 n := by
    intro n
    induction n with
    | zero => simp [ampSeq]
    | succ n ih => simp [ampSeq, ih]; ring
  have henv : ∀ n, envSeq r_a r_e (c * a0) (c * e0) n = c * envSeq r_a r_e a0 e0 n := by
    intro n
    induction n with
    | zero => simp [envSeq]
    | succ n ih => simp [envSeq, ih, hamp (n + 1)]; ring
  rw [hamp k, henv k]
  exact mul_div_mul_left _ _ hc

/-! ## 4. Theorem OGLO-4: EMA IOI Clean Contraction & Spurious Downward Bias -/

def emaClean (η tStar t0 : ℝ) : ℕ → ℝ
  | 0 => t0
  | k + 1 => (1 - η) * emaClean η tStar t0 k + η * tStar

theorem ema_ioi_clean_contraction {η tStar t0 : ℝ}
    (hη0 : 0 < η) (hη1 : η < 1) (k : ℕ) :
    |emaClean η tStar t0 k - tStar| = (1 - η) ^ k * |t0 - tStar| := by
  have hdiff : ∀ n, emaClean η tStar t0 n - tStar = (1 - η) ^ n * (t0 - tStar) := by
    intro n
    induction n with
    | zero => simp [emaClean]
    | succ n ih =>
      simp only [emaClean, pow_succ']
      calc
        (1 - η) * emaClean η tStar t0 n + η * tStar - tStar
          = (1 - η) * (emaClean η tStar t0 n - tStar) := by ring
        _ = (1 - η) * ((1 - η) ^ n * (t0 - tStar)) := by rw [ih]
        _ = (1 - η) * (1 - η) ^ n * (t0 - tStar) := by ring
  rw [hdiff k, abs_mul, abs_of_nonneg (pow_nonneg (by linarith) k)]

theorem ema_ioi_stationary_downward_bias {q tStar iSp : ℝ}
    (hq : 0 < q) (hi : iSp < tStar) :
    ((1 - q) * tStar + q * iSp) - tStar = -q * (tStar - iSp) ∧
    ((1 - q) * tStar + q * iSp) - tStar < 0 := by
  have h1 : ((1 - q) * tStar + q * iSp) - tStar = -q * (tStar - iSp) := by ring
  have h2 : ((1 - q) * tStar + q * iSp) - tStar < 0 := by nlinarith
  exact ⟨h1, h2⟩

/-! ## 5. Theorem OGLO-5: EMA Cold-Prior Capture Boundary & First-Beat Initialization -/

theorem ema_capture_boundary_iff {η γ t0 s : ℝ}
    (hγη : γ * η < 1) :
    s ≤ γ * ((1 - η) * t0 + η * s) ↔ s ≤ (γ * (1 - η) / (1 - γ * η)) * t0 := by
  have hden : 0 < 1 - γ * η := by linarith
  constructor
  · intro h
    have hmul : s * (1 - γ * η) ≤ γ * (1 - η) * t0 := by linarith
    have hdiv : s ≤ (γ * (1 - η) * t0) / (1 - γ * η) := (le_div_iff₀ hden).mpr hmul
    calc
      s ≤ (γ * (1 - η) * t0) / (1 - γ * η) := hdiv
      _ = (γ * (1 - η) / (1 - γ * η)) * t0 := by ring
  · intro h
    have hdiv : s ≤ (γ * (1 - η) * t0) / (1 - γ * η) := by
      calc
        s ≤ (γ * (1 - η) / (1 - γ * η)) * t0 := h
        _ = (γ * (1 - η) * t0) / (1 - γ * η) := by ring
    have hmul : s * (1 - γ * η) ≤ γ * (1 - η) * t0 := (le_div_iff₀ hden).mp hdiv
    linarith

theorem ema_stage6_1p50_trapped :
    let γ : ℝ := 145 / 100
    let η : ℝ := 35 / 100
    let t0 : ℝ := 70 / 100
    let s : ℝ := 150 / 100
    γ * ((1 - η) * t0 + η * s) < s := by
  norm_num

theorem first_beat_init_captures_all {s γ : ℝ}
    (hs : 0 < s) (hγ1 : 1 < γ) (hγ2 : γ < 2) :
    s < γ * s ∧ γ * s < 2 * s := by
  constructor <;> nlinarith

/-! ## 6. Theorem OGLO-6: Causal Post-Onset Omission Window vs Symmetric Leakage -/

def symDist (φ : ℝ) : ℝ := min φ (1 - φ)

noncomputable def causalWindow (φ : ℝ) : ℝ :=
  if 0 < φ ∧ φ < 1 / 2 then 1 else 0

theorem causal_omit_kernel_separates_delay :
    (∀ φ : ℝ, symDist (1 - φ) = symDist φ) ∧
    (∀ φ : ℝ, 1 / 2 ≤ φ → causalWindow φ = 0) ∧
    (∀ φ : ℝ, 0 < φ → φ < 1 / 2 → causalWindow φ = 1) := by
  refine ⟨?_, ?_, ?_⟩
  · intro φ
    unfold symDist
    have : 1 - (1 - φ) = φ := by ring
    rw [this, min_comm]
  · intro φ hφ
    unfold causalWindow
    rw [if_neg (by intro h; linarith)]
  · intro φ h0 h1
    unfold causalWindow
    rw [if_pos ⟨h0, h1⟩]

end FixationGloLean
