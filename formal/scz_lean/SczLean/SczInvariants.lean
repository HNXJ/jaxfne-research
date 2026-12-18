import Mathlib

namespace SczLean

/-!
# LANSA-SCZ Mathematical Invariants

Formal verification of core algebraic and statistical invariants in
`jomission/lansa_scz.py`:
1. Density-vs-strength separation (`proportional_vs_compensated_separation`,
   `rescue_duality`, `healthy_degree_mode_invariance`).
2. `Spatial-Control` 3-layer Hamilton/largest-remainder apportionment
   conservation (`spatialControl_conserves_total`, `spatialControl_floor_ge_one`).
3. DerSimonian-Laird + Hartung-Knapp-Sidik-Jonkman (HKSJ) LRR meta-analysis
   invariants (`dl_tau2_nonneg`, `i2_lt_one`, `hksj_se_ge_dl_se`, `lrr_exp_pos`).
-/

/-- Degree-scaling mode for presynaptic in-degree in the Campbell PSD model. -/
inductive DegreeMode where
  | proportional
  | compensated
  deriving DecidableEq, Repr

/-- Single-population Campbell PSD contribution with separate density (`n_pre`)
and presynaptic synaptic-strength (`s`) scaling, matching
`_compute_campbell_with_strength` in `jomission/lansa_scz.py`. -/
noncomputable def campbellPopPsd
    (n_post n_pre ref_pre k_in_ref r_pre w_base s h2_unit : ℝ)
    (mode : DegreeMode) : ℝ :=
  let k_in := match mode with
    | .proportional => k_in_ref * (n_pre / ref_pre)
    | .compensated => k_in_ref
  n_post * k_in * r_pre * (s * w_base) ^ 2 * h2_unit

/-- In the Healthy reference (`n_pre = ref_pre` with `ref_pre ≠ 0`),
proportional and compensated degree modes produce identical PSDs. -/
theorem healthy_degree_mode_invariance
    (n_post ref_pre k_in_ref r_pre w_base s h2_unit : ℝ)
    (href : ref_pre ≠ 0) :
    campbellPopPsd n_post ref_pre ref_pre k_in_ref r_pre w_base s h2_unit .proportional =
    campbellPopPsd n_post ref_pre ref_pre k_in_ref r_pre w_base s h2_unit .compensated := by
  simp [campbellPopPsd, div_self href]

/-- Whenever `n_pre ≠ ref_pre` and all biophysical factors are strictly positive,
proportional and compensated degree modes strictly separate on PSD magnitude. -/
theorem proportional_vs_compensated_separation
    (n_post n_pre ref_pre k_in_ref r_pre w_base s h2_unit : ℝ)
    (hn_post : 0 < n_post) (href : 0 < ref_pre) (hk : 0 < k_in_ref)
    (hr : 0 < r_pre) (hw : 0 < w_base) (hs : 0 < s) (hh : 0 < h2_unit)
    (hdiff : n_pre ≠ ref_pre) :
    campbellPopPsd n_post n_pre ref_pre k_in_ref r_pre w_base s h2_unit .proportional ≠
    campbellPopPsd n_post n_pre ref_pre k_in_ref r_pre w_base s h2_unit .compensated := by
  intro heq
  simp only [campbellPopPsd] at heq
  have hsw : 0 < (s * w_base) ^ 2 := sq_pos_of_pos (mul_pos hs hw)
  have hcommon : 0 < n_post * k_in_ref * r_pre * (s * w_base) ^ 2 * h2_unit := by
    positivity
  have hrearrange :
      n_post * (k_in_ref * (n_pre / ref_pre)) * r_pre * (s * w_base) ^ 2 * h2_unit =
      (n_post * k_in_ref * r_pre * (s * w_base) ^ 2 * h2_unit) * (n_pre / ref_pre) := by
    ring
  rw [hrearrange] at heq
  have hmul : (n_post * k_in_ref * r_pre * (s * w_base) ^ 2 * h2_unit) * (n_pre / ref_pre) =
      (n_post * k_in_ref * r_pre * (s * w_base) ^ 2 * h2_unit) * 1 := by
    linarith
  have hratio : n_pre / ref_pre = 1 := mul_left_cancel₀ hcommon.ne' hmul
  exact hdiff ((div_eq_one_iff_eq href.ne').mp hratio)

/-- Rescue duality in `evaluate_pfc_scz_arms`:
rescuing density (`Rescue-D`: `n_pre = ref_pre`, `s = s_scz`) equals `SCZ-F`, and
rescuing function (`Rescue-F`: `n_pre = scz_pre`, `s = 1`) equals `SCZ-D`;
furthermore, when `0 < scz_pre < ref_pre` and `0 < s_scz < 1` in proportional mode,
`SCZ-DF` is strictly below both `SCZ-D` and `SCZ-F`. -/
theorem rescue_duality
    (n_post scz_pre ref_pre k_in_ref r_pre w_base s_scz h2_unit : ℝ)
    (hn_post : 0 < n_post) (hscz : 0 < scz_pre) (href : 0 < ref_pre)
    (hk : 0 < k_in_ref) (hr : 0 < r_pre) (hw : 0 < w_base)
    (hs : 0 < s_scz) (hh : 0 < h2_unit)
    (hd_lt : scz_pre < ref_pre) (hs_lt : s_scz < 1) :
    let sczD := campbellPopPsd n_post scz_pre ref_pre k_in_ref r_pre w_base 1 h2_unit .proportional
    let sczF := campbellPopPsd n_post ref_pre ref_pre k_in_ref r_pre w_base s_scz h2_unit .proportional
    let sczDF := campbellPopPsd n_post scz_pre ref_pre k_in_ref r_pre w_base s_scz h2_unit .proportional
    let rescueD := campbellPopPsd n_post ref_pre ref_pre k_in_ref r_pre w_base s_scz h2_unit .proportional
    let rescueF := campbellPopPsd n_post scz_pre ref_pre k_in_ref r_pre w_base 1 h2_unit .proportional
    rescueD = sczF ∧ rescueF = sczD ∧ sczDF < sczD ∧ sczDF < sczF := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · simp only [campbellPopPsd]
    have hs2 : s_scz ^ 2 < 1 ^ 2 := by nlinarith
    have hcoeff : 0 < n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * w_base ^ 2 * h2_unit := by
      positivity
    have h1 :
        n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * (s_scz * w_base) ^ 2 * h2_unit =
        (n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * w_base ^ 2 * h2_unit) * s_scz ^ 2 := by
      ring
    have h2 :
        n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * (1 * w_base) ^ 2 * h2_unit =
        (n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * w_base ^ 2 * h2_unit) * 1 ^ 2 := by
      ring
    rw [h1, h2]
    exact mul_lt_mul_of_pos_left hs2 hcoeff
  · simp only [campbellPopPsd]
    have hratio : scz_pre / ref_pre < ref_pre / ref_pre := div_lt_div_of_pos_right hd_lt href
    have hcoeff : 0 < n_post * k_in_ref * r_pre * (s_scz * w_base) ^ 2 * h2_unit := by
      positivity
    have h1 :
        n_post * (k_in_ref * (scz_pre / ref_pre)) * r_pre * (s_scz * w_base) ^ 2 * h2_unit =
        (n_post * k_in_ref * r_pre * (s_scz * w_base) ^ 2 * h2_unit) * (scz_pre / ref_pre) := by
      ring
    have h2 :
        n_post * (k_in_ref * (ref_pre / ref_pre)) * r_pre * (s_scz * w_base) ^ 2 * h2_unit =
        (n_post * k_in_ref * r_pre * (s_scz * w_base) ^ 2 * h2_unit) * (ref_pre / ref_pre) := by
      ring
    rw [h1, h2]
    exact mul_lt_mul_of_pos_left hratio hcoeff

/-- 3-layer constrained Hamilton (largest-remainder) apportionment above a 1-cell/layer floor,
matching `_build_spatial_control_counts` in `jomission/lansa_scz.py`.
Given `scz_tot ≥ 3`, let `rem_tot = scz_tot - 3` and integer floors `fS, fM, fD` with
`fS + fM + fD ≤ rem_tot`. The leftover `L = rem_tot - (fS + fM + fD)` is at most `2`
when floors come from rounding down a partition of `rem_tot`, and here we distribute
`L` unit increments across `(S, M, D)` via `(bS, bM, bD)` summing to `L`. -/
def spatialControlCounts (fS fM fD bS bM bD : ℕ) : ℕ × ℕ × ℕ :=
  (1 + fS + bS, 1 + fM + bM, 1 + fD + bD)

/-- `Spatial-Control` conserves the total inhibitory cell count `scz_tot` exactly
whenever `scz_tot ≥ 3` and the largest-remainder increments sum to `rem_tot - (fS + fM + fD)`. -/
theorem spatialControl_conserves_total
    (scz_tot fS fM fD bS bM bD : ℕ)
    (htot : 3 ≤ scz_tot)
    (hfloors : fS + fM + fD ≤ scz_tot - 3)
    (hb : bS + bM + bD = (scz_tot - 3) - (fS + fM + fD)) :
    let (cS, cM, cD) := spatialControlCounts fS fM fD bS bM bD
    cS + cM + cD = scz_tot := by
  simp only [spatialControlCounts]
  omega

/-- Every layer in `Spatial-Control` receives at least 1 cell. -/
theorem spatialControl_floor_ge_one
    (fS fM fD bS bM bD : ℕ) :
    let (cS, cM, cD) := spatialControlCounts fS fM fD bS bM bD
    1 ≤ cS ∧ 1 ≤ cM ∧ 1 ≤ cD := by
  simp only [spatialControlCounts]
  omega

/-- DerSimonian-Laird heterogeneity variance `τ² = max 0 ((q - df) / max c_denom eps)`
is always non-negative. -/
theorem dl_tau2_nonneg (q df c_denom eps : ℝ) :
    0 ≤ max (0 : ℝ) ((q - df) / max c_denom eps) :=
  le_max_left 0 _

/-- Higgins' `I²` heterogeneity statistic is strictly less than `1` whenever `0 < df`. -/
theorem i2_lt_one (q df : ℝ) (hdf : 0 < df) :
    (if 0 < q then max (0 : ℝ) ((q - df) / q) else 0) < 1 := by
  split_ifs with hq
  · rw [max_lt_iff]
    refine ⟨zero_lt_one, ?_⟩
    rw [div_lt_one hq]
    linarith
  · exact zero_lt_one

/-- Hartung-Knapp-Sidik-Jonkman (HKSJ) truncated standard error
`√(max 1 (q_re / df) / w_re_sum)` is always at least the standard
DerSimonian-Laird standard error `√(1 / w_re_sum)` when `0 < w_re_sum`. -/
theorem hksj_se_ge_dl_se (q_re df w_re_sum : ℝ) (hw : 0 < w_re_sum) :
    Real.sqrt (1 / w_re_sum) ≤ Real.sqrt (max (1 : ℝ) (q_re / df) / w_re_sum) := by
  apply Real.sqrt_le_sqrt
  exact div_le_div_of_nonneg_right (le_max_left 1 _) hw.le

/-- Exponential back-transformation of any real LRR (`exp θ`) is strictly positive. -/
theorem lrr_exp_pos (θ : ℝ) : 0 < Real.exp θ :=
  Real.exp_pos θ

/-!
## 4. Exact Density–Efficacy Variance Separation (`SCZ-M1..M4` & `SCZ-M3b`, Theorems T10–T13)

Formalization of the exact biophysical law separating mean inhibitory conductance (`M = N * g`)
from structural interneuron density (`N`) and finite-sampling population coherence (`SNR(N)`).
-/

/-- Total extracellular current power for `N` neurons with synaptic weight `g`,
single-cell power `ν`, and pairwise coherent power `c`. -/
noncomputable def popCurrentPower (N g ν c : ℝ) : ℝ :=
  N * g ^ 2 * ν + N * (N - 1) * g ^ 2 * c

/-- T10: Exact decomposition of population current power into `1/N` shot-noise
excess `(M^2 / N) * (ν - c)` plus density-invariant coherent power `M^2 * c`,
where `M = N * g` is total mean conductance. -/
theorem shot_vs_coherent_decomposition
    (N g ν c : ℝ) (hN : N ≠ 0) :
    popCurrentPower N g ν c = ((N * g) ^ 2 / N) * (ν - c) + (N * g) ^ 2 * c := by
  unfold popCurrentPower
  field_simp [hN]
  ring

/-- T11: Under exact homeostatic mean-conductance compensation (`N₂ * g₂ = N₁ * g₁ = M > 0`)
with strictly lower cell density (`0 < N₂ < N₁`) and `ν > c`, structural cell loss
strictly increases total current power via the `1/N` shot-noise term. -/
theorem compensated_loss_increases_shot_power
    (N₁ g₁ N₂ g₂ ν c : ℝ)
    (hN₁ : 0 < N₁) (hN₂ : 0 < N₂) (hN_lt : N₂ < N₁)
    (hM_eq : N₂ * g₂ = N₁ * g₁) (hM_pos : 0 < N₁ * g₁)
    (hνc : c < ν) :
    popCurrentPower N₁ g₁ ν c < popCurrentPower N₂ g₂ ν c := by
  rw [shot_vs_coherent_decomposition N₁ g₁ ν c hN₁.ne',
      shot_vs_coherent_decomposition N₂ g₂ ν c hN₂.ne',
      hM_eq]
  have hM2 : 0 < (N₁ * g₁) ^ 2 := sq_pos_of_pos hM_pos
  have hdiff : 0 < ν - c := sub_pos.mpr hνc
  have hinv : (N₁ * g₁) ^ 2 / N₁ < (N₁ * g₁) ^ 2 / N₂ :=
    div_lt_div_of_pos_left hM2 hN₂ hN_lt
  have hmul : ((N₁ * g₁) ^ 2 / N₁) * (ν - c) < ((N₁ * g₁) ^ 2 / N₂) * (ν - c) :=
    mul_lt_mul_of_pos_right hinv hdiff
  linarith

/-- T12: At matched reduced mean conductance (`0.5 * N₀ * g₀`), uncompensated structural
cell loss (`0.5 * N₀, g₀`) exceeds uniform synaptic efficacy loss (`N₀, 0.5 * g₀`) in
total population current power by exactly `(1 / 4) * N₀ * g₀ ^ 2 * (ν - c) > 0` for
imperfect pairwise correlation (`c < ν`). -/
theorem uncomp_loss_exceeds_efficacy_loss_at_matched_mean
    (N₀ g₀ ν c : ℝ) (hN₀ : 0 < N₀) (hg₀ : 0 < g₀) (hνc : c < ν) :
    popCurrentPower (N₀ / 2) g₀ ν c - popCurrentPower N₀ (g₀ / 2) ν c =
      (1 / 4) * N₀ * g₀ ^ 2 * (ν - c) ∧
    popCurrentPower N₀ (g₀ / 2) ν c < popCurrentPower (N₀ / 2) g₀ ν c := by
  have heq :
      popCurrentPower (N₀ / 2) g₀ ν c - popCurrentPower N₀ (g₀ / 2) ν c =
        (1 / 4) * N₀ * g₀ ^ 2 * (ν - c) := by
    unfold popCurrentPower
    ring
  refine ⟨heq, ?_⟩
  have hdiff : 0 < ν - c := sub_pos.mpr hνc
  have hpos : 0 < (1 / 4) * N₀ * g₀ ^ 2 * (ν - c) := by positivity
  linarith

/-- T13: Finite-sampling coherence attenuation: for `N ≥ 1` imperfectly correlated neurons
with single-cell variance `v > c > 0`, the population-averaged signal-to-noise ratio
`N * c / (v + (N - 1) * c)` is strictly decreasing as `N` decreases (`1 ≤ N₂ < N₁`),
independent of synaptic weight scaling `g`. -/
theorem finite_sampling_coherence_attenuation
    (N₁ N₂ v c : ℝ)
    (hN₂ : 1 ≤ N₂) (hN_lt : N₂ < N₁) (hc : 0 < c) (hcv : c < v) :
    (N₂ * c) / (v + (N₂ - 1) * c) < (N₁ * c) / (v + (N₁ - 1) * c) := by
  have hd₂ : 0 < v + (N₂ - 1) * c := by nlinarith
  have hd₁ : 0 < v + (N₁ - 1) * c := by nlinarith
  rw [div_lt_div_iff₀ hd₂ hd₁]
  have hdiff : 0 < (N₁ - N₂) * c * (v - c) := by
    have h1 : 0 < N₁ - N₂ := sub_pos.mpr hN_lt
    have h2 : 0 < v - c := sub_pos.mpr hcv
    positivity
  linarith

end SczLean
