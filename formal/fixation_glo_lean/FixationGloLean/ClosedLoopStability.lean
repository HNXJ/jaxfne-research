import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-!
# Closed-Loop Stability, Plasticity Invariance, and Decoupling for Fixation-GLO

Formalizes four core invariants of the three-area Fixation-GLO architecture:
1. Closed-loop damped PD active fixation plant Lyapunov energy nonnegativity,
   zero-characterization, and dissipation (`m, k_p, k_d > 0`, `β ≥ 0`).
2. `W_pred` predictive transition plasticity box invariance (`W ∈ [0, W_max]`)
   and contraction under fixed pre/post slow traces.
3. Visual–mechanical decoupling (`k_v = 0`) guaranteeing identical neural input
   and iterated state trajectories across arbitrary fixation trajectories.
4. Exact exponential decay factor positivity and stability (`0 < exp(-dt/tau) ≤ 1`)
   contrasted with forward-Euler step-size limits (`1 - dt/tau > 0 ↔ dt < tau`).
-/

namespace FixationGloLean

/-! ## 1. Closed-Loop PD + Damping Plant Lyapunov Stability -/

/-- Total mechanical + PD potential Lyapunov energy `V(x, v) = ½ m v² + ½ k_p x²`. -/
noncomputable def lyapunovEnergy (m k_p x v : ℝ) : ℝ :=
  (1 / 2 : ℝ) * m * v ^ 2 + (1 / 2 : ℝ) * k_p * x ^ 2

/-- Time derivative of `V(x, v)` along `ẋ = v`, `m v̇ = -k_p x - (k_d + β) v`. -/
noncomputable def lyapunovDeriv (k_d β v : ℝ) : ℝ :=
  -(k_d + β) * v ^ 2

theorem lyapunovEnergy_nonneg {m k_p : ℝ} (hm : 0 < m) (hkp : 0 < k_p) (x v : ℝ) :
    0 ≤ lyapunovEnergy m k_p x v := by
  unfold lyapunovEnergy
  positivity

theorem lyapunovEnergy_eq_zero_iff {m k_p : ℝ} (hm : 0 < m) (hkp : 0 < k_p) (x v : ℝ) :
    lyapunovEnergy m k_p x v = 0 ↔ x = 0 ∧ v = 0 := by
  unfold lyapunovEnergy
  constructor
  · intro h
    have hv2 : 0 ≤ (1 / 2 : ℝ) * m * v ^ 2 := by positivity
    have hx2 : 0 ≤ (1 / 2 : ℝ) * k_p * x ^ 2 := by positivity
    have h1 : (1 / 2 : ℝ) * m * v ^ 2 = 0 := by linarith
    have h2 : (1 / 2 : ℝ) * k_p * x ^ 2 = 0 := by linarith
    have hv : v = 0 := by
      have : v ^ 2 = 0 := by nlinarith
      exact sq_eq_zero_iff.mp this
    have hx : x = 0 := by
      have : x ^ 2 = 0 := by nlinarith
      exact sq_eq_zero_iff.mp this
    exact ⟨hx, hv⟩
  · rintro ⟨rfl, rfl⟩
    ring

/-- Algebraic identity equating `k_p x v + m v v̇` with `-(k_d + β) v²` under PD + damping. -/
theorem lyapunovEnergy_deriv_identity (m k_p k_d β x v : ℝ) (hm : m ≠ 0) :
    let v_dot := (-k_p * x - k_d * v - β * v) / m
    k_p * x * v + m * v * v_dot = lyapunovDeriv k_d β v := by
  intro v_dot
  unfold lyapunovDeriv
  dsimp only [v_dot]
  field_simp [hm]
  ring

theorem lyapunovEnergy_deriv_nonpos {k_d β : ℝ} (hkd : 0 < k_d) (hβ : 0 ≤ β) (v : ℝ) :
    lyapunovDeriv k_d β v ≤ 0 := by
  unfold lyapunovDeriv
  have hkdβ : 0 ≤ k_d + β := by linarith
  have hv2 : 0 ≤ v ^ 2 := sq_nonneg v
  nlinarith

theorem lyapunovEnergy_deriv_neg_of_vel_ne_zero {k_d β v : ℝ}
    (hkd : 0 < k_d) (hβ : 0 ≤ β) (hv : v ≠ 0) :
    lyapunovDeriv k_d β v < 0 := by
  unfold lyapunovDeriv
  have hkdβ : 0 < k_d + β := by linarith
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  nlinarith

/-! ## 2. `W_pred` Box Invariance and Contraction -/

/-- Closed-interval clipping `clip(x, lo, hi) = max lo (min x hi)`. -/
def clip (x lo hi : ℝ) : ℝ := max lo (min x hi)

theorem clip_mem_box {lo hi : ℝ} (hle : lo ≤ hi) (x : ℝ) :
    lo ≤ clip x lo hi ∧ clip x lo hi ≤ hi := by
  unfold clip
  constructor
  · exact le_max_left _ _
  · exact max_le hle (min_le_right _ _)

theorem min_nonexpansive (x y hi : ℝ) : |min x hi - min y hi| ≤ |x - y| := by
  rw [abs_le]
  rcases le_total x hi with hx | hx <;> rcases le_total y hi with hy | hy
  · simp only [min_eq_left hx, min_eq_left hy]
    exact ⟨neg_abs_le (x - y) |>.trans_eq (by ring), le_abs_self (x - y)⟩
  · simp only [min_eq_left hx, min_eq_right hy]
    constructor
    · have := neg_abs_le (x - y); linarith
    · have := abs_nonneg (x - y); linarith
  · simp only [min_eq_right hx, min_eq_left hy]
    constructor
    · have := abs_nonneg (x - y); linarith
    · have := le_abs_self (x - y); linarith
  · simp only [min_eq_right hx, min_eq_right hy, sub_self]
    exact ⟨neg_nonpos.mpr (abs_nonneg _), abs_nonneg _⟩

theorem max_nonexpansive (lo x y : ℝ) : |max lo x - max lo y| ≤ |x - y| := by
  rw [abs_le]
  rcases le_total lo x with hx | hx <;> rcases le_total lo y with hy | hy
  · simp only [max_eq_right hx, max_eq_right hy]
    exact ⟨neg_abs_le (x - y) |>.trans_eq (by ring), le_abs_self (x - y)⟩
  · simp only [max_eq_right hx, max_eq_left hy]
    constructor
    · have := abs_nonneg (x - y); linarith
    · have := le_abs_self (x - y); linarith
  · simp only [max_eq_left hx, max_eq_right hy]
    constructor
    · have := neg_abs_le (x - y); linarith
    · have := abs_nonneg (x - y); linarith
  · simp only [max_eq_left hx, max_eq_left hy, sub_self]
    exact ⟨neg_nonpos.mpr (abs_nonneg _), abs_nonneg _⟩

theorem clip_nonexpansive {lo hi : ℝ} (_hle : lo ≤ hi) (x y : ℝ) :
    |clip x lo hi - clip y lo hi| ≤ |x - y| := by
  unfold clip
  exact (max_nonexpansive lo (min x hi) (min y hi)).trans (min_nonexpansive x y hi)

/-- Single-step `W_pred` update with decay `γ` and learning rate `η` clipped to `[0, W_max]`. -/
def wPredStep (η γ W_max h_pre h_post W : ℝ) : ℝ :=
  clip ((1 - γ) * W + η * h_post * h_pre) 0 W_max

theorem wPredStep_mem_box {W_max : ℝ} (hW : 0 ≤ W_max) (η γ h_pre h_post W : ℝ) :
    0 ≤ wPredStep η γ W_max h_pre h_post W ∧ wPredStep η γ W_max h_pre h_post W ≤ W_max :=
  clip_mem_box hW _

theorem wPredStep_contraction {W_max γ : ℝ} (hW : 0 ≤ W_max) (_hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (η h_pre h_post W₁ W₂ : ℝ) :
    |wPredStep η γ W_max h_pre h_post W₁ - wPredStep η γ W_max h_pre h_post W₂| ≤
      (1 - γ) * |W₁ - W₂| := by
  unfold wPredStep
  have hne := clip_nonexpansive hW
    ((1 - γ) * W₁ + η * h_post * h_pre) ((1 - γ) * W₂ + η * h_post * h_pre)
  have hdiff : ((1 - γ) * W₁ + η * h_post * h_pre) - ((1 - γ) * W₂ + η * h_post * h_pre) =
      (1 - γ) * (W₁ - W₂) := by ring
  have h1g : |1 - γ| = 1 - γ := abs_of_nonneg (by linarith)
  rw [hdiff, abs_mul, h1g] at hne
  exact hne

/-- Per-slot gated delta-rule `W_pred` update matching `scripts/run_fixation_glo_p2b_closure.py`:
`dw = η * (r_slot - pred_ab) * h_pre - γ * W * h_pre` (with `η = 0.30`, `γ = 0.01`, `W_max = 2.5`),
applied and clipped to `[0, W_max]` when `gate` holds (`plastic_f > 0.5 ∧ is_stim_f > 0.5`),
and leaving `W` unchanged otherwise. -/
def wPredDeltaStep (gate : Bool) (η γ W_max h_pre r_slot pred_ab W : ℝ) : ℝ :=
  if gate then
    clip (W + (η * (r_slot - pred_ab) * h_pre - γ * W * h_pre)) 0 W_max
  else
    W

theorem wPredDeltaStep_mem_box {W_max : ℝ} (hW_max : 0 ≤ W_max)
    (gate : Bool) (η γ h_pre r_slot pred_ab W : ℝ)
    (hW_mem : 0 ≤ W ∧ W ≤ W_max) :
    0 ≤ wPredDeltaStep gate η γ W_max h_pre r_slot pred_ab W ∧
      wPredDeltaStep gate η γ W_max h_pre r_slot pred_ab W ≤ W_max := by
  cases gate
  · simpa [wPredDeltaStep] using hW_mem
  · simpa [wPredDeltaStep] using clip_mem_box hW_max _

theorem wPredDeltaStep_contraction {W_max γ h_pre : ℝ}
    (hW : 0 ≤ W_max) (_hγh0 : 0 ≤ γ * h_pre) (hγh1 : γ * h_pre ≤ 1)
    (η r_slot pred_ab W₁ W₂ : ℝ) :
    |wPredDeltaStep true η γ W_max h_pre r_slot pred_ab W₁ -
      wPredDeltaStep true η γ W_max h_pre r_slot pred_ab W₂| ≤
      (1 - γ * h_pre) * |W₁ - W₂| := by
  unfold wPredDeltaStep
  simp only [↓reduceIte]
  have hne := clip_nonexpansive hW
    (W₁ + (η * (r_slot - pred_ab) * h_pre - γ * W₁ * h_pre))
    (W₂ + (η * (r_slot - pred_ab) * h_pre - γ * W₂ * h_pre))
  have hdiff :
      (W₁ + (η * (r_slot - pred_ab) * h_pre - γ * W₁ * h_pre)) -
      (W₂ + (η * (r_slot - pred_ab) * h_pre - γ * W₂ * h_pre)) =
      (1 - γ * h_pre) * (W₁ - W₂) := by ring
  have h1gh : |1 - γ * h_pre| = 1 - γ * h_pre := abs_of_nonneg (by linarith)
  rw [hdiff, abs_mul, h1gh] at hne
  exact hne

/-! ## 3. Visual–Mechanical Decoupling Invariant (`k_v = 0`) -/

/-- Total afferent/background/feedback input to a cortical unit under visual-mechanical coupling `k_v`. -/
def neuralInput (I_stim I_bg k_v x : ℝ) : ℝ :=
  I_stim + I_bg + k_v * x

theorem neuralInput_decoupled {I_stim I_bg k_v : ℝ} (hk : k_v = 0) (x₁ x₂ : ℝ) :
    neuralInput I_stim I_bg k_v x₁ = neuralInput I_stim I_bg k_v x₂ := by
  unfold neuralInput
  subst hk
  ring

/-- Discrete-time state trajectory driven by `neuralInput`. -/
def runTraj {α : Type*} (step : α → ℝ → α) (I_stim I_bg : ℕ → ℝ) (k_v : ℝ)
    (x : ℕ → ℝ) (s₀ : α) : ℕ → α
  | 0 => s₀
  | k + 1 => step (runTraj step I_stim I_bg k_v x s₀ k)
      (neuralInput (I_stim k) (I_bg k) k_v (x k))

/-- Any `n`-step neural state trajectory whose update reads `x(t)` solely through
`neuralInput` is identical across arbitrary fixation trajectories `x_A`, `x_B` when `k_v = 0`. -/
theorem trajectory_decoupled {α : Type*} (step : α → ℝ → α)
    (I_stim I_bg : ℕ → ℝ) (k_v : ℝ) (hk : k_v = 0)
    (x_A x_B : ℕ → ℝ) (s₀ : α) (n : ℕ) :
    runTraj step I_stim I_bg k_v x_A s₀ n = runTraj step I_stim I_bg k_v x_B s₀ n := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [runTraj]
    rw [ih, neuralInput_decoupled hk (x_A k) (x_B k)]

/-! ## 4. Exact Exponential vs. Euler Single-Step Stability Positivity -/

theorem exact_exp_decay_bounds {dt tau : ℝ} (hdt : 0 ≤ dt) (htau : 0 < tau) :
    0 < Real.exp (-dt / tau) ∧ Real.exp (-dt / tau) ≤ 1 := by
  constructor
  · exact Real.exp_pos _
  · rw [Real.exp_le_one_iff]
    exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr hdt) htau.le

theorem exact_exp_decay_strict {dt tau : ℝ} (hdt : 0 < dt) (htau : 0 < tau) :
    0 < Real.exp (-dt / tau) ∧ Real.exp (-dt / tau) < 1 := by
  constructor
  · exact Real.exp_pos _
  · rw [Real.exp_lt_one_iff]
    exact div_neg_of_neg_of_pos (neg_lt_zero.mpr hdt) htau

theorem euler_step_pos_iff {dt tau : ℝ} (htau : 0 < tau) :
    0 < 1 - dt / tau ↔ dt < tau := by
  rw [sub_pos, div_lt_one htau]

theorem euler_step_le_exact_exp (dt tau : ℝ) (_htau : 0 < tau) :
    1 - dt / tau ≤ Real.exp (-dt / tau) := by
  have h := Real.add_one_le_exp (-dt / tau)
  have h2 : 1 - dt / tau = -dt / tau + 1 := by ring
  linarith

/-! ## 5. Homogeneous Motor-Pool Covariance–Variance Floor -/

/-- Population-mean variance for `N` homogeneous units with marginal variance `σ²`
and pairwise correlation `ρ`: `Var(X̄) = (σ² / N) * (1 + (N - 1) * ρ)`. -/
noncomputable def homogPoolVar (N sigmaSq rho : ℝ) : ℝ :=
  (sigmaSq / N) * (1 + (N - 1) * rho)

/-- Exact additive split into marginal (`σ² / N`) and pairwise covariance (`((N - 1)/N) σ² ρ`). -/
theorem homogPoolVar_decomp {N : ℝ} (hN : N ≠ 0) (sigmaSq rho : ℝ) :
    homogPoolVar N sigmaSq rho = sigmaSq / N + ((N - 1) / N) * (sigmaSq * rho) := by
  unfold homogPoolVar
  field_simp [hN]

/-- Irreducible covariance floor: for `N ≥ 1`, `σ² ≥ 0`, `ρ ≤ 1`,
increasing pool size `N` can never reduce `Var(X̄)` below `σ² * ρ`. -/
theorem homogPoolVar_ge_cov_floor {N sigmaSq rho : ℝ}
    (hN : 1 ≤ N) (hσ : 0 ≤ sigmaSq) (hρ : rho ≤ 1) :
    sigmaSq * rho ≤ homogPoolVar N sigmaSq rho := by
  unfold homogPoolVar
  have hNpos : 0 < N := by linarith
  have hdiff : (sigmaSq / N) * (1 + (N - 1) * rho) - sigmaSq * rho =
      (sigmaSq / N) * (1 - rho) := by
    field_simp [hNpos.ne']
    ring
  have hnonneg : 0 ≤ (sigmaSq / N) * (1 - rho) := by
    apply mul_nonneg (div_nonneg hσ hNpos.le) (by linarith)
  linarith

/-- Lockstep invariance: when `ρ = 1`, population-mean variance equals `σ²` for every `N > 0`. -/
theorem homogPoolVar_lockstep_invariant {N : ℝ} (hN : N ≠ 0) (sigmaSq : ℝ) :
    homogPoolVar N sigmaSq 1 = sigmaSq := by
  unfold homogPoolVar
  field_simp [hN]
  ring

/-- Desynchronization strictly reduces variance for any multi-neuron pool (`N > 1`, `σ² > 0`). -/
theorem homogPoolVar_strictly_monotone_rho {N sigmaSq rho₁ rho₂ : ℝ}
    (hN : 1 < N) (hσ : 0 < sigmaSq) (hρ : rho₁ < rho₂) :
    homogPoolVar N sigmaSq rho₁ < homogPoolVar N sigmaSq rho₂ := by
  unfold homogPoolVar
  have hNpos : 0 < N := by linarith
  have hcoef : 0 < (sigmaSq / N) * (N - 1) := by
    apply mul_pos (div_pos hσ hNpos) (by linarith)
  nlinarith

/-- Under deterministic lockstep (`ρ = 1`), pairwise covariance accounts for exactly `(N - 1) / N`
of population-mean variance (`4/5 = 0.80` at `N = 5`, `19/20 = 0.95` at `N = 20`). -/
theorem homogPoolVar_cov_share {N sigmaSq : ℝ} (hN : N ≠ 0) (hσ : sigmaSq ≠ 0) :
    (((N - 1) / N) * (sigmaSq * 1)) / homogPoolVar N sigmaSq 1 = (N - 1) / N := by
  rw [homogPoolVar_lockstep_invariant hN sigmaSq]
  field_simp [hN, hσ]

end FixationGloLean
