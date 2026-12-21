# Global Recoverability and Mechanistic Experimental Design (`SCI-BIOPHYS-IDENT-OED-2`)

**Programme ID:** `SCI-BIOPHYS-IDENT-OED-2`
**Repository / Engine:** `HNXJ/jaxfne-research` using read-only `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372`
**Development Seeds:** `9701..9899` (exploratory only)
**Confirmation Seeds (UNSIGNED / UNEXECUTED):** `9901..9930` (reserved in `docs/programme/SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md`)

---

## 1. Key Findings (Blocks 4–7)

### Block 4 — Source of Recovery Difficulty (`results/biophysics/biophys_block4_recovery_dissection_v1.json`, `57.7s`)
- **4A (Timestep & Objective Dissection, `dt = 0.2` vs `0.05 ms`):**
  - On `D_per_energy`, the `gL_nS` spike-count bifurcation sits at **exact `delta = +0.045`** at both `dt = 0.2 ms` and `dt = 0.05 ms` (`max_bifurcation_shift_log = 0.0`) — classifying it as a **physical hybrid-event boundary**, not a numerical reset cliff. By contrast, on `D_optimal`, `gL_nS` shows `max_bifurcation_shift_log = 0.03` (`numerical_reset_shift`), illustrating that both mechanisms coexist across protocols.
  - On `Delta_mV` (no bifurcation), `Obj_clipped_v_t` cuts `max_jump` by **`6.4×`** at `dt = 0.2 ms` (`10.02 -> 1.57`) and **`2.6×`** at `dt = 0.05 ms` (`2.35 -> 0.90`), lowering `jump_to_median_ratio` from `33.3 -> 10.6` (`0.2 ms`) and `6.6 -> 3.0` (`0.05 ms`).
- **4B (Equal-Budget `700` fwd-equiv evals, 5 Algorithms × 2 Batteries, `n=8` matched seeds):**
  - **`A5_multistart_clipped_lm`** wins both batteries by a wide margin:
    - `D_per_energy`: median relative error **`10.37%`**, mean `14.98%`, holdout RMSE **`0.95 mV`** (vs `A2_clipped_lm` `21.88%` / `2.21 mV`, `A3_subthresh_seq_clipped_lm` `19.06%` / `1.82 mV`).
    - `D_optimal`: median relative error **`15.31%`**, mean `18.40%`, holdout RMSE **`1.11 mV`** (vs `A2_clipped_lm` `36.76%` / `1.80 mV`).
  - **Conclusion:** Basin selection (multistart) dominates single-start local polishing under an equal evaluation budget.

### Block 5 — Recoverability-Aware OED (Strict Out-of-Sample, `results/biophysics/biophys_block5_recoverability_oed_v1.json`, `65.4s`)
- **Honest Null Result on Custom Criterion:** Across 16 training batteries (`S1..S8`, dev seeds `9721..9726`), `cond_F` / `tr_inv_F` showed weak positive correlation with error (`rho = +0.294`), and `event_jump_fraction` showed negative correlation (`rho = -0.413`) because informative suprathreshold designs sit near transitions. In-sample grid selection froze **`w_e_frozen = 0.0, w_c_frozen = 0.0`**, collapsing back to classical `D_optimal`. Accordingly, **no new named algorithm is introduced** (and H-C2 in the prospective spec tests the non-vacuous `E_optimal` vs `D_optimal` contrast).
- **Strict Out-of-Sample Evaluation (`U1..U6`, 20 candidates × 2 unseen regimes, dev seeds `9761..9768`):**
  - `Regime_Test_FS` (fast-spiking, weak adaptation): `E_optimal` / `A_optimal` / `T_optimal` (`U2, U4, U5`) beat `D_optimal` (`U2, U3, U4`): median error **`16.84%`** vs `21.26%`, `2/8` vs `0/8` recovered `<= 10%`, `event_jump_fraction = 0.0` vs `0.409`.
  - `Regime_Test_RS_StrongAdapt`: `D_optimal` / `A_optimal` (`U2, U5, U6`) achieved **`2.09%` median** (`5/8` recovered `<= 10%`), though higher `p90` tail risk (`55.95%` vs `E_optimal` `40.11%`).

### Block 6 — Stochastic & Heterogeneous Systems (`results/biophysics/biophys_block6_stochastic_heterogeneous_v1.json`, `23.8s`)
- **6A (3-Way Stochastic Distinction, `R=64 > m=20`, exact `ou_step`):**
  - Shrunk-covariance Fisher conditioning improves monotonically `3658.6 -> 223.6 -> 46.8 -> 10.5` across `sigma_OU in {0, 10, 30, 60} pA`, dominated by the covariance-derivative term (`0.5 tr(S^-1 dS S^-1 dS) = 1717.1` vs `mean_term_trace = 165.8` at `60 pA`).
  - Actual 8-seed recovery (`9865..9872`) peaks at moderate **`sigma_OU = 30 pA`** (`35.18% -> 13.99%`, `indep_feature_rmse 2.53 -> 0.33`), then degrades at `60 pA` (`24.14%`).
  - Known injected OU excitation lifts Fisher rank `5/6 -> 6/6` and lowers condition `2.87e8 -> 4.42e5`. *(Note: Block 6A applies isotropic `SIGMA_V_MV^2` observation variance across all 20 features, including the 4 soft spike-rate proxies.)*
- **6B (Heterogeneity Identifiability, `N=32`, `CV in {0.0, 0.05, 0.15, 0.25}` on `gL, C, b`):**
  - At `CV = 0.0`, homogeneous, Taylor-2, and `K=8` QMC agree to machine precision (`< 1e-12`).
  - **Negative finding:** Second-order Taylor approximation **diverges** across the hybrid spike threshold (`RMSE = 9.33 -> 94.94 -> 261.63`).
  - **`K=8` QMC** stays accurate (`0.23 -> 0.30 -> 0.53`, **`4.9×` better than homogeneous** and **`494×` better than Taylor-2** at `CV = 0.25`).
  - Adding cross-cell variance (`Obs_Mean_Plus_Var`) lifts the `CV` singular value **`1.53 -> 3.27`** (`2.1×`) at `CV = 0.25`.

### Block 7 — Circuit-Level Discrimination (`results/biophysics/biophys_block7_circuit_discrimination_v1.json`, `2.2s`)
- **7A (8-Parameter Adaptive E–I Rate Circuit, `4 × 3` Factorial):**
  - **Exact structural non-identifiability discovered:** `g_a` and `b_a` form an exact product gauge symmetry (`|cos| = 1.000`, `rank = 7/8`, `s_8 ~ 1e-14`) across ALL 12 `(perturbation × observation)` cells.
  - Paired `E/I` perturbation + dual `E/I` readout (`P4 × O2`) raises `s_7` **`5.8×`** (`1.54 -> 8.89`, and `13.25` with `O3` LFP proxy).
  - 4-way falsification (`P4 × O2`, `sigma = 0.05`, dev seeds `9881..9885`) separates `M_full` (`RMSE = 0.053`, `1.06× sigma`) from `M_no_adapt` (`0.080`), `M_fast_E_fixed` (`0.285`), and `M_no_I_rec` (`0.375`).
- **7B (Compact Spiking E–I AdEx Transfer, `N_E=32, N_I=8, R=8` CRN):**
  - `P4 × O2` breaks the `sval_min` degeneracy seen under `P1 × O1` (`0.0 -> 11.22`, `cond 1.28e29 -> 319.1`), at **`2,414×` reported wall-clock ratio** (`0.360s` including first-call JIT compile for spiking AdEx vs `0.000149s` cached compiled run for the rate model).

---

## 2. Literature-Relative Novelty & Manuscript Readiness
- **Context vs prior literature:** Classical D/E/A/T-optimality (Pukelsheim), profile-likelihood identifiability (Raue/Vanlier), hybrid neuronal fitting (Brette/Menshikov), and Bayesian OED (Huan–Marzouk) are well established. The specific added value here is the **integrated, falsifiable diagnostic stack** combining exact substep-crossing AD, equal-budget basin-vs-polish decomposition, honest null testing of custom OED heuristics, threshold-crossing failure of Taylor-2 heterogeneity approximations vs `K=8` QMC, and exact circuit gauge-symmetry detection transferred to spiking AdEx.
- **Standalone manuscript readiness verdict:** **Exploratory development complete; NOT ready for submission.** Execute the unsigned 30-seed prospective confirmation protocol (`docs/programme/SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md`, seeds `9901..9930`) only after explicit owner authorization.

| Dimension | Assessment | Notes |
|---|---|---|
| **Scientific validity** | **Strong** | Exact `float64` AD, `R > m` covariance, strict OOS split, zero held-seed leakage. |
| **Evidential strength** | **Moderate (exploratory)** | Dev seeds `9701..9899` (`n=5..8`); confirmation `9901..9930` pending. |
| **Contribution** | **High diagnostic value** | Honest Block 5 null, Taylor-2 blow-up vs QMC8, exact `g_a * b_a` gauge discovery. |
| **Computational cost** | **Very low (`~149s` total)** | `57.7s` (B4) + `65.4s` (B5) + `23.8s` (B6) + `2.2s` (B7) on CPU. |

---

## 3. Lane B Closure Addendum (`biophys_lane_b_symmetry_and_cov_audit_v1.json`, `21.2s`)
- **Hardened unsigned confirmation spec & fail-closed runner:** `SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md` (`SHA-256: 692af346...`) and `scripts/run_biophys_oed2_prospective_confirm_v1.py` enforce exact `700/600/180` budgets, Holm–Bonferroni (`m=3`), immutable receipts, permanent retirement of the Block 5 custom criterion, and fail-closed refusal without a signed `--owner-authorized-sha` (`--dry-run-check` PASS, zero `9901..9930` seeds executed).
- **Exact `g_a × b_a` Lie scaling invariance:** `max_abs_diff = 0.0` for `alpha in {0.25, 0.5, 2.0}` (`4.44e-16` at `alpha=4.0`), `||J v_null||_2 = 1.58e-14`. Reparameterized 7-parameter circuit (`kappa_a = g_a b_a`) achieves full rank `7/7` across all 12 `(P x O)` cells. All 3 symmetry breakers lift rank `7/8 -> 8/8`: nonlinear saturation (`cond = 1.66e6`), nonzero `a(0)=0.5` (`cond = 9,565`), direct observation of `a(t)` (`cond = 5,729`).
- **Covariance-estimation sensitivity & Wishart null control (`R in {32, 64, 128, 256} > m=20`):** Diagonal covariance inflates `cond(F)` (`384.4` at `R=64`, `697.0` at `R=256`) vs shrunk/Ledoit–Wolf (`51.1–62.9`). An **unpaired** split-half Wishart null control (independent draws `ou_a` vs `ou_b`, conservative upper bound vs CRN `dc_real`) highlights finite-sample upward bias in the quadratic covariance-derivative Fisher trace (`signal/null = 0.17x` at `R=32`, `0.19x` at `R=64`, `0.31x` at `R=128`, `0.51x` at `R=256`), demonstrating that stochastic covariance Fisher terms must always be paired with a Wishart null control. Heteroscedastic proxy variances (`>= 1.0` vs `0.25` voltage variance) are reported separately in the regenerated receipt.

---

## 4. Block C CRN-Matched Wishart Convergence Addendum (`biophys_block6_crn_wishart_convergence_v1.json`, `57.3s`)
- **Three-pool split-half unbiased CRN estimator (`Pool A, B, C`, `R_max = 512` each, `sigma_OU in {0, 10, 30, 60} pA`):** Eliminates finite-sample Wishart quadratic bias and resolves the unpaired-vs-CRN null mismatch.
- **Exact null controls:** Zero-perturbation `max |dS| = 0.0`; deterministic `sigma_OU = 0.0 pA` has `max |S_ij| = 3.92e-25` (`f_cov_exact_zero = True`).
- **Textbook `O(1/R)` convergence of plug-in bias:** Log–log slope `-1.084` at `30 pA` (`fixed_0.15`; CRN sign-flip null slope `-0.971`), `-1.080` at `10 pA` (`fixed_0.15`), `-1.024` at `30 pA` (`sample`).
- **Real covariance Fisher info separated from CRN noise:** At `R = 512` (`fixed_0.15`, isotropic `0.5 mV`), `sigma_OU = 30 pA` gives `tr(F_cov_unbiased) = 421.6` vs CRN null q95 `27.9` (`15x`, `cov_fraction = 0.631` vs inflated plug-in `578.7` at `R=512` and `3101.6` at `R=32`); `sigma_OU = 10 pA` gives `4233.6` vs `92.2` (`46x`).
- **Holds intact:** Prospective confirmation seeds `9901..9930` remain locked/unexecuted; Block 5 custom criterion permanently retired (`w_e = w_c = 0.0`).
