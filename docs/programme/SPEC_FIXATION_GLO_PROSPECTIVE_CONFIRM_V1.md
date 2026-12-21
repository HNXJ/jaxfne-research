# SPEC: Fixation-GLO Fresh Prospective Confirmation Protocol (v1)

- **Status:** PROPOSED — **AWAITING OWNER AUTHORIZATION (DO NOT EXECUTE)**
- **Selected Frozen Architecture:** `B8_A_GainMatched_DualSign` (exact `FROZEN_W` / `FROZEN_R` + smooth equal-`tau`-safe 2-stage continuous-time cascade `C3` + gain-normalized dual-sign prediction error `err_pfc_gain = 0.70`, zero `V1` weight edits)
- **Development Baseline:** `HNXJ/jaxfne-research@dev` (`01c4a7e94956a979ffb49e3f8eadfa213b66ffc6`, `01c4a7e9` + Block 8 qualification receipt `results/fixation_boat/fixation_glo_block8_qualification_v1.json`)
- **Parent Empirical Matrix & Grader:** `docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md` (`cbf72fcb`) and `jomission/fixation_boat/glo_replication_eval.py::grade_p1_to_p10` (dev Block 8 `B8_A` baseline: **6 `REPRODUCED` [`P1, P2, P4, P5, P6, P7`], 2 `PARTIAL` [`P8, P9`], 1 `FAILED` [`P3`], 1 `INCONCLUSIVE` [`P10`]**)
- **Fresh Held-Out Confirmation Seeds (PROPOSED):** `CONF_SEEDS_8 = [2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034]` (strictly disjoint from `DEV_SEEDS_8 = [2018..2025]` and permanently retired `seed 2026`). Once executed once, `CONF_SEEDS_8 = [2027..2034]` are **permanently retired/consumed** from all future blind prospective confirmation (matching `seed 2026` permanent retirement; `seed_2026_executed = False` enforced by `guard_seed`).
- **Omission Firewall:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero `STIMULUS_OMITTED` / `'X'` tokens; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`; `Fixation-OGLO` locked).
- **No Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control matching `PMC11741236 Fig. 1b`.

---

## 1. Frozen Model Configuration & 6-Arm Execution Table

Exact configuration (zero retuning, parameter edits, seed replacement, or architecture substitution permitted before or during confirmation):

- **Connectivity (`build_b5_weights`):** `FROZEN_W` (`ms_lo=0.24, ms_hi=0.36, ms_p=0.50, ss_gain=2.8, ff14_scale=3.2, ff4p_scale=2.8, p_err=0.125, fb_pfc_v4_scale=1.20, fb_v4_v1_scale=0.10, sparse_fb_frac=0.30, laminar_ei=True, v1_ms_scale=1.0, v1_ei_scale=1.0`).
- **Dynamics (`build_b7_traced_runner`):** `FROZEN_R` (`bg_jump=0.14, tonic_mv=11.0, ext_v1_m_gain=0.045, nmda_v4_gain=0.08, pfc_inh_scale=1.15, v4_spont_base=0.06, v4_gate_thresh=0.08, ms_std_u=0.18, use_v1_std=True, use_ms_std=True, dt_ms=2.0`) with `use_cascade=True` (smooth equal-`tau`-safe `C3`: `tau1=linspace(1.2, 1.8, 12)` tiled `×2` for A/B channels [`N_TRACE = 24`], `tau2=1.2*tau1`, `alpha=0.85`, `beta=0.65`, `theta=linspace(0.05, 0.85, 12)` tiled `×2`, `sigma=0.045`, `gate=0.04`), `use_dual_sign_pe=True`, **`err_pfc_gain=0.70`**.
- **Trial protocol & exact counterbalancing:** `N_HAB=120, N_MAIN=100, N_CTRL=80, N_PLO=80, N_RRRR=40`, paired-plasticity control (`120` warmup `50/50` + `80` ctrl `50/50`, `plastic_on=True` in plastic arms). Counterbalancing matches `run_b7_arm` index parity (`si % 2 == 0`):
  - `si ∈ {0, 2, 4, 6}` -> seeds `[2027, 2029, 2031, 2033]`: `std = AAAB`, `odd = AAAA` (4 seeds).
  - `si ∈ {1, 3, 5, 7}` -> seeds `[2028, 2030, 2032, 2034]`: `std = BBBA`, `odd = BBBB` (4 seeds).

### 6-Arm Confirmation Execution Table (`CONF_SEEDS_8 = [2027..2034]`)

| # | Arm Name | STD | Context Plasticity | Feedback Scales | Notes |
|---|---|---|---|---|---|
| 1 | `M_Confirm_Selected` | Dynamic (`STD+`) | `plastic_on = True` (`Ctx+`) | `fb_pfc_v4=1.20, fb_v4_v1=0.10` | Frozen `B8_A_GainMatched_DualSign` |
| 2 | `M_Confirm_StaticW` | Dynamic (`STD+`) | `plastic_on = False` (`Ctx−`) | `fb_pfc_v4=1.20, fb_v4_v1=0.10` | Frozen `W_pred` control |
| 3 | `M_Confirm_NoSTD_P1P4Matched` | Frozen (`STD−`) | `plastic_on = True` (`Ctx+`) | `fb_pfc_v4=1.20, fb_v4_v1=0.10` | `fixed_x_std=xs_p1p4, fixed_x_ms=xm_p1p4` |
| 4 | `M_Confirm_NoSTD_P1P4Matched_StaticW` | Frozen (`STD−`) | `plastic_on = False` (`Ctx−`) | `fb_pfc_v4=1.20, fb_v4_v1=0.10` | `fixed_x_std=xs_p1p4, fixed_x_ms=xm_p1p4` |
| 5 | `M_Confirm_Ablate_PFC_to_V4_FB` | Dynamic (`STD+`) | `plastic_on = True` (`Ctx+`) | `fb_pfc_v4=0.0, fb_v4_v1=0.10` | Direct paired FB ablation |
| 6 | `M_Confirm_Ablate_V4_to_V1_FB` | Dynamic (`STD+`) | `plastic_on = True` (`Ctx+`) | `fb_pfc_v4=1.20, fb_v4_v1=0.0` | Direct paired FB ablation |

- **Exact `P1..P4` Conductance-Matching Procedure:** Compute `xs_p1p4` and `xm_p1p4` from `M_Confirm_Selected` as the mean of `x_std` and `x_ms` on each seed's active stimulus channel (`0` if `si % 2 == 0` else `1`) after `t_skip = 30` steps (`60 ms`), averaged across **all 4 stimulus slots (`P1, P2, P3, P4`)**, all `N_MAIN = 100` trials, and all 8 confirmation seeds (**explicitly NOT `P4`-only**). Freeze those exact two constants in arms 3 and 4, log them alongside the dev reference (`x_std = 0.7516, x_ms = 0.4352`), and report all 4 cells' `mean_rates_hz_p4` operating points.

---

## 2. Primary Inferential Unit & Statistical Discipline

- **Primary inferential unit:** **Independent network realization (`seed`, `n = 8`) is the primary inferential unit.** Trials and single units are **never** pooled across seeds for hypothesis testing.
- **Estimand:** Double contrast `Δ = (P4 − P3)_main − (P4 − P3)_ctrl` on physically matched stimuli (`50 ms` moving mean over `10 ms` spike-rate bins across `0..500 ms` post-onset; raw Hz, mouse-style mean-rate %, and monkey-style trial-SEM z-score).
- **Seed-level statistical machinery (`jomission/fixation_boat/glo_stats.py`):** `seed_inference` and `paired_contrast` report per-seed scalars, mean, SD, SEM, `t`-based 95% CI (`df = 7`), Cohen's `d_z`, and exact two-sided sign-flip permutation `p_sf` over all `2^8 = 256` sign assignments (minimum attainable two-sided `p_sf = 2/256 = 0.0078125`).
- **Global non-equivalence rule:** **Nonsignificance never establishes equivalence or absence.** Every null contrast — including `V1 GO`, `P9` `PV/SST GO`, feedback ablations, and null `STD × Context` factorial cells — must report its point estimate, 95% CI, `d_z`, and `p_sf` / `p_min`.

---

## 3. Pre-Registered Primary, Secondary & Mechanistic Endpoints

### A. All Ten Original Empirical Propositions (`P1–P10`, `glo_replication_eval.py::grade_p1_to_p10`)

| ID | Dev `B8_A` Baseline (`01c4a7e9`) | Tier | Exact Frozen Grading Criteria (`REPRODUCED` / `PARTIAL` / `FAILED` / `INCONCLUSIVE`) |
|---|---|---|---|
| `P1` | **`REPRODUCED`** (`+1.62/+3.06/+5.86 Hz`, `68.6%`) | Primary | `R`: sig. positive `pop_cluster_perm` LO in all 3 areas (`V1, V4, PFC`) & median `unit_prev_20ms pct_any ≥ 50%`. `P`: `≥ 2/3` areas or median `≥ 25%`. `F`: otherwise. |
| `P2` | **`REPRODUCED`** (`0.0 < 16.25 < 40.0 ms`, slope `+20.0`) | Primary | `R`: `lat(V1) < lat(V4) < lat(PFC)` (`unit_prev_20ms` median onset), OLS `slope_LO > 0` (`p_sf < 0.05`), `lat(V1) ≤ 150 ms`. `P`: `slope_LO > 0` without full ordering/sig. `I`: `slope_LO` unavailable. `F`: `slope_LO ≤ 0`. |
| `P3` | **`FAILED`** (`V1 S−M = −0.63 Hz, S−D = +2.10 Hz`) | Preserved Limitation | Report both `V1 LO(S − M)` and `V1 LO(S − D)` with 95% CIs & `p_sf`. `R`: both `> 0` and `p_sf < 0.05`. `P`: both `> 0` (either ns). `F`: otherwise. Explicitly expected negative/unresolved in base `V1`. |
| `P4` | **`REPRODUCED`** (`V1=False, V4=False, PFC=True`) | Primary | `p_LO ∈ {100%, 80%, 12.5%}` (`diff_12.5_minus_100`). `R`: NOT sig. inverse in `V1` and `≤ 1` area sig. inverse. `F`: sig. inverse in all 3 areas. `P`: otherwise. |
| `P5` | **`REPRODUCED`** (`PFC +1.28 Hz, V1 −0.01 Hz, ratio 0.008`) | Primary | `R`: `PFC` `pop_cluster_perm sig=True` with `mean > 0`, `V1` `pop_cluster_perm sig=False`, and `|V1 GO| / |PFC GO| < 0.15`. `P`: `PFC` sig. & `PFC GO > |V1 GO|`. `F`: otherwise. |
| `P6` | **`REPRODUCED`** (dev `med_go_prev` in `[2%, 20%]`) | Primary | **Frozen `P6` rule:** `P5 != FAILED`, `median_go_prev_pct ∈ [2.0%, 20.0%]` across `[V1, V4, PFC]` (`unit_prev_20ms pct_any`), and `med_go_prev / med_lo_prev ≤ 0.35`. If `P5 == FAILED`, graded `FAILED` (`unestablished_population_go`). `P`: `(20%, 35%]` or `< 2%` with `PFC GO > 0`. `F`: otherwise. |
| `P7` | **`REPRODUCED`** (`LO−GO` slope int, `PFC XG−M > 0`) | Primary | `linear_hierarchy_slope` OLS ms/step over `(V1=0, V4=1, PFC=2)` on per-seed `unit_prev_20ms` median onset; report `GO_slope`, `LO_slope`, paired `interaction_LO_minus_GO = slope_LO − slope_GO` (mean, 95% CI, `p_sf`, `n_valid`), and `PFC_XG_minus_M_GO`. `R`: `P5 != FAILED`, `interaction > 0 (p_sf < 0.05)`, `GO_slope ≤ 0`, `PFC_XG_minus_M_GO > 0`. `F`: `GO_slope > 0 (p_sf < 0.05)`. `P`: `interaction > 0` or `PFC_XG_minus_M_GO > 0`. `I`: `P5 == FAILED` or insufficient `n_valid`. |
| `P8` | **`PARTIAL`** (`LO−GO ΔGC > 0`, `LO early ns`) | Secondary / Preserved Partial | Bivariate VAR(3) Granger asymmetry `ΔGC(FF − FB)` in early `[100..300 ms]` & late `[300..500 ms]` vs baseline `[-100..100 ms]` and paired `LO − GO` contrasts (mean, 95% CI, `p_sf`). `R`: `LO ΔGC > 0 (p_sf < 0.05)` early or late AND `GO ΔGC ≤ 0` early or late. `P`: `LO − GO ΔGC > 0 (p_sf < 0.05)`. `F`: otherwise. |
| `P9` | **`PARTIAL`** (`PFC PV/E = 0.48, SST/E = 0.14`, both `cluster_sig=False`) | Secondary / Preserved Partial | Report `PV/SST LO` (all 3 areas), `PFC E/PV/SST GO` raw Hz, 95% CIs, `|I_GO|/|E_GO|` ratios, and `cluster_perm p_min`. `R`: `P5 != FAILED`, `PV/SST LO` sig. pos. in all 3 areas, `PFC PV/SST GO` both ns, and both ratios `< 0.25`. `P`: `max(ratio) < 0.50`. `I`: `P5 == FAILED` or interneuron LO unestablished. `F`: otherwise. |
| `P10` | **`INCONCLUSIVE`** (descriptive) | Descriptive | Report `first-5 vs remaining GO` per area (`V1, V4, PFC`) and habituation `first-20 vs last-20` decay. Always graded `INCONCLUSIVE`. |

### B. Area-Specific Calibrated Split-Half Null GO Prevalence (Separate from Frozen `P6`)
- Method: `calibrated_null_prevalence` (`n_splits = 10` random disjoint split-halves of matched control GO trials, `alpha = 0.05`, `min_bins = 3` [`30 ms`], `n_perm = 100`).
- Report for **all 3 areas (`V1, V4, PFC`)**: observed, null, and excess prevalence with **95% CIs, `d_z`, and exact two-sided `p_sf`**, with **separate polarity breakdown (`pct_pos`, `pct_neg`, `pct_any`, `excess_over_null_pct_pos`, `excess_over_null_pct_any`)**.
- Primary confirmatory check: `PFC excess_over_null_pct_any > 0 (p_sf < 0.05)` and `V1 obs_pct_any ≤ 2.0%`.

### C. Item 3 Genuine `P4` GO Generation (Subthreshold-to-Spike Verification)
- Primary check: `PFC allE ΔP4 > 0 (p_sf < 0.05)` and `ΔP4 > ΔP3` (rules out `P3` baseline-subtraction artifact). Also report `PFC_tgt` and `PFC_unt` `ΔP3`, `ΔP4`, `ΔdP`, `ga/gpv/gsst/V_m`, `pred_ab`, `err_pos`, and `err_neg`.

### D. Conductance-Matched `2×2 (STD × Context)` Factorial Contrasts
- Cells: `M_Confirm_Selected [STD+,Ctx+]`, `M_Confirm_StaticW [STD+,Ctx−]`, `M_Confirm_NoSTD_P1P4Matched [STD−,Ctx+]`, `M_Confirm_NoSTD_P1P4Matched_StaticW [STD−,Ctx−]`.
- Observables (all 5 Block 8 metrics): **`V1_LO`, `V4_LO`, `PFC_LO`, `PFC_GO`, `PFC_GO_exc_pct`**.
- Contrasts (all reported with 4 cell means, `main_effect_STD`, `main_effect_Ctx`, and **`interaction_STD_x_Ctx = (STD+_Ctx+ − STD+_Ctx−) − (STD−_Ctx+ − STD−_Ctx−)`**, each with mean, 95% CI, `d_z`, and exact two-sided `p_sf`).
- Primary confirmation criteria:
  - `STD main effect` on `V1_LO` and `V4_LO` `> 0 (p_sf < 0.05)`; `NoSTD` collapses `V1/V4 LO` while keeping `V4 E < 10 Hz` and `PFC E < 15 Hz`.
  - `Context main effect` on `PFC_GO` `> 0 (p_sf < 0.05)`; `StaticW` abolishes `PFC GO`.
  - Report `interaction_STD_x_Ctx` (dev Block 8 showed negative interaction on `PFC_LO` and `PFC_GO` due to STD dampening `P1→P4` cascade buildup).

### E. Direct Paired Feedback-Ablation Contrasts
- Compute **`M_Confirm_Selected − M_Confirm_Ablate_PFC_to_V4_FB`** and **`M_Confirm_Selected − M_Confirm_Ablate_V4_to_V1_FB`** directly across `CONF_SEEDS_8` (never comparing separate significance classifications).
- Metrics (all 10): **`V1_LO`, `V4_LO`, `PFC_LO`, `V1_GO`, `V4_GO`, `PFC_GO`, `PFC_GO_exc_pct`, `PFC_XG_minus_M_GO`, `GC_LO_early`, `GC_GO_early`**, each reporting mean, 95% CI, `d_z`, and exact two-sided `p_sf`.

---

## 4. Physiological Admissibility Gate, Single-Shot Archiving & Seed Retirement

- **Mandatory 7-Conjunct Physiological Admissibility Gate** (exact match to `run_fixation_glo_block8_qualification.py:90-98`):
  1. `V1, V4, PFC` mean `P4` E rates in `[2.0, 20.0] Hz`;
  2. `PFC_tgt ΔP4 < 30.0 Hz`;
  3. `|V1 GO| / |PFC GO| < 0.15`;
  4. `V1 GO unit_prev_20ms pct_any ≤ 2.0%`;
  5. `FSI_V4 > 0.70`;
  6. `PFC allE ΔP4 > ΔP3`;
  7. `PFC allE ΔP4 > 0.0`.
- **Single-shot execution & immutable archiving:** Execute `scripts/run_fixation_glo_prospective_confirm_v1.py --owner-authorized-single-shot` **exactly once** after explicit owner sign-off. Archive the complete receipt (`results/fixation_boat/fixation_glo_prospective_confirm_v1.json`) and register it in `manifests/lineage_registry.json`, preserving all passes, partials, failures, and null findings verbatim without suppression, deletion, or retuning. The runner refuses to overwrite an existing receipt.
- **Permanent seed retirement:** Immediately upon execution, `CONF_SEEDS_8 = [2027..2034]` are permanently retired from subsequent blind evaluation (never reused for any revised architecture or follow-up lineage).
- **Owner-reserved boundaries:** Executing `CONF_SEEDS_8`, pushing `origin/main`, accessing protected empirical datasets, unlocking `Fixation-OGLO`, or publishing requires explicit separate owner authorization.
