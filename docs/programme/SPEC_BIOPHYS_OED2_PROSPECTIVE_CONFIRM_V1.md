# Prospective Confirmatory Protocol — `SCI-BIOPHYS-IDENT-OED-2` (`SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1`)

**Status:** **UNSIGNED / UNEXECUTED** (owner authorization required before any execution)
**Programme:** `SCI-BIOPHYS-IDENT-OED-2`
**Reserved Confirmation Seeds (UNEXECUTED):** `9901..9930` ($n = 30$ independent seeds; disjoint from all dev seeds `9301..9899`)
**Engine Pin:** `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372` (`float64`, CPU, `integrator="exp"`, `substep_events=True`, `return_crossing_dt=True`)

---

## 1. Frozen Data-Generating Model, Initialization & Budgets
- **Single-cell AdEx model (H-C1, H-C2):** `DT_MS = 0.2`, `T_MS = 200.0`, `SIGMA_V_MV = 0.5`, `SIGMA_T_MS = 0.2`, `v_stride = 5`, `BOUNDS_ADEX_6` from `jomission/biophysics_identifiability.py`.
- **Initialization (matched across compared algorithms on every seed):** $\eta_{\mathrm{init}} = \eta_{\mathrm{true}} + u$, $u_j \sim \mathcal{U}(-0.35, +0.35)$ drawn from `np.random.default_rng(seed + 10000)`.
- **Forward-equivalent cost accounting:** 1 full-battery forward simulation = `1` eval; 1 `jax.jacfwd` call over `p` parameters = `p + 1` evals.
- **Retired Block 5 Custom Criterion (Preserved Negative):** The 3-term heuristic `z(logdet_F) - w_e*z(log_energy) - w_c*z(event_jump_fraction)` froze `w_e = w_c = 0.0` in Block 5 (`biophys_block5_recoverability_oed_v1.json`) and is **permanently retired** (never resurrected in confirmation).

## 2. Frozen Primary Hypotheses & Exact Endpoints (`m = 3`)

| ID | Seeds (`n=10`) | Model / Battery | Primary Contrast | Secondary Reports | Budget (Exact) | Primary Scalar (per seed) |
|---|---|---|---|---|---|---|
| **H-C1** | `9901..9910` | `THETA_TRUE`, `D_per_energy` (`S1_sub, S2_hyper, S4_ramp`) | `A5_multistart_clipped_lm` vs `A1_raw_lm` | `A5` vs `A2_clipped_lm`; `D_optimal` (`S3_supra, S5_dp, S7_chirp`) | `700` fwd-equiv evals | Mean relative parameter error (%) |
| **H-C2** | `9911..9920` | `Regime_Test_FS`, unseen `U1..U6` | `E_optimal` (`U2, U4, U5`) vs `D_optimal` (`U2, U3, U4`) | `Regime_Test_RS_StrongAdapt` (`E_opt` vs `D_opt`) side by side; `p90` tail risk | `600` fwd-equiv evals | Mean relative parameter error (%) |
| **H-C3** | `9921..9930` | **Reparameterized full-rank 7-param** adaptive E–I rate circuit ($\kappa_a = g_a b_a$, removing exact `g_a × b_a` gauge symmetry) | `P4_paired_E_I_protocol × O2_E_and_I_rates` vs `P1_E_step × O1_E_rate_only` | Per-ablation RMSEs (`M_no_adapt`, `M_no_I_rec`, `M_fast_E_fixed`) | `180` Powell evals | Mis-specification separation gap `min(RMSE_ablated) - RMSE_full` |

## 3. Statistical Inference, Multiplicity & Immutable Receipts
- **Primary tests:** Three paired two-sided Wilcoxon signed-rank tests (`m = 3`), controlled with **Holm–Bonferroni** at familywise $\alpha = 0.05$.
- **Uncertainty reporting:** Median paired difference, 95% percentile bootstrap CI (`10,000` resamples), convergence fraction, `p90` tail risk, exact fwd-equiv evals, and wall-clock time.
- **Stopping rule:** Execute all 30 seeds exactly once via `scripts/run_biophys_oed2_prospective_confirm_v1.py`. Report all positive, negative, and inconclusive results verbatim with zero retuning or extra seeds.
- **Immutable receipt rule:** Runner embeds SHA-256 of this spec file, `HEAD` SHA, and `jaxfne` SHA into `works/biophys-oed/data/biophys_oed2_prospective_confirm_v1.json`, and **refuses to overwrite** any existing receipt file.
- **Fail-closed authorization gate:** Runner refuses to execute unless `--owner-authorized-sha` is supplied, matches a non-placeholder 40-hex `Authorized Commit SHA:` line below, and equals either `git rev-parse HEAD` or `git rev-parse HEAD~1` (when the tip commit is a signature-only update to this spec file).

## 4. Owner Authorization Gate
- **Signature:** `______________________` (Owner `HN`)
- **Date (ISO):** `__________`
- **Authorized Commit SHA:** `________________________________________`
