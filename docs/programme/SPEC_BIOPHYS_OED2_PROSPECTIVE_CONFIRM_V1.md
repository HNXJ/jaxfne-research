# Prospective Confirmatory Protocol — `SCI-BIOPHYS-IDENT-OED-2` (`SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1`)

**Status:** **UNSIGNED / UNEXECUTED** (owner authorization required before any execution)
**Programme:** `SCI-BIOPHYS-IDENT-OED-2`
**Reserved Confirmation Seeds (UNEXECUTED):** `9901..9930` ($n = 30$ independent seeds)
**Engine Pin:** `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372` (`float64`, CPU, `integrator="exp"`, `substep_events=True`, `return_crossing_dt=True`)

---

## 1. Purpose & Empirical Firewall
This document freezes a prospective confirmatory test of the three primary findings generated during exploratory development (`dev seeds 9701..9899`):
1. **H-C1 (Equal-Budget Recovery):** Four-start multistart clipped-voltage dynamic-index Levenberg–Marquardt (`A5_multistart_clipped_lm`) achieves lower median relative parameter error and lower holdout RMSE than single-start `A1_raw_lm` and `A2_clipped_lm` under an exact `700` forward-equivalent evaluation budget. (Exploratory Block 4B found single-start `A2_clipped_lm` did not beat `A1_raw_lm` on median error; basin selection via multistart was the dominant factor.)
2. **H-C2 (Out-of-Sample Design Selection):** After retiring the custom 3-term recoverability score following the Block 5 null (`w_e = w_c = 0.0`), test the non-vacuous classical contrast: `E_optimal` achieves lower `p90` tail risk and lower median relative error than `D_optimal` on `Regime_Test_FS` across unseen admissible protocols (`U1..U6`), while reporting `Regime_Test_RS_StrongAdapt` side by side without post-hoc selection.
3. **H-C3 (Circuit Discrimination):** Paired `E/I` perturbation with dual `E/I` readout (`P4 x O2`) separates `M_full` from `M_no_adapt`, `M_no_I_rec`, and `M_fast_E_fixed` with lower RMSE than single-population `E`-only step stimulation (`P1 x O1`).

No parameter, threshold, weight (`w_e, w_c`), or algorithm may be modified after owner signature. Held seeds `9901..9930` MUST remain untouched until signed execution is explicitly authorized.

## 2. Frozen Endpoints, Sample Size & Stopping Rules
- **Seed allocation:** `9901..9910` (H-C1), `9911..9920` (H-C2), `9921..9930` (H-C3).
- **Primary comparisons:** Paired Wilcoxon signed-rank test (two-sided, Holm–Bonferroni across the 3 primary hypotheses, familywise $\alpha = 0.05$).
- **Effect-size reporting:** Median paired difference, 95% bootstrap CI (`10,000` resamples), convergence fraction, tail risk (`p90`), and exact forward-equivalent evaluation + wall-clock cost.
- **Stopping rule:** Execute all 30 seeds once; report all positive, negative, and inconclusive outcomes verbatim without retuning or appending extra seeds.

## 3. Owner Authorization Gate
- **Signature:** `______________________` (Owner `HN`)
- **Date (ISO):** `__________`
- **Authorized Commit SHA:** `________________________________________`
