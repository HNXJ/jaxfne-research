# Prospective Confirmation Specification — `jdna-learn` V1

**Status:** **`UNSIGNED — OWNER-HELD`**  
**DO NOT EXECUTE** without explicit written authorization from the owner (`HN`).  
**Reserved confirmation seed bank (owner-locked):** `JDNA_LEARN_CONF_SEEDS_8 = [12027, 12028, 12029, 12030, 12031, 12032, 12033, 12034]`  
**Development seed bank (already consumed, disjoint):** `JDNA_LEARN_DEV_SEEDS_8 = [12018, 12019, 12020, 12021, 12022, 12023, 12024, 12025]`  
**Empirical firewall:** `empirical_omission_data_accessed = False` (no empirical omission data may enter any arm).  
**Series:** `S8` (`manifests/series_catalog.json`) · **Authority:** `jaxfne==0.5.19` (`jdna_learn_cascade_v1`).

---

## 1. Scientific Scope & Frozen Propositions

This single-shot prospective protocol tests whether the core `jdna-learn` ("Decompress and Fit") findings observed on `DEV_SEEDS_8` replicate without retuning on the disjoint held-out bank `JDNA_LEARN_CONF_SEEDS_8`:

| ID | Proposition | Primary Contrast | Direction & Threshold | Exact Test |
|---|---|---|---|---|
| **P1** | Zero-harm & ISS stability (Theorem 1) | `max_abs_diff` at `alpha_l=0`, `rho(Gamma)` | `max_abs_diff == 0.0` AND `rho(Gamma) < 1.0` on `F` and `F_large` | Deterministic |
| **P2** | Biological codec compression & Dale's law | `JDNA(10, 6, 100k)` (`8,192` sampled edges) | `genome_bytes < 2048`, `ratio > 1e7`, `dale_law_ok == True`, `w_dense_materialized == False` | Deterministic |
| **P3** | Beyond-window adaptation lift (`F_large`) | `N_ctx_ctc_d2 - B0_frozen_F_large` (`acc_overall`, `ce_overall`) | `Δacc > 0` AND `Δce < 0`, `p_sign_flip < 0.01` | Exact two-sided sign-flip (`n = 8`) |
| **P4** | Predictive-Routing write efficiency (`F_large`) | `N_ctx_ctc_d2 - B2_deltanet` and `N_ctx_ctc_d2 - no_PR` (`write_b2_pred`) | `Δwrite < -0.50`, `p_sign_flip < 0.01` | Exact two-sided sign-flip (`n = 8`) |
| **P5** | Scalar-pop axonal CTC repairs Stage 2B ch0 (`F`) | `N_ctx_ctc_d2 - N_ctx_ctc_ch0` (`stdp_coinc`) | `Δcoinc > 0`, `p_sign_flip < 0.01` | Exact two-sided sign-flip (`n = 8`) |
| **P6** | Rate-matching control integrity | `|Δ mean_sp_in|` (`d2 - no_osc`) on `F` and `F_large` | `|Δ| < 0.005` | Point estimate check |
| **P7** | Preserved honest negative: CTC vs uniform timing | `N_ctx_ctc_d2 - no_osc` (`stdp_coinc`, `acc_overall`) | Reported verbatim; **NOT** required positive | Exact two-sided sign-flip (`n = 8`) |
| **P8** | Rate-PR vs tuned DeltaNet parity (`F_large`) | `B3_rate_PR - B2_deltanet` (`acc_overall`, `write_b2_pred`) | Reported verbatim alongside `Δwrite` | Exact two-sided sign-flip (`n = 8`) |

## 2. Frozen Architectures & Hyperparameters

No parameter may be changed after this specification is signed:
- **Stage 2C module:** `jomission.jdna_learn.rung2_delayed_ctc.run_rung2_delayed_ctc_suite`
  - `n_substeps=20, n_pops=16, n_in=16, n_out=16, lr_fast=2.8, lr_consol=0.07, fast_homeo_alpha=0.55, pr_silence_thresh=0.22, pr_silence_slope=12.0, enable_reinstatement=True, lambda_fast=0.95`
  - `B2_deltanet` hyperparameters frozen from `DEV_SEEDS_8` seed `12018`: `eta = 3.0, lam = 0.94` (no re-tuning on confirmation seeds).
- **Stage 4 module:** `jomission.jdna_learn.stage4_scaleup.run_stage4_scaleup_suite`
  - `L_F=6, d_model=64, n_heads=4, d_ff=128, vocab_size=32, ctx_window=32, t_total=400`
  - `n_substeps=20, n_pops=32, n_in=32, n_out=32, lr_fast=3.6, lr_consol=0.07, fast_homeo_alpha=0.55, pr_silence_thresh=0.22, pr_silence_slope=12.0, enable_reinstatement=True, lambda_fast=0.95, ctc_delay_steps=2`
  - `B2_deltanet` hyperparameters frozen from `DEV_SEEDS_8` seed `12018`: `eta = 4.5, lam = 0.93` (no re-tuning on confirmation seeds).
- **Inferential unit:** Independent network/stream realization (`n = 8`). No time-step or token-level pseudoreplication.

## 3. Stopping, Multiplicity & Retirement Rules

1. **Single-shot execution:** Execute once upon explicit owner signature using `JDNA_LEARN_CONF_SEEDS_8`, via a dedicated fail-closed confirmation runner that freezes pretrained `f0`/`f_large` and `B2_deltanet` hyperparameters (`(3.0, 0.94)` / `(4.5, 0.93)`) from `DEV_SEEDS_8` seed `12018` without re-tuning on confirmation seeds.
2. **No post-hoc edits:** Failed propositions are sealed verbatim as `FAIL` / `UNCONFIRMED`; no threshold lowering, seed exclusion, or architecture substitution is permitted.
3. **Seed retirement:** Upon execution, `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` are permanently retired from future blind evaluation.
4. **Multiplicity:** Report exact sign-flip `p` values alongside Holm-Bonferroni adjusted `p` values across the confirmatory family `{P3, P4, P5}`.

## 4. Owner Authorization Block

- **Status:** `UNSIGNED — OWNER-HELD`
- **Authorized by:** *(pending HN signature)*
- **Date:** *(pending)*
- **Pre-execution SHA:** *(pending)*
