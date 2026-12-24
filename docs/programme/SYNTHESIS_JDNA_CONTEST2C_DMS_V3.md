# Synthesis — Autonomous Discovery Contest 2c (`jdna_contest2c_dms_v3`)

**Date:** 2026-12-24
**Branch:** `_temp_jdna_contest2c_dms` (base `89663af2`)
**Primary receipt:** `results/integrated_city/jdna_contest2c_dms_v3.json`
**Append-only ledger:** `results/integrated_city/contest2c_dms_ledger.jsonl`
**Runner:** `scripts/run_jdna_contest2c_dms_v3.py`
**Empirical omission firewall:** `empirical_omission_data_accessed = false`

## 1. Objective & Mechanism

Contest 2a (`v1`) and Contest 2b (`v2`, `0/282` public candidates passing) showed that without trial-boundary resets or oracle signals, equal-amplitude/duration Sample `S` and mid-delay Distractor `D` (`500 ms`, drive `9.5`) trap a symmetric 4-channel working-memory circuit between distractor overwrites (weak attractors) and cross-trial lock across the `1000 ms` `ITI + FX` gap (strong attractors).

Contest 2c (`v3`) adds **Tsodyks–Markram feedforward short-term synaptic depression (`x_ff`)** inside the continuous `jax.lax.scan`, exploiting the physical temporal asymmetry `gap(S -> D) = 500 ms` versus `gap(T -> S_{t+1}) = 1000 ms`:

- `u_ff_std in [0.0, 0.02]` (default `0.0`)
- `tau_ff_rec_ms in [200.0, 2500.0]` (default `900.0`)
- When `u_ff_std == 0.0`, `x_ff` remains identically `1.0` and `v3` reduces to `v2` (`atol=1e-6, rtol=1e-6` verified in `tests/test_jdna_contest2c_dms.py`).

All 7 noncompensatory gates from Contest 2b (`clean_acc >= 0.70`, `dist_acc >= 0.45`, `dist_auc >= 0.75`, `shuf_auc in [0.40, 0.60]`, `mean_rate in [1, 20] Hz`, `scaleup_ff_scale4 < 8.0`, `scaleup_paired_t_scale4 >= 4.0`, plus `all_finite`) are preserved verbatim. Zero trial-boundary resets and zero oracle signals are used.

## 2. Seed Firewall & Provenance

- **Public seeds:** `[9121, 9122]` (disjoint from Contest 2a `[9101, 9102]` and Contest 2b `[9111, 9112]`).
- **Hidden seeds (SHA-256 derived from the closed public ledger, evaluated once):** `[9678, 9372, 9600, 9839, 9551, 9412, 9418]`.
- **Execution runtime:** `58.06 s` on `JAX_PLATFORMS=cpu`.

## 3. Public Round Results (`[9121, 9122]`)

| Candidate | Bytes | `#` | `clean` | `dist` | `auc` | `shuf` | `ovw` | `carry` | Rate (Hz) | `FF (s=4)` | `t (s=4)` | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `C2C_0_NoWM_Control` | 30 | 1 | 0.156 | 0.000 | 0.273 | 0.490 | 1.000 | 0.348 | 4.88 | 0.871 | -2.59 | False |
| `C2C_1_V1_C5_Baseline` | 48 | 2 | 1.000 | 0.000 | 0.688 | 0.410 | 1.000 | 0.348 | 5.31 | 1.011 | -1.43 | False |
| `C2C_2_NoFFSTD_Ablation` | 114 | 7 | 1.000 | 0.000 | 0.688 | 0.418 | 1.000 | 0.348 | 5.12 | 2.963 | 2.68 | False |
| `C2C_3_NoAdapt_Ablation` | 116 | 7 | 0.453 | 0.344 | 0.643 | 0.479 | 0.328 | 0.481 | 5.44 | 2.067 | 1.44 | False |
| `C2C_4_FFSTD_Bistable_Full` | 116 | 7 | 1.000 | 0.781 | 0.900 | 0.438 | 0.219 | 0.218 | 4.77 | 1.510 | 7.37 | **True** |
| `C2C_5_FFSTD_Compact_Mid` | 95 | 6 | 0.969 | 0.797 | 0.930 | 0.426 | 0.203 | 0.197 | 5.01 | 1.496 | 7.90 | **True** |
| `C2C_6_FFSTD_MinimalBytes` | 95 | 6 | 0.984 | 0.797 | 0.928 | 0.416 | 0.203 | 0.176 | 5.21 | 1.928 | 9.62 | **True** |
| `C2C_7_UnbalancedNoise_Control` | 126 | 6 | 0.969 | 0.797 | 0.930 | 0.426 | 0.203 | 0.197 | 5.01 | 1.416 | 9.61 | True |

### Double Dissociation via Single-Mechanism Ablations

Relative to `C2C_4_FFSTD_Bistable_Full` (`clean=1.000, dist=0.781, ovw=0.219, carry=0.218`):

- Disabling feedforward STD (`C2C_2_NoFFSTD_Ablation`, `u_ff_std=0.0`) collapses `dist_acc` from `0.781` to `0.000` (`ovw: 0.219 -> 1.000`), while `clean_acc` stays `1.000`.
- Disabling slow adaptation (`C2C_3_NoAdapt_Ablation`, `g_adapt=0.0`) collapses `clean_acc` from `1.000` to `0.453` (`carry: 0.218 -> 0.481`) and `dist_acc` to `0.344`.
- In public exploration (`[9121, 9122]`), feedforward STD without cooperative NMDA Hill + slow adaptation yielded `0/840` (`S1_min`) and `0/1260` (`S3_ultra`) passing candidates.

## 4. Hidden Round Results (7 Hash-Derived Seeds)

Top-3 public finalists ranked by `(structural_bytes, n_numeric_constants, submission_idx)`:

| Finalist | Bytes | `#` | `clean` | `dist` | `auc` | `shuf` | `ovw` | `carry` | Rate (Hz) | `FF (s=4)` | `t (s=4)` | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`C2C_5_FFSTD_Compact_Mid`** (winner) | 95 | 6 | 0.991 | 0.754 | 0.892 | 0.467 | 0.246 | 0.201 | 5.02 | 1.443 | 9.89 | **True** |
| `C2C_6_FFSTD_MinimalBytes` | 95 | 6 | 0.987 | 0.759 | 0.898 | 0.454 | 0.241 | 0.200 | 5.22 | 1.879 | 10.11 | **True** |
| `C2C_4_FFSTD_Bistable_Full` | 116 | 7 | 0.991 | 0.643 | 0.869 | 0.462 | 0.357 | 0.223 | 4.78 | 1.451 | 9.54 | **True** |

**Winner genome (`C2C_5_FFSTD_Compact_Mid`, 95 B, 6 numeric constants, tie-broken by `submission_idx` ahead of `C2C_6` at 95 B, 6#):**

```json
{"g_adapt":0.55,"g_nmda":1.3,"lat_inh":1.6,"nmda_half":0.35,"nmda_hill_n":2.0,"u_ff_std":0.003}
```

## 5. Timing-Jitter Diagnostic & Explicit Limitations

Read-only diagnostic on `C2C_5_FFSTD_Compact_Mid` across the 7 hidden seeds (informational only; not a selection criterion):

| Condition | `D1` range (ms) | `ITI` range (ms) | `clean` | `dist` | `auc` | `ovw` | `carry` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `d1_iti_350_650ms` | `[350, 650]` | `[350, 650]` | 0.973 | 0.723 | 0.888 | 0.272 | 0.261 |
| `d1_long_750_1000ms` | `[750, 1000]` | `[500, 500]` | 0.996 | 0.156 | 0.705 | 0.844 | 0.334 |
| `iti_short_250_400ms` | `[500, 500]` | `[250, 400]` | 0.857 | 0.589 | 0.842 | 0.357 | 0.260 |

Explicit limitations:

1. **Temporal-window dependence:** When `D1` is prolonged to `750–1000 ms`, `x_ff` recovers substantially before distractor `D` arrives (`tau_ff_rec_ms = 900 ms`), causing distractor overwrites to rise to `0.844` and `dist_acc` to drop to `0.156`.
2. **Unbalanced-noise control passed:** `C2C_7_UnbalancedNoise_Control` (`balanced_1_over_sqrt_n=False`) still passed all 7 gates (`ff=1.416, t=9.61`) because the cooperative NMDA Hill bistable attractor absorbs the `2x` noise inflation at `scale_n = 4`.
3. **Minimal-byte tie:** `C2C_5` and `C2C_6` tie on `(95 B, 6#)`; `C2C_5` wins by deterministic `submission_idx`, while `C2C_6` achieved slightly higher hidden `dist_acc` (`0.759` vs `0.754`), `dist_auc` (`0.898` vs `0.892`), and `scaleup_paired_t_scale4` (`10.11` vs `9.89`).
4. **Qualitative species bridge:** `mouse`, `macaque`, and `human` `jdna_species` replays are deterministic structural scaffolds only, with no empirical connectivity claims.
