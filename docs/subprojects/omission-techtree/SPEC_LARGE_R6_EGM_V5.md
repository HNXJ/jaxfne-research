# Pre-Execution Specification: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v5` — `n = 40` Statistical Power Upgrade)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R6 v4` `PARTIAL_NEGATIVE` (`origin/dev@fce0ee02`, `5/6` PASS [`LR6-G1`, `LR6-G3`, `LR6-G4`, `LR6-G5`, `LR6-G6`], `0/330` aborts, `max_r50 = 0.9262`, `T_sel = +0.5184`, `Rep GO = +4.253 Hz`, `Nov GO = +8.247 Hz`; `LR6-G2` failed on `expch_lo_sstd_ablation = +1.736 Hz, SD = 5.180 Hz, p_sf = 0.159`; `v1–v4` preserved immutably)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R6_V5_DEV_SEEDS_40 = [16431..16470]`** (`dt = 0.05 ms` on `[16431..16436]`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, `Large R5` `[16201..16220]`, `Large R6 v1` `[16241..16260]`, reserved `R7–R8` `[16261..16300]`, `Large R3 v4–v6` `[16301..16360]`, `Large R4 v2` `[16361..16370]`, `Large R6 v2` `[16371..16390]`, `Large R6 v3` `[16391..16410]`, and `Large R6 v4` `[16411..16430]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r6_fourglo_v5.json` (`v1–v4` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r6_v5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1–v4` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta vs `Large R6 v4`: Sample Size `n: 20 → 40`

- **Zero circuit or parameter delta vs `v4`:** `LARGE_R6_V5_BASE_PARAMS == LARGE_R6_V4_BASE_PARAMS` (`motor_gain = 0.32`, `kd_sens_pA = 70.0`, `kp_sens_pA = 180.0`, `d_obs_clip = 8.0`, `tau_readout_s = 0.04`), and all `30` `EGMParams()` fields (`x_static_nostd = 0.65`, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, etc.) are identical to `Lite R6 v4`, `Mid R6`, and `Large R6 v1–v4`.
- **Single delta:** pre-registered sample size **`n: 20 → 40`** fresh seeds (`[16431..16470]`), yielding `600` `dt = 0.1 ms` main trials (`40 × 15`) + `30` `dt = 0.05 ms` trials (`6 × 5` on `[16431..16436]`) = `630` total trials. Under unchanged `LR6-G1`, requiring `0/600` main aborts is strictly harder than `0/300`.

## 2. Power Justification (Two Independent `n = 20` Cohorts at `mg = 0.32, kd = 70.0`)

| Cohort (seeds) | Trials / Aborts | `expch_lo_v1_ch` | `expch_lo_v1_ch_nostd` | `expch_lo_sstd_ablation` (`SD`, `p_sf`) |
|---|---:|---:|---:|---:|
| Spent `v1` diagnostic (`[16241..16260]`, 7 core conds) | `140/140` / `0` | `+3.750 Hz` (`p_sf = 7.63e-6`) | `+1.597 Hz` (`p_sf = 0.00391`) | `+2.153 Hz` (`SD = 2.340`, `p_sf = 3.05e-4`) |
| `Large R6 v4` (`[16411..16430]`, all 15 conds + `dt=0.05`) | `330/330` / `0` | `+3.056 Hz` (`p_sf = 7.48e-4`) | `+1.319 Hz` (`p_sf = 0.110`) | `+1.736 Hz` (`SD = 5.180`, `p_sf = 0.159`) |

- Combined across `470` completed trials at `mg = 0.32, kd = 70.0`: `0/470` aborts.
- Indicative `expch_lo_sstd_ablation` planning effect (descriptive only, never pooled for gating): mean `~+1.944 Hz` (`(2.153 + 1.736) / 2`), RMS `SD ~4.019 Hz` (`sqrt((2.340^2 + 5.180^2) / 2)`), standardized effect `d ~0.484` → normal-approximation two-sided `α = 0.05` power rises from `~58%` at `n = 20` to `~86%` at `n = 40`.
- **Sensitivity caveat:** if true variance resembles `v4`-only (`mean = 1.736 Hz`, `SD = 5.180 Hz`, `d = 0.335`), two-sided normal-approximation power at `n = 40` drops to `~56%`; display `ci95` at `n = 40` uses `1.96 · SE` (Wald, vs `t_{39,0.975} = 2.023`; gates depend only on `p_sf_two_sided < 0.05`).

## 3. Deterministic Sign-Flip Inference for `n > 20`

Because exact enumeration of `2^40` sign assignments is intractable, `_large_r6_pair_contrast` dispatches by sample size:
- **`n <= 20`:** delegates verbatim to `_pair_contrast` (exact `2^n`, bit-identical to `v1–v4`, no `p_sf_method` key).
- **`n > 20`:** deterministic chunked (`25,000` draws/chunk) Phipson–Smyth Monte Carlo two-sided sign-flip test with **`B = 100,000`** draws and fixed **`seed = 20261231`**: `p_sf_two_sided = (ge + 1) / (B + 1)` (`1.0` when `obs == 0.0`, `NaN` when any difference is non-finite), tagged `p_sf_method = "mc_sign_flip_100000_seed20261231"`.

## 4. Qualification Gates (`LR6-G1..LR6-G6`, 100% Unchanged)

Identical thresholds to [`SPEC_LARGE_R6_EGM.md`](SPEC_LARGE_R6_EGM.md) §2 (`600` `dt = 0.1 ms` main trials + `30` `dt = 0.05 ms` trials on `[16431..16436]` = `630` total trials). Zero threshold relaxation, zero pooling with `v4` or spent diagnostic seeds; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.
