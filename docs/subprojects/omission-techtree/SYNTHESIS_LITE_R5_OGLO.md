# Synthesis: Tier 1 `Lite` — Rung 5 (`fixation oglo`)

**Date:** 2026-12-28  
**Author:** HN  
**Status:** `CHECKPOINTED_PENDING_RULING` (`v4`, `n = 20` disjoint seeds `[14201..14220]`: **`255/255` completed trials, `0` aborts**, `14/14` scientific contrasts `p <= 0.02965`, `R5-G1/G3/G4b/G4c/G4d/G5/G6 = True`; independent non-writer critic `f1f13486`: **`VERDICT: ACCEPT`, 95/100**; sole failed sub-check across all 10 gate keys is `NoStim p_temp_om_mean = 0.0606 ± 0.0303` vs frozen `< 0.05`, while `NoStim e_om_mean = 0.00000` exact — all 4 lineage receipts `v1–v4` preserved verbatim with zero gate relaxations; `R6` remains `LOCKED` pending owner ruling)  
**Parent baseline:** `origin/dev@4d8767b0` (Lite Rung 4 `fixation glo` `v2` `QUALIFIED`, critic `ACCEPT` 93/100)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu` (`JAX_PLATFORMS=cpu`)  
**Receipts (all preserved verbatim):**
- `v4` (primary `n = 20` checkpoint): `works/fixation-oglo/data/techtree_lite_r5_oglo_v4.json` (`[14201..14220]`, `passed = false`, `7/10` gate keys `True`)
- `v3` (negative): `works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json` (`[14191..14200]`, `passed = false`, `7/10` gate keys `True`)
- `v2` (negative): `works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json` (`[14181..14190]`, `passed = false`, `5/10` gate keys `True`)
- `v1` (negative): `works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json` (`[14171..14180]`, `passed = false`, `9/10` gate keys `True`)  
**Spec:** [`SPEC_LITE_R5_OGLO.md`](SPEC_LITE_R5_OGLO.md) (pre-execution critic `51389b5f`, `VERDICT: ACCEPT` 93/100; addenda §4–§6)  
**Total disjoint dev seeds evaluated:** `50` (`[14171..14220]`; strictly disjoint from R1–R4, pilots `[14135..14138]`, and locked confirmatory ranges `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle omission/stimulus/identity/slot/condition flags · continuous non-reset `state` carry · `w_scale` 100% frozen Lite R3/R4

## 1. Gate Summary (`v4`, `n = 20` seeds `[14201..14220]`, `elapsed = 678.2 s`)

| Gate | Criterion | Observed (`v4`, `n = 20`) | Status |
|---|---|---|---|
| `R5-G1` | R4 cross-path parity (`g_om=0`), `psth_complete`, `0` aborts & zero pre-`P4` leakage | `max_rate_diff = 0.0`, `max_v_corr_diff = 0.0`, `max_yhat_diff = 0.0`, `max_t_mat_diff = 0.0`, `max_e_prev_diff = 0.0`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `total_aborts = 0`, `max_pre_p4_leak_hz = 0.0` | **PASS** |
| `R5-G2` | Physiological admissibility, bounds & `NoStim` stationarity | `all_finite = True`, `max_cell_rate = 12.96 Hz`, `AAAA_omit` rates `E ∈ [4.39, 5.93]`, `PV ∈ [7.42, 9.16] Hz`, `NoStim` E drift `(-0.0177, -0.0177, -0.0174) Hz`, `NoStim e_om_mean = [0.0, 0.0]`; **sole miss:** `NoStim p_temp_om_mean = 0.06057` (`SE = 0.0303`) vs `< 0.05` (`+0.0106`, `0.35 SE`) | **FAIL (sole sub-check)** |
| `R5-G3` | Continuous `16.6 s` fixation preservation | `20/20` (`100%`) complete in all `12` conditions (`240/240`), max condition `mean_active_error = 0.266` (`< 0.50`) | **PASS** |
| `R5-G4a` | Endogenous tempo entrainment specificity (`p_temp` in `[807..815)`) | `AAAA_omit = 0.381`, `AAAB_omit = 0.534`, `AAAA_omit - Jitter = +0.289` (`19/20`, `p = 0.000092`), `AAAA_omit - Co-omit = +0.367` (`20/20`, `p = 0.000002`); **sole miss:** `NoStim p_temp_om_mean = 0.06057` vs `< 0.05` | **FAIL (same sub-check)** |
| `R5-G4b` | Unexpected omission vs controls & `V1` sensory silence (`[807..815)`) | `PFC AAAA_omit - NoStim = +1.701 Hz` (`p = 0.029648`), `AAAB_omit - NoStim = +3.429 Hz` (`p = 0.000668`), `- Jitter = +2.622` (`p = 0.002853`), `- Co-omit = +2.318` (`p = 0.001987`), `V1 dev - omit = +2.153` (`p = 0.000015`), `V1 std - omit = +1.745` (`p = 0.000040`) | **PASS** |
| `R5-G4c` | Identity-selective omission flip & `C0_NoCtx` collapse (`[807..815)`) | `id_flip = +16.042 Hz` (`19/20`, `p = 0.000008`), `PFC AAAA_omit - C0 = +1.953` (`p = 0.006210`), `AAAB_omit - C0 = +3.819` (`p = 0.000042`), `id_flip(Full - C0) = +15.104 Hz` (`18/20`, `p = 0.000097`) | **PASS** |
| `R5-G4d` | R4 `GLO` backward compatibility (`[805..813)`) | `V1 dev - std = +2.005 Hz` (`20/20`, `p = 0.000002`), `PFC dev - std = +3.611 Hz` (`18/20`, `p = 0.000008`) | **PASS** |
| `R5-G5` | `dt = 0.05 ms` robustness & exact determinism | `dt = 0.05 ms` (`[14201..14203]`): `15/15` completed, `0` aborts, `max = 12.59 Hz`, `PFC(AAAA_omit - NoStim) = +6.77 Hz`, `id_flip = +23.26 Hz`; repeat-run (`AAAA_omit`, `14201`) `max_rel_diff = 0.0` | **PASS** |
| `R5-G6` | Visualization contract `V0–V3` & firewall | All 4 Okabe–Ito figures generated and visually inspected (§5); `empirical_omission_data_accessed = false` | **PASS** |

## 2. Exact `v4` Contrasts (`n = 20`, Exact `2^20` Two-Sided Paired Sign-Flip `p`)

| Contrast | Mean | 95% CI (`z = 1.96`) | `n_pos` | Exact `2^20` `p` |
|---|---:|---:|---:|---:|
| `ptemp(AAAA_omit - Jitter)` | `+0.289` | `[+0.19, +0.39]` | `19/20` | `0.000092` |
| `ptemp(AAAA_omit - Co-omit)` | `+0.367` | `[+0.28, +0.45]` | `20/20` | `0.000002` |
| `PFC(AAAA_omit - NoStim)` | `+1.701 Hz` | `[+0.30, +3.10]` | `13/20` | `0.029648` |
| `PFC(AAAB_omit - NoStim)` | `+3.429 Hz` | `[+1.84, +5.02]` | `17/20` | `0.000668` |
| `PFC(AAAA_omit - Jitter)` | `+2.622 Hz` | `[+1.19, +4.05]` | `17/20` | `0.002853` |
| `PFC(AAAA_omit - Co-omit)` | `+2.318 Hz` | `[+1.12, +3.51]` | `17/20` | `0.001987` |
| `V1(AAAA_dev - AAAA_omit)` | `+2.153 Hz` | `[+1.49, +2.82]` | `18/20` | `0.000015` |
| `V1(AAAA_std - AAAA_omit)` | `+1.745 Hz` | `[+1.15, +2.34]` | `19/20` | `0.000040` |
| `Identity flip: bias(AAAA_omit - AAAB_omit)` | **`+16.042 Hz`** | `[+11.76, +20.32]` | `19/20` | **`0.000008`** |
| `PFC(AAAA_omit - C0_AAAA_omit)` | `+1.953 Hz` | `[+0.74, +3.17]` | `14/20` | `0.006210` |
| `PFC(AAAB_omit - C0_AAAB_omit)` | `+3.819 Hz` | `[+2.38, +5.26]` | `17/20` | `0.000042` |
| `Identity flip (Full - C0_NoCtx)` | **`+15.104 Hz`** | `[+9.35, +20.86]` | `18/20` | **`0.000097`** |
| `R4 compat: V1(AAAA_dev - AAAA_std)` | `+2.005 Hz` | `[+1.58, +2.43]` | `20/20` | `0.000002` |
| `R4 compat: PFC(AAAA_dev - AAAA_std)` | `+3.611 Hz` | `[+2.56, +4.67]` | `18/20` | `0.000008` |
| *Un-gated boundary:* `PFC(AAAA_omit - AAA__std)` | `-0.755 Hz` | `[-2.29, +0.78]` | `7/20` | `0.353226` |
| *Un-gated ephaptic:* `PFC(AAAA_omit - Alpha0)` | `+1.250 Hz` | `[-0.50, +3.00]` | `14/20` | `0.180187` |
| *Un-gated ephaptic:* `PFC(AAA__std - Alpha0)` | **`+3.854 Hz`** | `[+2.21, +5.49]` | `17/20` | **`0.000267`** |

### Realized Omission Current Proportionality (`v4`, `g_om_pA = 480.0`, `e_om_thr = 0.15`)

- Reference currents: `stim_pA = 220.0 pA`, `g_ctx_pA = 640.0 pA`, `g_om_pA = 480.0 pA`.
- `AAAA_omit`: `I_om_A` mean **`66.75 pA`**, peak **`130.20 pA`** (`< stim_pA`).
- `AAAB_omit`: `I_om_B` mean **`153.62 pA`**, peak **`258.36 pA`** (`≈ stim_pA`).

## 3. Complete Lineage Progression (`v1–v4`, `50` Disjoint Seeds, Zero Gate Relaxations)

| Lineage | Seeds (`n`) | Config (`g_om_pA`, `e_om_thr`) | `dt = 0.1 / 0.05` ok | Gates True | Key Outcome |
|---|---|---|---|---:|---|
| **`v1`** | `[14171..14180]` (`10`) | `400.0`, `0.0` | `120/120`, `14/15` | `9/10` | All `G1–G4d, G6` passed (`id_flip = +14.48 Hz`); sole miss `R5-G5` (`1/15` `dt=0.05` abort on `14172 / AAAA_omit`). |
| **`v2`** | `[14181..14190]` (`10`) | `300.0`, `0.0` | `119/120`, `15/15` | `5/10` | `R5-G5` passed (`15/15`), but `300 pA` underpowered `PFC(AAAA_omit - NoStim)` (`+0.382`, `p = 0.637`) and `1/120` `AAAB_omit` aborted. |
| **`v3`** | `[14191..14200]` (`10`) | `480.0`, `0.15` | `120/120`, `15/15` | `7/10` | Solved stability (`135/135`, `0` aborts, `max final_r = 0.507`); `G4a/G4c/G5` passed (`id_flip = +16.77 Hz`); 3 `160 ms` `n=10` contrasts missed `p < 0.05`. |
| **`v4`** | `[14201..14220]` (`20`) | `480.0`, `0.15` | **`240/240`, `15/15`** | `7/10` | **All `14/14` scientific contrasts `p <= 0.02965`**, `0` aborts, `NoStim e_om = 0.00000`; sole miss `NoStim p_temp = 0.0606 ± 0.0303` vs `< 0.05`. |

### Replicated Un-Gated Ephaptic Finding Across All 4 Disjoint Cohorts (`43/50` Seeds Positive)

| Cohort | Seeds (`n`) | `PFC(AAA__std - Alpha0)` | `n_pos` | Exact `p_sf` |
|---|---|---:|---:|---:|
| `v1` | `[14171..14180]` (`10`) | `+3.420 Hz` | `7/10` | `0.04492` |
| `v2` | `[14181..14190]` (`10`) | `+4.080 Hz` | `10/10` | `0.00195` |
| `v3` | `[14191..14200]` (`10`) | `+3.455 Hz` | `9/10` | `0.00586` |
| `v4` | `[14201..14220]` (`20`) | `+3.854 Hz` | `17/20` | `0.000267` |

## 4. Open Boundary & Single Owner Ruling Needed

1. **Mechanistic boundary (`AAA__std`):** Across `v4` (`n = 20`), `PFC(AAAA_omit - AAA__std) = -0.755 Hz` (`p = 0.353`). As scoped in `SPEC_LITE_R5_OGLO.md` §1, the minimal resonator + `2 × 2` Hebbian `T` architecture does not solve exact 3-item vs 4-item sequence termination — that belongs to **Rung 6 (`fixation fourglo`)**.
2. **Decision for HN (`R5` closure / unlocking `R6`):**
   - **Option A (Recommended):** Grant an explicit documented waiver for the `NoStim p_temp = 0.0606 ± 0.0303` vs `< 0.05` margin (given `NoStim e_om_mean = 0.00000` exact, `255/255` `0`-abort stability, and `14/14` contrasts `p <= 0.02965` across `n = 20`) and mark `Lite R5` `QUALIFIED_WITH_NOTE`, unlocking **Lite Rung 6 (`fixation fourglo`)**.
   - **Option B:** Keep `R6` locked and authorize one fresh-seed `v5` run with `th_temp = 0.16` (modest noise rejection lift above `0.12`).

## 5. Visualization Contract (`V0–V3`, Visually Inspected)

- **V0:** [`figures/lite_r5_v0_schematic.png`](figures/lite_r5_v0_schematic.png) — Lite `AdexEph + sSTD + Hebbian T + K=5 Resonator Bank` schematic with clean `e_om` label clearance + Okabe–Ito ephaptic kernel (`0 cross-area / 2346 pairs`).
- **V1:** [`figures/lite_r5_v1_spont_raster.png`](figures/lite_r5_v1_spont_raster.png) — 1.0 s spontaneous raster (`alpha = 0.02`, `seed = 14201`, `max = 13.0 Hz`, `v_corr = 0.2266`).
- **V2:** [`figures/lite_r5_v2_closed_loop.png`](figures/lite_r5_v2_closed_loop.png) — Continuous `16.6 s` closed-loop OGLO hold (`r < 1.0`, `0` aborts), showing `p_temp` and `e_om[A/B]` with separate per-arm time axes.
- **V3:** [`figures/lite_r5_v3_atlas.png`](figures/lite_r5_v3_atlas.png) — 20-seed summary atlas: Panel A (tempo entrainment), Panel B (`PFC` omission vs controls with flat `V1`), Panel C (`PFC(S)` identity flip `+16.0 Hz` and `C0_NoCtx` collapse).
