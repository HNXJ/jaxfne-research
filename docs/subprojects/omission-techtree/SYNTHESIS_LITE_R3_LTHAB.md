# Synthesis: Tier 1 `Lite` — Rung 3 (`fixation longterm habituation`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `QUALIFIED` (6/6 gates and 9/9 sub-gates `True` on `v4b`; independent non-writer critic `c39caba2` returned **`VERDICT: ACCEPT`, 95/100** — `P0: none`, `P1: none`, 3 stale `P2` docstrings/spec strings resolved — Lite Rung 4 `fixation glo` unlocked)  
**Parent baseline:** `origin/dev@a10c9538` (Lite Rung 2 `QUALIFIED`, critic `ACCEPT` 91/100)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu` (`JAX_PLATFORMS=cpu`)  
**Receipt:** `works/fixation-oglo/data/techtree_lite_r3_lthab_v1.json`  
**Spec:** [`SPEC_LITE_R3_LTHAB.md`](SPEC_LITE_R3_LTHAB.md) (pre-execution critic `af1ad2a2`, `VERDICT: ACCEPT` 94/100)  
**Seeds:** `LITE_R3_DEV_SEEDS_10 = [14141..14150]` (strictly disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, and locked confirmatory `[14127..14134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/flash flags in `x` update · continuous non-reset `state` carry · `I_flash_pA` added symmetrically outside `max_sens_pA = 340.0` clamp

## 1. Mechanism & Timeline (`v4b`, `LiteR3Params`)

- **Frozen R1/R2 substrate preserved:** `V1, V4, PFC`, `N = 135` (`3 layers × (12 E + 3 PV)`/area), `dt = 0.1 ms`, `alpha = 0.02 1/ms`.
- **Strictly causal slow synaptic depression (`sSTD`):** Vesicle resource `x ∈ [0.45, 1.0]` (`tau_fast = 0.10 s`, `tau_rec = 4.5 s`, `u_dep = 1.20 /(Hz·s)`, `r_set = 14.0 Hz`) updated strictly from `sp_counts` (zero `is_flash` input).
- **Selective depression scope:** Foveal gaze drive `drives[ch]` remains non-habituating; `x` depresses the luminance-flash afferent (`x * flash_pA`) and cortical `E→E` edges with a `50%` non-depressing baseline fraction (`w_scale = 0.5 + 0.5 * x[pre]`). Setting `u_dep = 0.0` (`C0_FastOnly`) exact-reduces bitwise to frozen R2.
- **Continuous non-reset timeline:** `active_duration_s = 16.0 s`, `max_total_s = 23.0 s`, `flash_pA = 180.0 pA`, `flash_duration_steps = 5` (`100 ms`), `FLASH_START_STEPS = (230, 280, 330, 380, 430, 480, 750)` (`5.3 s` silent recovery between `F6` end and `F_rec` onset; `exp(-5.3 / 4.5) = 0.308`, `~69%` decay).

## 2. Gate Summary (`6/6 PASS`, `9/9` sub-gates, `elapsed = 460.37 s`)

| Gate | Criterion | Observed | Status |
|---|---|---|---|
| `R3-G1` | Frozen parity, `psth_complete`, zero aborts & zero pre-`F1` leakage | `max|ΔV| = 0.0 mV`, `spike_diff = 0`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `total_aborts = 0`, pre-`F1` `max|Δr| = 0.0 Hz` across all 3 pairs | **PASS** |
| `R3-G2` | Physiological admissibility, `x` bounds & `NoFlash_Hab` stationarity | `all_finite = True` (all 6 arms), `x_syn ∈ [0.45, 1.0]`, `max_cell_rate = 12.05 Hz`; `HabFull` area rates `E ∈ [4.23, 4.87]`, `PV ∈ [7.84, 9.22] Hz`; `NoFlash_Hab` E drift `V1 -0.08`, `V4 -0.12`, `PFC -0.14 Hz` | **PASS** |
| `R3-G3` | Continuous 16 s fixation preservation (`HabFull`, `n = 10`) | `10/10` (`100%`), `mean_active_error = 0.2137` (`95% CI [0.1890, 0.2385]`), `Δerr(Hab - No) = +0.0165` (`95% CI [-0.0160, +0.0490]`, `p = 0.2734`) | **PASS** |
| `R3-G4a` | Habituation depth (`HabFull`, `H_drop = F1 - mean(F5, F6)`) | `V1 +3.80` (`9/10`, `p = 0.00391`), `V4 +4.40` (`10/10`, `p = 0.00195`), `PFC +3.75 Hz` (`9/10`, `p = 0.00586`) | **PASS** |
| `R3-G4b` | Falsifier separation (`HabFull - C0_FastOnly` `H_drop`) | `V1 +3.91` (`p = 0.00781`), `V4 +4.99` (`p = 0.00586`), `PFC +4.32 Hz` (`p = 0.00781`) | **PASS** |
| `R3-G4c` | Spontaneous recovery (`Rec = F_rec - mean(F5, F6)`) | `V1 +3.54` (`rec_frac = 0.933`, `p = 0.00781`), `V4 +4.42` (`1.005`, `p = 0.00195`), `PFC +3.38 Hz` (`0.901`, `p = 0.00586`) | **PASS** |
| `R3-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` (3 seeds) & determinism | `dt = 0.05 ms`: `3/3` completed, `0` aborts, `max = 12.04 Hz`, `H_drop = (3.32, 3.67, 3.70)`, `Rec = (3.40, 4.82, 5.09) Hz`; repeat-run `max_rel_diff = 0.000000` | **PASS** |
| `R3-G6` | Visualization contract `V0–V3` | All 4 Okabe–Ito figures generated and visually inspected (§6) | **PASS** |

## 3. Closed-Loop Fixation Preservation (`n = 10` seeds `[14141..14150]`)

| Arm | `flash_pA` | `u_dep` | `alpha` (`1/ms`) | Success | Mean Active Error | SD | 95% `t_9` CI | Final Radius | `x_syn` Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HabFull` | `180` | `1.2` | `0.02` | `10/10` | `0.2137` | `0.0346` | `[0.1890, 0.2385]` | `0.1985` | `[0.45, 1.0]` |
| `NoFlash_Hab` | `0` | `1.2` | `0.02` | `10/10` | `0.1973` | `0.0314` | `[0.1748, 0.2197]` | `0.1078` | `[0.45, 1.0]` |
| `C0_FastOnly` | `180` | `0.0` | `0.02` | `10/10` | `0.1687` | `0.0275` | `[0.1490, 0.1883]` | `0.1318` | `[1.0, 1.0]` |
| `NoFlash_C0` | `0` | `0.0` | `0.02` | `10/10` | `0.1667` | `0.0376` | `[0.1397, 0.1936]` | `0.1358` | `[1.0, 1.0]` |
| `HabFull_alpha000` | `180` | `1.2` | `0.0` | `10/10` | `0.1320` | `0.0252` | `[0.1140, 0.1500]` | `0.0877` | `[0.45, 1.0]` |
| `NoFlash_alpha000` | `0` | `1.2` | `0.0` | `10/10` | `0.1004` | `0.0097` | `[0.0935, 0.1073]` | `0.0766` | `[0.45, 1.0]` |

Trial-averaged `HabFull` firing rates: `V1 E 4.23 / PV 9.22`, `V4 E 4.81 / PV 7.92`, `PFC E 4.87 / PV 7.84 Hz` (`max_cell_rate = 12.05 Hz`). `NoFlash_Hab` stationarity (`r_late - r_early`): `E = (-0.08, -0.12, -0.14) Hz`, `PV = (+0.10, -0.04, +0.26) Hz`.

## 4. Habituation Staircase, Recovery, Falsifier & Ephaptic Ablation

### Flash-by-flash evoked E `Δr` (Hz, `[0, 120) ms`, `n = 10`)

| Arm | Area | `F1` | `F2` | `F3` | `F4` | `F5` | `F6` | `F_rec` | `H_drop` | `Rec` | `rec_frac` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HabFull` | `V1` | `17.27` | `15.37` | `14.49` | `15.05` | `13.29` | `13.66` | `17.01` | `3.80` (`p=0.00391`) | `3.54` (`p=0.00781`) | `0.933` |
| `HabFull` | `V4` | `16.83` | `14.19` | `13.33` | `14.21` | `12.48` | `12.38` | `16.85` | `4.40` (`p=0.00195`) | `4.42` (`p=0.00195`) | `1.005` |
| `HabFull` | `PFC` | `15.28` | `12.99` | `12.82` | `11.97` | `11.57` | `11.48` | `14.91` | `3.75` (`p=0.00586`) | `3.38` (`p=0.00586`) | `0.901` |
| `C0_FastOnly` | `V1` | `19.35` | `19.49` | `19.79` | `19.56` | `19.81` | `19.12` | `20.30` | `-0.12` (`p=0.883`) | `0.83` (`p=0.373`) | — |
| `C0_FastOnly` | `V4` | `18.47` | `20.32` | `19.10` | `18.91` | `19.31` | `18.82` | `20.42` | `-0.59` (`p=0.332`) | `1.35` (`p=0.230`) | — |
| `C0_FastOnly` | `PFC` | `16.99` | `19.51` | `17.01` | `18.12` | `17.69` | `17.43` | `19.24` | `-0.57` (`p=0.373`) | `1.68` (`p=0.160`) | — |
| `HabFull_alpha000` | `V1` | `18.10` | `15.46` | `13.80` | `15.95` | `15.21` | `15.21` | `16.76` | `2.89` (`p=0.00195`) | `1.55` (`p=0.0918`) | `0.536` |
| `HabFull_alpha000` | `V4` | `17.25` | `14.21` | `13.22` | `15.49` | `14.14` | `14.28` | `15.51` | `3.03` (`p=0.00391`) | `1.30` (`p=0.184`) | `0.427` |
| `HabFull_alpha000` | `PFC` | `15.51` | `13.19` | `12.99` | `15.19` | `13.66` | `13.40` | `14.61` | `1.98` (`p=0.0469`) | `1.08` (`p=0.348`) | `0.544` |

### Falsifier separation (`HabFull - C0_FastOnly` `H_drop`, paired two-sided exact sign-flip, `n = 10`)

- `V1`: `+3.91 Hz` (`SD = 3.38`, `95% CI [1.49, 6.33]`, `8/10`, `p = 0.00781`)
- `V4`: `+4.99 Hz` (`SD = 3.54`, `95% CI [2.45, 7.52]`, `9/10`, `p = 0.00586`)
- `PFC`: `+4.32 Hz` (`SD = 3.20`, `95% CI [2.03, 6.60]`, `8/10`, `p = 0.00781`)

### Paired CRN ephaptic ablation (`alpha = 0.02 - 0.0`, `n = 10`)

| Area | `H_drop` diff (Hz) | `p_sf` | `Rec` diff (Hz) | `p_sf` | `F1` diff (Hz) | `p_sf` |
|---|---:|---:|---:|---:|---:|---:|
| `V1` | `+0.90` (`[-2.24, +4.05]`) | `0.529` | `+1.99` (`[-0.99, +4.98]`) | `0.180` | `-0.83` (`[-3.06, +1.39]`) | `0.434` |
| `V4` | `+1.37` (`[-2.18, +4.91]`) | `0.385` | `+3.12` (`[+0.16, +6.09]`) | `0.0449` | `-0.42` (`[-3.19, +2.36]`) | `0.740` |
| `PFC` | `+1.77` (`[-0.91, +4.45]`) | `0.172` | `+2.30` (`[-0.58, +5.18]`) | `0.107` | `-0.23` (`[-1.91, +1.45]`) | `0.783` |

`active_err` diff (`alpha = 0.02 - 0.0`): `+0.0817` (`95% CI [+0.0505, +0.1130]`, `p = 0.00195`, fixation error units). Lateral ephaptic coupling introduces a mild tracking error penalty while boosting `V4` recovery (`+3.12 Hz`, `p = 0.0449`) and leaving `H_drop` positive-to-null (`+0.90..+1.77 Hz`, `p = 0.17–0.53`).

### `dt = 0.05 ms` check (`seeds = [14141, 14142, 14143]`)

- `HabFull`: `3/3` completed, `0` aborts, `psth_complete = 3/3`, `all_finite = True`, `x_syn ∈ [0.45, 1.0]`, `max_cell_rate = 12.04 Hz`.
- `H_drop`: `V1 = 3.32`, `V4 = 3.67`, `PFC = 3.70 Hz`.
- `Rec`: `V1 = 3.40`, `V4 = 4.82`, `PFC = 5.09 Hz`.
- `NoFlash_Hab`: `3/3` completed, `0` aborts, `max_cell_rate = 12.64 Hz`.

## 5. Diagnostic Development Record (`v1`–`v4b`, Preserved Verbatim)

| Version | Mechanism & Key Parameters | Outcome | Root Cause / Next Move |
|---|---|---|---|
| `v1` | Somatic `I_sAHP`, `tau_fast=0.20, tau_hab=6.0, b_hab=5.0, r_set=10` | `H_drop=(0.83, 0.57, 1.60)`, `Rec=(0.76, 1.24, 2.27)` | `ACQUISITION` pre-charged `h` to `6.4–9.6 pA` before `F1`, which then decayed across `F1..F6`. |
| `v2` | Somatic `I_sAHP`, `tau_fast=0.06, tau_hab=4.5, b_hab=22.0, r_set=19` | 1-seed smoke `(4.63, 4.17, 4.51)`; 10-seed `(0.75, 1.06, 0.43)`, `Rec=(0.54, 0.69, 0.59)` | Same `ACQUISITION` pre-charging (`38 pA` PFC at `t=0.6 s`) and somatic hyperpolarization could not attenuate `12.0 nS` AMPA relay. Switched to presynaptic `sSTD`. |
| `v3` | `E→E` only `sSTD`, `u_dep=0.45, x_min=0.25, max_total_s=17` (smoke) | `0/3` completed, `H_drop=(2.47, 2.82, 1.35)` | `max_total_s` too short; `x` moved `0.89 → 0.76 → 0.91`. |
| `v3b` | Unified `sSTD`, `u_dep=1.10, x_min=0.45, max_total_s=20` (smoke) | `3/3`, `H_drop=(2.93, 3.94, 1.85)`, `Rec=(4.32, 3.55, 3.01)` | `r_set=19 Hz` self-limited further depletion. |
| `v3c` | `tau_fast=0.10, r_set=14, u_dep=1.20, x_min=0.45` (10-seed) | `8/9` sub-gates PASS, `succ=10/10`, `err=0.4034`, `H_drop=(3.36, 3.69, 2.88)`, `Rec=(4.38, 4.50, 2.16)` | Single `dt=0.05` seed (`14141`) drifted past `r = 1.0`. |
| `v3d` | `u_dep=1.35, x_min=0.55` | `dt=0.05` `3/3` PASS, `H_drop=(4.70, 4.92, 3.07)`; 10-seed `succ=8/10` | `2/10` seeds aborted under stronger gaze-drive depression. |
| `v3e` | `u_dep=1.20, x_min=0.55` | `succ=10/10`, `err=0.3472`, `H_drop=(4.69, 4.13, 2.12)`, `Rec=(2.44, 2.84, 2.91)`, `R3-G5=True` | `1` seed briefly aborted & reset `env.active_counter`, overwriting `active_rates_e[75..79]` (`pref1_leakage=4.17 Hz`). Fixed via non-habituating `drives[ch]`, `50% E→E` baseline, and explicit `n_aborted == 0` guard. |
| `v4` | Non-habituating gaze + `50% E→E` `sSTD`, `max_total_s=20, F1 step=80` | `0` aborts, `succ=10/10`, `err=0.2346`, `Rec=(4.44, 5.50, 4.66)`, `H_drop=(2.27, 2.37, 1.93)` | `F1` fired while `x(F1)=0.74 < x(F_rec)=0.86`. |
| **`v4b`** | Shift `F1..F6, F_rec` by `+3.0 s` (`FLASH_START_STEPS=(230..480, 750)`, `max_total_s=23`) | **`9/9` sub-gates PASS, `0` aborts, `succ=10/10`, `H_drop=(3.80, 4.40, 3.75)`, `Rec=(3.54, 4.42, 3.38)`** | **Current accepted candidate.** |

## 6. Visualization Contract (`V0–V3`, Visually Inspected)

- **V0:** [`figures/lite_r3_v0_schematic.png`](figures/lite_r3_v0_schematic.png) — Frozen Lite `AdexEph` schematic annotated with non-habituating foveal drive and causal `sSTD` resource `x` depressing flash afferent and `E→E` edges (`50%` baseline).
- **V1:** [`figures/lite_r3_v1_spont_raster.png`](figures/lite_r3_v1_spont_raster.png) — 1.0 s spontaneous raster (`alpha = 0.02`, `seed = 14141`, `max = 14.0 Hz`, `v_corr = 0.1777`).
- **V2:** [`figures/lite_r3_v2_closed_loop.png`](figures/lite_r3_v2_closed_loop.png) — Continuous `16 s` active hold inside `r < 1.0` with `sSTD` resource `x` recovering to `0.82–0.88` before `F1`, depleting to `0.62–0.65` across `F1..F6`, and recovering to `0.86–0.88` before `F_rec`.
- **V3:** [`figures/lite_r3_v3_atlas.png`](figures/lite_r3_v3_atlas.png) — Grand-average habituation staircase (`HabFull` `F1 > F2..F6` + complete `F_rec` recovery vs flat `C0_FastOnly`), paired `H_drop` falsifier separation, and spontaneous recovery `Rec`.
