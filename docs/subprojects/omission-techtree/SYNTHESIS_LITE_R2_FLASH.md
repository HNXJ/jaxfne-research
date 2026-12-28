# Synthesis: Tier 1 `Lite` — Rung 2 (`fixation flash`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `QUALIFIED` (6/6 gates and 9/9 sub-gates `True` on the **exact frozen Lite R1 substrate**, zero retuning; independent non-writer critic `4f0209df` returned **`VERDICT: ACCEPT`, 91/100** — Lite Rung 3 `fixation longterm habituation` unlocked)  
**Parent baseline:** `origin/dev@a3ef1408` (Lite Rung 1 `QUALIFIED`, critic `ACCEPT` 93/100)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu` (`JAX_PLATFORMS=cpu`)  
**Receipt:** `works/fixation-oglo/data/techtree_lite_r2_flash_v1.json`  
**Spec:** [`SPEC_LITE_R2_FLASH.md`](SPEC_LITE_R2_FLASH.md) (pre-execution critic `0519f525`, `VERDICT: ACCEPT` 93/100)  
**Seeds:** `LITE_R2_DEV_SEEDS_10 = [14111..14120]` (strictly disjoint from R1 `[14101..14110]` and locked confirmatory `[14127..14134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/velocity flags · continuous non-reset `state` carry · `I_flash_pA` added symmetrically outside `max_sens_pA = 340.0` clamp

## 1. Gate Summary (`6/6 PASS`, `9/9` sub-gates, `elapsed = 72.44 s`)

| Gate | Criterion | Observed | Status |
|---|---|---|---|
| `R2-G1` | Frozen R1 parity, `psth_complete`, & zero pre-flash leakage | `max|ΔV| = 0.0 mV`, `spike_diff = 0`, `eph_cross_area_edges = 0`; `all_psth_complete = True` (`10/10` × 5 arms); pre-flash `max|Δr| = 0.0 Hz` (`High - No` & `Low - No`) | **PASS** |
| `R2-G2` | Physiological admissibility & post-flash recovery (`HighFlash`, `n = 10`) | `all_finite = True` (all 5 arms), `max_cell_rate = 13.58 Hz (< 80 Hz)`; all area rates in `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz`; recovery `|mean Δr_tail| < 5.0 Hz` (`V1 -3.57`, `V4 -4.41`, `PFC -4.55 Hz`) | **PASS** |
| `R2-G3` | Fixation preservation (`HighFlash`, `n = 10`) | `10/10` (`100%`), `mean_active_error = 0.4379 (< 0.55)`, `Δerr(High - No) = +0.0048` (`95% CI [-0.0153, +0.0250]`, `p = 0.584`) | **PASS** |
| `R2-G4a` | Feedforward evoked propagation (`HighFlash`, `[0, 120) ms`) | `V1 +19.10`, `V4 +17.92`, `PFC +17.50 Hz` (`10/10` seeds positive, `p = 0.001953125` each) | **PASS** |
| `R2-G4b` | Ascending latency (`t_20`, `10/10` finite) | `V1 13.6 < V4 22.5 < PFC 32.1 ms`; paired `V4 - V1 = +8.9 ms` (`10/10`, `p = 0.001953125`), `PFC - V4 = +9.6 ms` (`10/10`, `p = 0.001953125`) | **PASS** |
| `R2-G4c` | Contrast monotonicity (`0 < Low < High`) | `V1: 8.91 < 19.10`, `V4: 8.40 < 17.92`, `PFC: 8.26 < 17.50 Hz` | **PASS** |
| `R2-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Ablation reported verbatim (§3); `dt = 0.05 ms` (`seed 14111`): `completed = True`, `max = 13.48 Hz`, `Δr = (+17.59, +16.67, +15.28) Hz`; repeat-run `max_rel_diff = 0.000000` | **PASS** |
| `R2-G6` | Visualization contract `V0–V3` | All 4 Okabe–Ito figures generated and visually inspected (§5) | **PASS** |

## 2. Closed-Loop Fixation Preservation (`n = 10` seeds `[14111..14120]`)

| Arm | `I_flash` (pA) | `alpha` (`1/ms`) | Success | Mean Active Error | SD | 95% `t_9` CI | Final Radius |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NoFlash` | `0` | `0.02` | `10/10` | `0.4330` | `0.0765` | `[0.3783, 0.4878]` | `0.1333` |
| `LowFlash` | `80` | `0.02` | `10/10` | `0.4387` | `0.0871` | `[0.3764, 0.5010]` | `0.1516` |
| `HighFlash` | `180` | `0.02` | `10/10` | `0.4379` | `0.0798` | `[0.3808, 0.4950]` | `0.1330` |
| `NoFlash_alpha000` | `0` | `0.0` | `10/10` | `0.3904` | `0.0598` | `[0.3476, 0.4332]` | `0.1247` |
| `HighFlash_alpha000` | `180` | `0.0` | `10/10` | `0.4133` | `0.0761` | `[0.3589, 0.4678]` | `0.2017` |

Out-of-sample R1 replication holds cleanly: `NoFlash` on disjoint seeds `[14111..14120]` reaches `10/10` (`err = 0.4330`), improving slightly over R1 `[14101..14110]` (`0.4733`). Trial-averaged `HighFlash` firing rates (`alpha = 0.02`): `V1 E 5.69 / PV 9.41`, `V4 E 6.47 / PV 7.65`, `PFC E 6.81 / PV 7.46 Hz` (max cell `13.58 Hz`).

## 3. Evoked Transients, Latencies, Adaptation Tail & Ephaptic Ablation

### Area-level flash responses (`alpha = 0.02`, `n = 10`, causal `5 ms` trailing boxcar)

| Condition | Area | Evoked E `Δr` (Hz, `[0,120) ms`) | 95% `t_9` CI | Evoked PV `Δr` (Hz) | Tail E `Δr` (Hz, `[+200,+500) ms`) | Tail 95% CI | `t_20` (ms) | `t_onset` / `t_peak` (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `HighFlash` | `V1` | `+19.10` | `[17.75, 20.45]` | `+14.17` | `-3.57` | `[-4.20, -2.95]` | `13.6 ± 2.6` | `7 / 16` (`73.3 Hz`) |
| `HighFlash` | `V4` | `+17.92` | `[16.42, 19.41]` | `+13.98` | `-4.41` | `[-5.33, -3.48]` | `22.5 ± 3.1` | `17 / 25` (`68.3 Hz`) |
| `HighFlash` | `PFC` | `+17.50` | `[16.27, 18.73]` | `+11.20` | `-4.55` | `[-5.43, -3.66]` | `32.1 ± 3.0` | `24 / 34` (`61.7 Hz`) |
| `LowFlash` | `V1` | `+8.91` | `[7.37, 10.45]` | `+6.48` | `-2.28` | `[-2.59, -1.97]` | `20.1 ± 6.4` | `9 / 21` (`33.9 Hz`) |
| `LowFlash` | `V4` | `+8.40` | `[6.83, 9.98]` | `+5.56` | `-2.88` | `[-3.39, -2.37]` | `28.8 ± 5.8` | `21 / 30` (`40.0 Hz`) |
| `LowFlash` | `PFC` | `+8.26` | `[6.63, 9.89]` | `+4.81` | `-3.10` | `[-3.54, -2.67]` | `37.5 ± 6.2` | `29 / 45` (`36.7 Hz`) |

**Intralaminar `HighFlash` evoked E `Δr` (Hz, `[0, 120) ms`):**
`V1 (M 20.42, S 18.33, D 18.54)` → `V4 (M 18.26, S 17.78, D 17.71)` → `PFC (M 18.12, S 17.78, D 16.60)`.

**Paired ascending latency steps (two-sided exact sign-flip, `n = 10`):**
- `HighFlash`: `V4 - V1 = +8.9 ms` (`SD = 1.45`, `95% CI [7.86, 9.94]`, `10/10`, `p = 0.001953125`); `PFC - V4 = +9.6 ms` (`SD = 1.17`, `95% CI [8.76, 10.44]`, `10/10`, `p = 0.001953125`).
- `LowFlash`: `V4 - V1 = +8.7 ms` (`SD = 1.42`, `10/10`, `p = 0.001953125`); `PFC - V4 = +8.7 ms` (`SD = 1.49`, `10/10`, `p = 0.001953125`).

**Paired CRN ephaptic ablation on evoked E `Δr` (`(High - No)_{α=0.02} - (High - No)_{α=0.0}`, `n = 10`):**

| Area | `α=0.0` Evoked (Hz) | `α=0.02 - α=0.0` (Hz) | 95% `t_9` CI | Exact Sign-Flip `p` | Post-flash Tail `α=0.0` (Hz) |
|---|---:|---:|---:|---:|---:|
| `V1` | `+19.03` | `+0.07` | `[-1.69, +1.83]` | `0.951` | `-1.64` |
| `V4` | `+18.59` | `-0.67` | `[-2.69, +1.35]` | `0.477` | `-2.12` |
| `PFC` | `+16.74` | `+0.76` | `[-0.83, +2.36]` | `0.312` | `-2.51` |

## 4. Key Mechanistic Insights & Honest Qualifications

1. **Zero-retuning hierarchical transmission:** The exact frozen R1 circuit carries a sharp, contrast-monotonic visual transient (`+19.1 → +17.9 → +17.5 Hz` at `180 pA`, `+8.9 → +8.4 → +8.3 Hz` at `80 pA`) with a consistent **`~9 ms/area` step** (`V1 → V4 → PFC`), matching the `4.0 ms` inter-area + `2×1.0 ms` interlaminar synaptic delays plus membrane integration lag.
2. **Adaptation-driven post-flash depression (bridge to Rung 3):** Every area exhibits a robust, statistically significant negative recovery tail (`[+200, +500) ms`: `V1 -3.57`, `V4 -4.41`, `PFC -4.55 Hz` at `alpha = 0.02`; `-1.64`, `-2.12`, `-2.51 Hz` at `alpha = 0.0`). While passing the permissive `|mean| < 5.0 Hz` gate, the lower 95% CI bounds in `V4` (`-5.33`) and `PFC` (`-5.43`) extend past `-5.0 Hz`. This reflects intrinsic AdEx spike-frequency adaptation (`tauw = 500 ms`, `b = 50 pA`) amplified by higher `alpha = 0.02` baseline excitability — directly foreshadowing Rung 3 (`fixation longterm habituation`).
3. **Ephaptic coupling is null on evoked transient amplitude:** Unlike R1's baseline firing-rate boost (`+2.17 Hz`), `alpha = 0.02` has no statistically distinguishable effect on the evoked flash amplitude relative to `alpha = 0.0` (`p = 0.31–0.95`).

## 5. Visualization Contract (`V0–V3`, Visually Inspected)

- **V0:** [`figures/lite_r2_v0_schematic.png`](figures/lite_r2_v0_schematic.png) — Frozen Lite `AdexEph` schematic with `+flash` on `V1(M, E)` and consistent Okabe–Ito blue=`E (108)` / vermilion=`PV (27)` kernel isolation plot + legend (`0 cross-area / 2346 pairs`).
- **V1:** [`figures/lite_r2_v1_spont_raster.png`](figures/lite_r2_v1_spont_raster.png) — 1.0 s spontaneous raster (`alpha = 0.02`, `seed = 14111`, `max = 13.0 Hz`, `v_corr = 0.2154`).
- **V2:** [`figures/lite_r2_v2_closed_loop.png`](figures/lite_r2_v2_closed_loop.png) — `HighFlash` closed-loop raster with shaded 100 ms flash (`1800–1900 ms`), straight-line 2D convergence to `(0, 0)`, and dual-axis `Radius |p|` + `PFC(D)` readout `|action|` showing transient flash blip without loss of fixation.
- **V3:** [`figures/lite_r2_v3_atlas.png`](figures/lite_r2_v3_atlas.png) — Grand-average causal `5 ms` PSTH (`0.0 Hz` pre-flash, sharp traveling wave `V1 7 ms → V4 17 ms → PFC 24 ms`, followed by adaptation trough), contrast monotonicity (`Low` vs `High`), and ascending per-seed `t_20` latencies.
