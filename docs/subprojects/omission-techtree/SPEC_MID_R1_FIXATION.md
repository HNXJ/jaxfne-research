# Pre-Execution Specification: Tier 2 `Mid` — Rung 1 (`fixation task`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** Tier 1 `Lite` `R1–R8` `QUALIFIED` (`origin/dev@30ccae5d`; `Lite` code & receipts untouched)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `MID_R1_DEV_SEEDS_10 = [15101..15110]` (allowed `[15100..15899]`; pilot `[15135, 15136]` excluded; locked confirmatory `[15127..15134]` forbidden).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r1_fixation_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous `state` carry with zero membrane resets.

## 1. Scientific Question & Single Principal Delta

Does the **exact frozen `LiteR1Params` control and background parameterization** transfer zero-shot to the 5-area laminar `Mid` `AdexEph TFNE` cortical hierarchy (`V1 → V4 → TEO → FEF → PFC`, `N = 225` neurons, `180 E + 45 PV`, `4` FF hops × `4.0 ms` axonal delay, doubling pure `V1(M) → PFC(M)` axonal latency from `~10 ms` to `~20 ms`) while maintaining physiological firing rates and autonomous closed-loop `FixationBoat` fixation?

- **Single principal delta:** `tier = "lite"` (3 areas, `N = 135`) → `tier = "mid"` (5 areas `V1, V4, TEO, FEF, PFC`, `N = 225`). All biophysics, connectivity weights, background drive, sensory gains, readout filter, and `alpha_eph = 0.02 1/ms` are **frozen identically** to `Lite R1`.
- **Non-blocking 2-seed pilot (`[15135, 15136]`):** `eph_kernel_pairs = 3910`, `eph_cross_area_edges = 0`, exact `alpha = 0.0` bitwise parity (`0.0 mV`, `0` spikes), spontaneous `E = 5.8–10.6 Hz`, `PV = 7.8–10.0 Hz`, closed-loop `alpha = 0.02` `2/2` completed (`15135`: `err = 0.4265`, `15136`: `err = 0.5082`), `dt = 0.05` `15135`: completed (`err = 0.5416`). Because the `~+10 ms` extra hierarchy delay places `mean_active_error` near the `0.50` threshold, `MR1-G3` keeps the **exact same `< 0.50` bar** as `Lite R1` for an honest, unrelaxed transfer test.

## 2. Exact Architecture (`Mid`, `N = 225`)

- **Neurons & layers:** 5 areas (`V1`, `V4`, `TEO`, `FEF`, `PFC`) × 3 layers (`S`, `M`, `D`) × `(12 E + 3 PV)` = **`225` neurons** (`180 E`, `45 PV`), 4 directional channels per layer (`0:+x`, `1:-x`, `2:+y`, `3:-y`, 3 `E`/channel).
- **3D laminar geometry & ephaptic kernel:** `AREA_SPACING_X_UM = 5000.0` (`V1=0, V4=5000, TEO=10000, FEF=15000, PFC=20000 µm`), `sigma = 100.0 µm`, `cutoff = 300.0 µm`, `normalize = "row"`, `alpha = 0.02 1/ms` (`0.0` ablation), `eph_cross_area_edges == 0`.
- **Synaptic connectivity (unchanged from `adexeph_tfne.py`):** local `E→E = 0.35 nS`, `E→PV = 0.75 nS`, `PV→E = 1.60 nS`, `PV→PV = 0.60 nS`; interlaminar `M→S = 12.0 nS`, `S→D = 12.0 nS`, `S→M(PV) = 0.18 nS`; nearest-neighbor FF `S→next M = 12.0 nS` (`delay = 4.0 ms`); nearest-neighbor FB `D→prev D = 0.45 nS` (`delay = 4.0 ms`).
- **Frozen `LiteR1Params`:** `dt_ms = 0.1`, `dt_ctrl_s = 0.02`, `iti_ms = 400.0`, `active_duration_s = 1.0`, `max_total_s = 4.0`, `start_radius = 3.5`, `alpha_eph = 0.02`, `i_bg_e_pA = 160.0`, `i_bg_pv_pA = 88.0`, `bg_rate_hz = 80.0`, `bg_weight_nS = 0.85`, `kp_sens_pA = 180.0`, `kd_sens_pA = 55.0`, `d_obs_clip = 8.0`, `max_sens_pA = 340.0`, `tau_readout_s = 0.04`, `motor_gain = 0.45`.

## 3. Experimental Arms (`n = 10` seeds `[15101..15110]`)

- `adexeph_alpha002` (primary candidate, `alpha = 0.02 1/ms`)
- `adexeph_alpha000` (paired CRN zero-ephaptic ablation, `alpha = 0.0 1/ms`)
- `case2_pd_ref` (analytic positive reference)
- `zero_action` (negative control)
- `shuffled_case2` (adversarial control)

## 4. Six Noncompensatory Qualification Gates (`MR1-G1..MR1-G6`)

| Gate | Criterion | Pass Rule |
|---|---|---|
| `MR1-G1` | `alpha = 0.0` bitwise parity vs rule-free `simulate_adex` (CPU) | `max|ΔV| == 0.0 mV`, `spike_diff_count == 0`, `eph_cross_area_edges == 0` |
| `MR1-G2` | Physiological admissibility (all 5 areas × `E/PV`, `n = 10`) | `all_finite == True`, `E` mean in `[1.0, 25.0] Hz`, `PV` mean in `[2.0, 50.0] Hz`, `max_cell_rate < 80.0 Hz` |
| `MR1-G3` | Autonomous closed-loop fixation (`n = 10`, `adexeph_alpha002`) | Success `>= 90%` (`>= 9/10`), `mean_active_error < 0.50`, beats both `zero_action` and `shuffled_case2` on `10/10` seeds (`p = 0.001953125`) |
| `MR1-G4` | Paired CRN ephaptic ablation (`alpha = 0.02` vs `0.0`, `n = 10`) | Recorded verbatim with 95% `t_9` CIs and exact sign-flip `p` for `active_err`, `mean_e_rate_hz`, `v_pairwise_corr` |
| `MR1-G5` | Timestep robustness & determinism (`seed = 15101`) | `dt = 0.05 ms`: `all_finite`, `completed`, `max_cell_rate < 80.0 Hz`; repeat-run `max_rel_diff <= 0.01` |
| `MR1-G6` | Visualization contract `V0–V3` | All 4 `mid_r1_v{0..3}_*.png` figures generated with 5-area layout (`N = 225`, dividers at `45, 90, 135, 180`), labeled `Mid R1`, visually inspected |

## 5. Stop Rule & Scope

- **Fail-closed:** No advancement to `Mid R2` (`fixation flash`) unless `MR1-G1..MR1-G6` all pass and an independent non-writer post-execution critic returns `VERDICT: ACCEPT`.
- If `MR1-G3` fails on `[15101..15110]`, preserve the exact `PARTIAL_NEGATIVE` receipt verbatim before diagnosing whether the `+10 ms` extra hierarchy delay requires a minimal single-delta adjustment.
- **No modifications** to `adexeph_tfne.py`, `lite_r1..r8*`, or any Lite receipt.
