# Pre-Execution Specification: Tier 2 `Mid` — Rung 2 (`fixation flash`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** Tier 2 `Mid` Rung 1 `fixation task` (`origin/dev@3fbcdfe6`, `6/6` gates `PASS`, post-exec critic `fb4b6b97` `VERDICT: ACCEPT 97/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `MID_R2_DEV_SEEDS_10 = [15111..15120]` (disjoint from `Mid R1` `[15101..15110]` and pilot `[15135, 15136]`; inside `Mid` `[15100..15899]`; locked confirmatory `[15127..15134]` forbidden).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r2_flash_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE` epochs · `eph_cross_area_edges == 0`.

## 1. Scientific Question & Single Principal Delta

Does the **exact frozen `Mid R1` `AdexEph TFNE` 5-area circuit** (`V1 → V4 → TEO → FEF → PFC`, `N = 225`, zero parameter or weight retuning from `3fbcdfe6`) transmit a temporally locked, contrast-monotonic feedforward visual transient across all 4 inter-areal hops with strictly ascending latencies (`t_20(V1) < t_20(V4) < t_20(TEO) < t_20(FEF) < t_20(PFC)`) when a brief, spatially symmetric luminance flash (`+I_flash_pA` to all 12 `V1(M, E)` neurons for `100 ms`, `active_step_idx in [15, 19]`, outside `max_sens_pA`) is injected during `ACTIVE` fixation hold, while preserving autonomous fixation?

- **Non-blocking 2-seed pilot (`[15135, 15136]`):** `2/2` completed, `psth_complete = True`, `preflash_max_abs_hz = 0.0`, `err_hf = [0.4098, 0.5239]`, `HighFlash` `evoked_e_hz = {V1: 17.48, V4: 17.71, TEO: 16.67, FEF: 14.93, PFC: 13.54} Hz`, `LowFlash = {V1: 8.33, V4: 10.30, TEO: 9.38, FEF: 9.38, PFC: 10.42} Hz`, `tail_e_hz ∈ [-2.92, -1.94] Hz`, `t_20 = {V1: 12.5, V4: 21.5, TEO: 30.5, FEF: 38.5, PFC: 47.5} ms` (`+8–9 ms` per hop).
- **Frozen `LiteR2Params`:** `r1 = LiteR1Params()`, `flash_start_active_step = 15`, `flash_duration_steps = 5`, `low_flash_pA = 80.0`, `high_flash_pA = 180.0`, `psth_pre_steps = 5` (`[-100, 0) ms`), `psth_post_steps = 25` (`[0, +500) ms`), `evoked_window_ms = 120`, `tail_start_ms = 200`.

## 2. Experimental Arms (Paired CRN, `n = 10` seeds `[15111..15120]`)

| Arm | `I_flash_pA` | `alpha_eph` (`1/ms`) | Role |
|---|---:|---:|---|
| `no_flash` | `0.0` | `0.02` | Exact zero-stimulus baseline & out-of-sample `Mid R1` replication |
| `low_flash` | `80.0` | `0.02` | Contrast monotonicity comparator |
| `high_flash` | `180.0` | `0.02` | Primary flash condition |
| `high_flash_alpha000` | `180.0` | `0.0` | Paired CRN ephaptic ablation (flash) |
| `no_flash_alpha000` | `0.0` | `0.0` | Paired CRN ephaptic ablation (baseline) |

## 3. Six Noncompensatory Qualification Gates (`MR2-G1..MR2-G6`)

| Gate | Criterion | Pass Rule |
|---|---|---|
| `MR2-G1` | Frozen parity & zero pre-flash leakage | `alpha = 0.0` triple CPU parity (`n_steps=200`, `max|ΔV| == 0.0 mV`, `spike_diff == 0`, `eph_cross_area_edges == 0`); `psth_complete == True` for all 50 trials; `preflash_max_abs_hz == 0.0` for `HighFlash` and `LowFlash` in all 5 areas |
| `MR2-G2` | Physiological admissibility & recovery (`HighFlash`, `n = 10`) | `all_finite == True` across all 5 arms; trial-averaged `E ∈ [1.0, 25.0] Hz`, `PV ∈ [2.0, 50.0] Hz`, `max_cell_rate < 80.0 Hz`, `|mean tail_e_hz| < 5.0 Hz` in all 5 areas |
| `MR2-G3` | Fixation preservation (`HighFlash`, `n = 10`) | Success `>= 90%` (`>= 9/10`), `mean_active_error < 0.55` |
| `MR2-G4` | Propagation, ascending latency & contrast monotonicity | Sub-gates all `True`: **`MR2-G4a`**: `mean evoked_e_hz > 2.0 Hz` and `10/10` positive in all 5 areas; **`MR2-G4b`**: finite `t_20` on `10/10` seeds in all 5 areas, `mean t_20(V1) < V4 < TEO < FEF < PFC`, and for every adjacent pair `(V4-V1, TEO-V4, FEF-TEO, PFC-FEF)` `diff_ms.mean > 0` with exact two-sided sign-flip `p_sf < 0.05` (Bonferroni `p_bonf = min(1.0, 4*p_sf)` also reported); **`MR2-G4c`**: `0 < mean evoked_e_hz(LowFlash) < mean evoked_e_hz(HighFlash)` in all 5 areas |
| `MR2-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Paired `(HighFlash - NoFlash)_{α=0.02} - (HighFlash - NoFlash)_{α=0.0}` recorded verbatim with 95% `t_9` CIs and `p_sf`; `dt = 0.05 ms` (`seed = 15111`): `all_finite` (HF & NF), `completed` (HF), `max_cell_rate < 80 Hz`, positive `evoked_e_hz` in all 5 areas; repeat-run `max_rel_diff <= 0.01` |
| `MR2-G6` | Visualization contract `V0–V3` | All 4 `mid_r2_v{0..3}_*.png` figures generated with 5-area layout (`N = 225`, `180 E + 45 PV`, dividers `45, 90, 135, 180`), labeled `Mid R2`, visually inspected |

## 4. Stop Rule & Scope

- **Zero `Mid R1` retuning:** If any `MR2-G1..MR2-G6` gate fails, preserve the receipt verbatim and diagnose before proposing any change.
- **No advancement to `Mid R3`** until `Mid R2` passes `6/6` gates and receives independent non-writer `VERDICT: ACCEPT`.
