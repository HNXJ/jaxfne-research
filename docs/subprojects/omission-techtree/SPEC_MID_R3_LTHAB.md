# Pre-Execution Specification: Tier 2 `Mid` — Rung 3 (`fixation longterm habituation`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** Tier 2 `Mid` Rung 2 `v2` `QUALIFIED` (`origin/dev@82d52c02`, `6/6` PASS, critic `d61a22d9` `ACCEPT 95/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `MID_R3_DEV_SEEDS_10 = [15141..15150]` (strictly disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, `Mid R2 v2` `[15121..15126, 15137..15140]`, diagnostic `[15135, 15136, 15191, 15192]`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r3_lthab_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (repo-relative paths stored in receipt)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/velocity/trial flags · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE (16.0 s)` epochs · `eph_cross_area_edges == 0`.

## 1. Scientific Question & Single Readout Adjustment

Does the **exact frozen `Lite R3` causal presynaptic `E→E` slow synaptic depression (`sSTD`) mechanism** (`x_i(t) ∈ [0.45, 1.0]`, `tau_fast = 0.10 s`, `tau_rec = 4.5 s`, `u_dep = 1.20 /(Hz·s)`, `r_set = 14.0 Hz`, `50%` non-depressing baseline fraction, non-habituating foveal gaze drive, `100 ms` `+180 pA` flash train `F1..F6` + `F_rec` after `5.3 s` silence) produce robust multi-flash habituation, falsifier separation (`HabFull - C0_FastOnly`), and spontaneous recovery across **all 5 areas** (`V1, V4, TEO, FEF, PFC`) of the `Mid` (`N = 225`) hierarchy while preserving continuous `16.0 s` closed-loop fixation?

- **Readout window adaptation (`evoked_window_steps: 6 → 8`, i.e., `[0, 120) → [0, 160) ms`):** All network weights, `LiteR1Params`, `sSTD` parameters, `100 ms` flash protocol, and **all `MR3-G1..MR3-G6` gate thresholds remain 100% unchanged from `Lite R3`**. In the 5-area hierarchy, cumulative FF axonal delay reaches `t_20(PFC) ≈ 50 ms` (vs `~28 ms` in 3-area `Lite`), so `[0, 120) ms` truncates the trailing half of the evoked volley in `TEO/FEF/PFC`. Widening to `[0, 160) ms` (matching `Lite R4`) captures the full volley across all 5 areas.
- **Pre-execution diagnostic evidence (`[15135, 15136, 15191, 15192]`):**
  - `100 ms` flash + `[0, 120) ms` window: `TEO/FEF/PFC` truncated (`H_drop_diff = +0.58, -0.43, +0.23 Hz`, `Rec = -0.23, -1.42, +0.67 Hz`).
  - `60 ms` flash: insufficient cumulative `sSTD` drive (`H_drop_hab = 0.26–1.67 Hz`).
  - **`100 ms` flash + `[0, 160) ms` window (`MID_R3_PARAMS`):** `4/4` completed, `0` aborts, `err = 0.2739`, `V1..PFC`: `F1 = [12.07, 11.50, 12.11, 12.11, 11.98]`, `H_drop_hab = [3.17, 3.80, 3.71, 3.62, 2.76]`, `C0 = [0.37, 1.32, 0.85, 0.33, -0.20]`, `Hab−C0 = [2.80, 2.47, 2.86, 3.30, 2.95]`, `Rec = [2.52, 2.80, 2.15, 3.23, 2.89] Hz`.

## 2. Six Noncompensatory Qualification Gates (`MR3-G1..MR3-G6`, Unchanged Thresholds)

| Gate | Criterion | Pass Rule |
|---|---|---|
| `MR3-G1` | Frozen parity, `w_scale = 1.0` parity & zero pre-`F1` leakage | `alpha=0` CPU parity (`n_steps=200`, `max|ΔV| == 0.0`, `spike_diff == 0`, `eph_cross_area_edges == 0`); `w_scale=ones` vs `build_jitted_adexeph_stepper` (`0.0 mV`, `0` spikes); pre-`F1` `max|Δr| == 0.0 Hz` across all 3 paired contrasts; `all_psth_complete == True`, `total_aborts == 0` |
| `MR3-G2` | Physiological admissibility, `x ∈ [0.45, 1.0]` & stationarity | `all_finite == True` (all 6 arms), `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz`, `max_cell_rate < 80 Hz`, `x_i ∈ [0.45, 1.0]`, `NoFlash_Hab` E-cell `|mean(r_late - r_early)| < 1.5 Hz` in all 5 areas |
| `MR3-G3` | Continuous `16.0 s` fixation preservation | `>= 9/10` (`>= 90%`) complete full `16.0 s` hold in `HabFull`, `mean_active_error < 0.50` |
| `MR3-G4a` | Multi-flash habituation depth (`HabFull`, all 5 areas) | `mean Δr(F1) > 5.0 Hz`, `mean H_drop > 2.0 Hz`, `>= 9/10` positive, exact sign-flip `p_sf < 0.05` in `V1, V4, TEO, FEF, PFC` |
| `MR3-G4b` | Slow-mechanism falsifier separation (`HabFull - C0_FastOnly`) | `mean(H_drop(HabFull) - H_drop(C0_FastOnly)) > 1.5 Hz`, `p_sf < 0.05` in all 5 areas |
| `MR3-G4c` | Spontaneous recovery after `5.3 s` silence | `mean Rec > 1.0 Hz`, `p_sf < 0.05` in all 5 areas (`MR3-G4 = G4a ∧ G4b ∧ G4c`) |
| `MR3-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Ablation reported verbatim; paired 3-seed `dt = 0.05 ms` (`[15141, 15142, 15143]`): `all_finite`, `3/3` completed (`hab_full` & `no_flash_hab`), `max_cell_rate < 80 Hz`, positive mean `H_drop` & `Rec` in all 5 areas; repeat-run `max_rel_diff <= 0.01` |
| `MR3-G6` | Visualization contract `V0–V3` (repo-relative paths) | All 4 `mid_r3_v{0..3}_*.png` figures generated and visually inspected |

## 3. Stop Rule & Scope

- Zero advancement to `Mid R4` (`fixation glo`) until `Mid R3` passes `6/6` gates and receives independent non-writer `VERDICT: ACCEPT`.
- Zero edits to `adexeph_tfne.py`, `lite_r1..r8*`, `mid_r1*`, or `mid_r2*`.
