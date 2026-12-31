# Pre-Execution Specification: Tier 2 `Mid` — Rung 7 `v2` (`fixation dms`, Single-Delta `g_wm_pA = 25.0 pA`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Mid R7 v1` `PARTIAL_NEGATIVE` (`6aa5c9b9`, `5/6` PASS, `659/660`, `1` abort in `CC_D180`, critic `ACCEPT 97/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`). *Pinned-venv continuity exception:* `pyproject.toml:18` requires `jaxfne>=0.5.20` for new tiers; Tier 2 `Mid` intentionally stays pinned to `jaxfne==0.5.19` (`~/.venvs/jomission0519gpu`) for uniform within-tier engine continuity across `Mid R1–R8`, consistent with the version-conditioning policy in `results/jaxfne_0520_migration.json`. Tier 3 `Large` adopts `jaxfne==0.5.20`.  
**Seed firewall:** Fresh disjoint dev seeds **`MID_R7_V2_DEV_SEEDS_20 = [15301..15320]`** (`dt=0.05 ms` on `[15301..15306]`; strictly disjoint from `Mid R1–R7 v1` `[15101..15280]`, staged `Mid R8` `[15281..15300]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r7_dms_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r7_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Root-Cause Diagnosis on Spent `Mid R7 v1` Seeds (`[15261..15280]`)

Spent-seed diagnostic (`CC_D180` + `BB_D100` scan over all 20 `v1` seeds; trace on aborted seed `15269`, where `sample_on=150, sample_off=155, test_on=245, test_off=250, peak_step=257`) showed `g_wm_pA = 45.0 pA` sustained over the 1.8 s delay drove `CC_D180` into gaze-boundary abort:

| Config | `15269 CC_D180` | `15262 BB_D100` | `15274 BB_D100` | `15271 CC_D180` | `dpx_nm-m` (`CD-CC`) 4-seed mean |
|---|---:|---:|---:|---:|---:|
| `baseline` (`g_wm=45, g_choice=160`) | **ABORT** (`0.9953`) | `0.9620` | `0.8450` | `0.7986` | `+0.0755` |
| **`A` (`g_wm=25, g_choice=160`)** | **OK** (`0.5697`) | `0.9576` | **`0.4001`** | **`0.6865`** | `+0.0332` (`comp_m` `0.6886–0.6978`, `comp_nm` `0.6955–0.7001`, `wm_sel` `0.8723–0.8781`) |
| `B` (`g_wm=45, g_choice=120`) | **ABORT** (`0.9914`) | `0.9594` | `0.8450` | `0.7903` | `+0.0469` |
| `C` (`g_wm=25, g_choice=120`) | **OK** (`0.5697`) | `0.9576` | `0.4001` | `0.6865` | `+0.0259` |

Candidate `B` (`g_choice_pA = 120.0`) fails to prevent the abort. Note transparently that spent seed `15262` on `BB_D100` stays near `0.9576–0.9620` (`0` aborts) across all four configs, indicating a separate single-seed sensory/spontaneous drift excursion independent of `g_wm_pA`/`g_choice_pA`. Also note `Mid R7 v1` showed `delay_pfc_m_sel_d100 = +0.0655 Hz (p = 0.722)` — already null at `g_wm_pA = 45.0 pA`.

## 2. Single Principal Delta vs. `Mid R7 v1`

- **Changed:** `g_wm_pA: 45.0 -> 25.0 pA` (Candidate `A`).
- **Frozen:** Every other field of `DMS_V3_PARAMS` (`g_choice_pA = 160.0 pA`, `tau_wm_s = 6.0`, `m_lock = 0.70`, `onset_mode = "schmitt"`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `u_dep = 1.20`, `stim_pA = 220.0`, `g_om_pA = 0.0`), all `LiteR6Params()`, and the 5-area `Mid` `AdexEph` network.

## 3. Qualification Gates (`MR7-G1..MR7-G6`, Unchanged Exact Thresholds)

Identical to `mid_r7_dms.py:315-365` (exact `Lite R7 v3` thresholds plus `eph_cross_area_edges == 0`). Zero threshold relaxation. Specifically, `MR7-G5` requires `delta_px_nm_minus_m_y_d100 > 0.0` (`p_sf < 0.05`), `y_ortho_acc > 0.75`, and `|y_nowm|, |y_nocomp| < |y_d100| / 2`. Note that `v1` baselines were `y_nowm = +0.0020` and `y_nocomp = -0.0002`.

## 4. Mechanistic Scope & Boundary

As in `v1`, this rung evaluates the **hybrid spiking-plus-state** `AdexEph TFNE + EGM-WM (dwell-Schmitt)` architecture (`N = 225`, `dt = 0.1 ms` spiking network coupled to the strictly causal, zero-oracle `m_wm` buffer and multiplicative comparator). Lowering `g_wm_pA` from `45.0` to `25.0 pA` is a single-parameter operating-point stability adjustment; it does not establish spiking-only persistent delay activity, biophysical uniqueness, or biological validation.
