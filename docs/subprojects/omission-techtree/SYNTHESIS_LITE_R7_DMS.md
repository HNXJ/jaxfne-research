# Lite Rung 7 (`fixation dms`) — Qualification Synthesis (`PARTIAL_NEGATIVE`, `4/6 PASS`)

**Author:** HN  
**Verdict:** **`PARTIAL_NEGATIVE`** (`4/6` gates `PASS`, `2/6` gates `FAIL` — zero waivers, no retrospective retuning)  
**Pre-execution freeze SHA:** `498b7e57f03dec9fb63800a21f617a8c2128b77e`  
**Receipt:** [`works/fixation-oglo/data/techtree_lite_r7_dms_qual.json`](../../../works/fixation-oglo/data/techtree_lite_r7_dms_qual.json) (`QUAL_LITE_R7_DMS`, `n = 20` on `[14441..14460]`, `dt = 0.05 ms` on `[14441..14446]`, `615.9 s` compute)  
**Firewall:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero schedule/slot/distractor/identity oracles · zero diff on `adexeph_tfne.py` and `lite_r1..r6*`.  
**Visualization:**
- `V0`: [`figures/lite_r7_v0_schematic.png`](figures/lite_r7_v0_schematic.png) (reused 135-neuron schematic + ephaptic kernel; title retains `Lite R6`)
- `V1`: [`figures/lite_r7_v1_spont_raster.png`](figures/lite_r7_v1_spont_raster.png) (reused 1 s spontaneous raster; title retains `Lite R6`)
- `V2`: [`figures/lite_r7_v2_closed_loop.png`](figures/lite_r7_v2_closed_loop.png) (`CD_D100` vs `CC_D100`, seed `14441`: `p_x` identical through `4.10 s`, diverges cleanly post-Test)
- `V3`: [`figures/lite_r7_v3_atlas.png`](figures/lite_r7_v3_atlas.png) (delay retention, comparator, orthogonal `y`-axis double dissociation)

---

## 1. Gate Outcomes (`R7-G1..R7-G6`, frozen `SPEC_LITE_R7_DMS.md`)

| Gate | Status | Observed Evidence |
|---|---|---|
| **`R7-G1` Closure, determinism & firewall** | **`FAIL`** | `660/660` done, `all_finite=true`, `max_r_50=0.9926 < 1.0`, `max_Hz=21.2 < 40.0`, `repeat_diff=0.0`, `g_om_pA=0.0`, **but `total_aborts = 4` (all 4 in `Alpha0_{CC,DD,CD,DC}` = 1/20 seed without ephaptic coupling; `0/580` aborts across all `alpha = 0.02` conditions)**. |
| **`R7-G2` NoStim silence & zero premature comparison** | **`PASS`** | `NoStim max_m_wm = 0.0`, `NoStim max_d = 0.0`, `D100 max_sample_d = 0.0`. |
| **`R7-G3` Delay retention & distractor immunity** | **`FAIL`** | `delay_m_wm_sel_d100 = +0.8349 (p=1.91e-6, 20/20)`, `delay_m_wm_sel_dist = +0.7319 (p=5.72e-6, 19/20)`, **but `dist_max_m_wm_other = 0.9200 >= 0.05`** (decay inversion: `ACA/ACB_dist` latched at step `199`, `u_evt` at step `187` inside distractor `C` `[185..189]`; `CC/CD_*` & `CAC/CAD_dist` latched at step `170`, `u_evt` at `s_on + 8 = 158`, `+0.16 s` post-Sample onset). |
| **`R7-G4` Neural match/nonmatch comparison** | **`PASS`** | `comp_match_d100 = +0.5880 (p=1.91e-6, 20/20)`, `comp_nonmatch_d100 = +0.6563 (p=1.91e-6, 20/20)`, `pfc_s_choice_nm_minus_m_d100 = +1.2708 Hz (p=1.45e-4, 18/20)`. |
| **`R7-G5` Unconfounded closed-loop behavior & ablations** | **`PASS`** | `delta_px_nm_minus_m_y_d100 = +0.0490 (p=3.81e-6, 19/20, y_ortho_acc = 0.90)`; `NoWM = -0.0004 (p=0.800, acc=0.45, max_d=0.0, abl=+0.0495, p=1.91e-6, 20/20)`; `NoComp = +0.0001 (p=0.970, acc=0.525, m_wm=+0.8422, max_d=0.0, abl=+0.0489, p=1.91e-6, 20/20)`. |
| **`R7-G6` `dt = 0.05 ms` robustness** | **`PASS`** | `30/30` done, `0` aborts, `max_Hz = 20.75 < 40.0`, `NoStim max_m_wm = 0.0`, `d100_delay_m_wm_sel = 0.8718`. |

## 2. Diagnostic Findings (Evidenced Root Causes)

1. **`R7-G1` failure is confined to `Alpha0` (1/20 seed):** Across all 29 `alpha = 0.02` conditions (`580/580` trials), there were **`0` aborts**. All 4 aborts occurred in `Alpha0_{CC,DD,CD,DC}` (`1` each) with identical `max_r_50 = 0.9926`, `sample_d_max = 0.4967`, and `delay_m_wm_other_max = 0.5186` — consistent with a single `alpha = 0.0` seed experiencing a pre-sample gaze/burst excursion.
2. **`R7-G3` failure is NOT pre-sample — decay inversion proves post-Sample / distractor-window latches:** Because `m_wm` is clipped to `[0, 1]` and decays with `tau_wm_s = 6.0 s` (`onset_lag_steps = 12`, `dt_ctrl = 0.02 s`), exact `exp(-t/6.0)` inversion establishes:
   - `CC/CD_D060` (`0.954405 = exp(-0.28/6.0)`), `CC/CD_D100` (`0.892853 = exp(-0.68/6.0)`), `CAC/CAD_dist` (`0.835270 = exp(-1.08/6.0)`), and `CC/CD_D180` (`0.781401 = exp(-1.48/6.0)`) all latched a non-target channel at step `170` (`u_evt` at step `158 = s_on + 8`, `+0.16 s` after Sample onset — during/right after Sample `C`).
   - `ACA/ACB_dist` (`0.920044 = exp(-0.50/6.0)`) latched a non-target channel at step `199` (`u_evt` at step `187`, inside the distractor `C` window `[185..189]`, implying Sample `A` had not locked `m_wm` beforehand).
   - By contrast, `Alpha0_{CC,DD,CD,DC}` (`0.518577 = exp(-3.94/6.0)`) genuinely latched pre-sample at step `7` (`0.14 s` into `ACTIVE`).
   - Exact seed count (`1/20` vs `>=1/20`) and channel identity are `UNKNOWN` from the aggregate JSON alone pending per-seed trace diagnosis (`diag_r7_v1_failures.py`).
3. **Behavioral double dissociation is strongly reproduced (`n = 20`):**
   - `y_ortho_acc = 0.90`, `y_d060_acc = 0.975`, `y_d180_acc = 0.925`, `y_dist_acc = 0.95`, `y_alpha0_acc = 0.925` vs `y_nowm_acc = 0.45`, `y_nocomp_acc = 0.525`.
   - Variable-delay orthogonal `y`-axis `delta_px(NM-M)`: `D=0.60 s: +0.0595 (p=1.91e-6, 20/20)`, `D=1.00 s: +0.0490 (p=3.81e-6, 19/20)`, `D=1.80 s: +0.0402 (p=3.81e-6, 19/20)`, `dist (1.40 s): +0.0571 (p=1.72e-5, 19/20)`.
4. **Secondary non-gating metric:** `delay_pfc_m_sel_d100 = -0.0556 Hz (p = 0.7217, 11/20)` at `g_wm_pA = 45.0 pA` (preserved honestly without retuning).

## 3. Provenance

- Qualification seeds `[14441..14460]` are now **consumed/exposed** and must NOT be reused for future blind R7 v2 qualification.
- Minor runner patch recorded prior to execution: fixed `_plot_v1_spont(spont, v1)` signature call and wrote receipt JSON before plotting (zero parameter or gate changes).
