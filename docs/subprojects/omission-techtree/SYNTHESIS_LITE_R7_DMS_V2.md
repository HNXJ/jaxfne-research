# Lite Rung 7 v2 (`fixation dms`, Schmitt Trigger) — Qualification Synthesis (`PARTIAL_NEGATIVE`, `4/6 PASS`)

**Author:** HN  
**Verdict:** **`PARTIAL_NEGATIVE`** (`4/6` gates `PASS`, `2/6` gates `FAIL` — zero waivers, no retrospective retuning)  
**Pre-execution freeze SHA:** `91facf52a019b78d8730bbd91334df8aecdc1b41`  
**Receipt:** [`works/fixation-oglo/data/techtree_lite_r7_dms_v2_qual.json`](../../../works/fixation-oglo/data/techtree_lite_r7_dms_v2_qual.json) (`QUAL_LITE_R7_DMS_V2`, `n = 20` on `[14461..14480]`, `dt = 0.05 ms` on `[14461..14466]`, `668.9 s` compute)  
**Prior lineage (preserved immutably):** `Lite R7 v1` (`179ae21e`, `PARTIAL_NEGATIVE`, `4/6 PASS`, consumed `[14441..14460]`) — [`SYNTHESIS_LITE_R7_DMS.md`](SYNTHESIS_LITE_R7_DMS.md)  
**Firewall:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero schedule/slot/distractor/identity oracles · zero diff on `adexeph_tfne.py`, `lite_r1..r6*`, and `techtree_lite_r7_dms_qual.json`.  
**Visualization:**
- `V0`: [`figures/lite_r7_v2_v0_schematic.png`](figures/lite_r7_v2_v0_schematic.png) (reused 135-neuron schematic + ephaptic kernel)
- `V1`: [`figures/lite_r7_v2_v1_spont_raster.png`](figures/lite_r7_v2_v1_spont_raster.png) (reused 1 s spontaneous raster)
- `V2`: [`figures/lite_r7_v2_v2_closed_loop.png`](figures/lite_r7_v2_v2_closed_loop.png) (`CD_D100` vs `CC_D100`, seed `14461`)
- `V3`: [`figures/lite_r7_v2_v3_atlas.png`](figures/lite_r7_v2_v3_atlas.png) (delay retention, comparator, orthogonal `y`-axis double dissociation)

---

## 1. Gate Outcomes (`R7-G1..R7-G6`, unchanged frozen `SPEC_LITE_R7_DMS_V2.md`)

| Gate | Status | Observed Evidence |
|---|---|---|
| **`R7-G1` Closure, determinism & firewall** | **`PASS`** | **`660/660` done, `0` aborts (including all `Alpha0` conditions!)**, `all_finite=true`, `max_r_50=0.9794 < 1.0`, `max_Hz=23.27 < 40.0`, `repeat_diff=0.0`, `g_om_pA=0.0`. |
| **`R7-G2` NoStim silence & zero premature comparison** | **`FAIL`** | `nostim_max_m_wm = 1.0`, `nostim_max_d = 0.1406`, `d100_max_sample_d = 0.80` (all `>= 0.05`). |
| **`R7-G3` Delay retention & distractor immunity** | **`FAIL`** | `delay_m_wm_sel_d100 = +0.7844 (p=7.63e-6, 19/20)`, `delay_m_wm_sel_dist = +0.7095 (p=7.63e-6, 18/20)`, **but `dist_max_m_wm_other = 0.7919 >= 0.05`**. |
| **`R7-G4` Neural match/nonmatch comparison** | **`PASS`** | `comp_match_d100 = +0.5376 (p=4.20e-5, 18/20)`, `comp_nonmatch_d100 = +0.6520 (p=1.91e-6, 20/20)`, `pfc_s_choice_nm_minus_m_d100 = +1.6979 Hz (p=7.63e-6, 18/20)`. |
| **`R7-G5` Unconfounded closed-loop behavior & ablations** | **`PASS`** | `delta_px_nm_minus_m_y_d100 = +0.0525 (p=9.54e-6, 19/20, y_ortho_acc = 0.90)`; `NoWM = +0.0006 (p=0.676, acc=0.525, max_d=0.0, abl=+0.0520, p=9.54e-6)`; `NoComp = -0.0022 (p=0.294, acc=0.375, m_wm=+0.7879, max_d=0.0, abl=+0.0548, p=5.72e-6)`. |
| **`R7-G6` `dt = 0.05 ms` robustness** | **`PASS`** | `30/30` done, `0` aborts, `max_Hz = 22.45 < 40.0`, `NoStim max_m_wm = 0.0`, `d100_delay_m_wm_sel = 0.8703`. |

## 2. Diagnostic Comparison: `R7 v1` (`diff`) vs `R7 v2` (`schmitt`)

Decay inversion (`exp(-t/6.0)`) on `NoStim` and `AA_D100` shows the exact tradeoff:
- Both `NoStim` and `AA_D100` report `delay_m_wm_other_max = 0.846482 = exp(-1.00/6.0)` → latched at step **`154`** (`u_evt` at step **`142`**), caused by an instantaneous 1-step spontaneous `V1(M)` excursion crossing `y_hi = 0.40` without any slew-rate or duration requirement.
- That single pre-sample false latch directly accounts for `R7-G2` (`nostim_max_m_wm = 1.0`, `d100_max_sample_d = 0.80`) and `R7-G3` (`dist_max_m_wm_other = 0.7919`).
- Meanwhile, `R7 v2` achieved **`0/660` aborts** (`R7-G1 PASS`) and reproduced strong orthogonal `y`-axis double dissociation (`y_d060_acc = 0.95`, `y_d180_acc = 1.00`, `y_dist_acc = 0.90`, `y_alpha0_acc = 0.95` vs `NoWM = 0.525`, `NoComp = 0.375`).
- Secondary non-gating metric: `delay_pfc_m_sel_d100 = -0.0040 Hz (p = 0.9908, 11/20)` at `g_wm_pA = 45.0 pA`.

## 3. Clear Path to `R7 v3` (Temporal Persistence / Dwell Gate)

- `R7 v1` (`diff`, single-step `dy >= 0.32`): `0` false alarms (`NoStim = 0.0`), smooth 3-step Sample ramps missed (`14445`, `14452`).
- `R7 v2` (`schmitt`, single-step `y_tgt >= 0.40`): catches smooth ramps, tripped by brief spontaneous burst (`t = 142`).
- **`R7 v3` candidate:** Schmitt trigger requiring **`k = 2` or `k = 3` consecutive chunks (`40–60 ms` sustained dwell)** above `y_hi = 0.40` (rejects brief spontaneous excursions while catching every `100 ms` DMS Sample pulse, whether steep or ramped).
- Qualification seeds **`[14461..14480]` are now consumed/exposed** and must not be reused for blind `R7 v3` qualification.
