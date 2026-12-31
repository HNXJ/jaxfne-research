# Lite Rung 7 v3 (`fixation dms`, Dwell-Gated Schmitt Trigger) — Qualification Synthesis (`QUALIFIED`, `6/6 PASS`)

**Author:** HN  
**Verdict:** **`QUALIFIED`** (`6/6` unchanged gates **`PASS`**, zero waivers, zero retrospective retuning)  
**Pre-execution freeze SHA:** `4af179d24177b4a77c61f34df91338d88e66b65a`  
**Receipt:** [`works/fixation-oglo/data/techtree_lite_r7_dms_v3_qual.json`](../../../works/fixation-oglo/data/techtree_lite_r7_dms_v3_qual.json) (`QUAL_LITE_R7_DMS_V3`, `n = 20` on `[14481..14500]`, `dt = 0.05 ms` on `[14481..14486]`, `1359.7 s` compute)  
**Prior lineages (preserved immutably):**
- `Lite R7 v1` (`179ae21e`, `PARTIAL_NEGATIVE`, `4/6 PASS`, consumed `[14441..14460]`) — [`SYNTHESIS_LITE_R7_DMS.md`](SYNTHESIS_LITE_R7_DMS.md)
- `Lite R7 v2` (`97d60d06`, `PARTIAL_NEGATIVE`, `4/6 PASS`, `0/660` aborts, consumed `[14461..14480]`) — [`SYNTHESIS_LITE_R7_DMS_V2.md`](SYNTHESIS_LITE_R7_DMS_V2.md)

**Firewall:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero schedule/slot/distractor/identity oracles · zero diff on `adexeph_tfne.py`, `lite_r1..r6*`, `techtree_lite_r7_dms_qual.json`, and `techtree_lite_r7_dms_v2_qual.json`.  
**Visualization:**
- `V0`: [`figures/lite_r7_v3_v0_schematic.png`](figures/lite_r7_v3_v0_schematic.png) (reused 135-neuron schematic + ephaptic kernel)
- `V1`: [`figures/lite_r7_v3_v1_spont_raster.png`](figures/lite_r7_v3_v1_spont_raster.png) (reused 1 s spontaneous raster)
- `V2`: [`figures/lite_r7_v3_v2_closed_loop.png`](figures/lite_r7_v3_v2_closed_loop.png) (`CD_D100` vs `CC_D100`, seed `14481`: bitwise-identical pre-Test `p_x`, clean post-Test divergence)
- `V3`: [`figures/lite_r7_v3_v3_atlas.png`](figures/lite_r7_v3_v3_atlas.png) (`passed=True`: delay retention, comparator, orthogonal `y`-axis double dissociation)

---

## 1. Gate Outcomes (`R7-G1..R7-G6`, unchanged frozen `SPEC_LITE_R7_DMS_V3.md`)

| Gate | Status | Observed Evidence |
|---|---|---|
| **`R7-G1` Closure, determinism & firewall** | **`PASS`** | `660/660` done, `0` aborts (including all `Alpha0`), `all_finite=true`, `max_r_50=0.8733 < 1.0`, `max_cell_rate_hz=21.63 < 40.0`, `repeat_diff=0.0`, `g_om_pA=0.0`. |
| **`R7-G2` NoStim silence & zero premature comparison** | **`PASS`** | `nostim_max_m_wm = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0`. |
| **`R7-G3` Delay retention & distractor immunity** | **`PASS`** | `delay_m_wm_sel_d100 = +0.8750 (p=1.91e-6, 20/20)`, `delay_m_wm_sel_dist = +0.8186 (p=1.91e-6, 20/20)`, `dist_max_m_wm_other = 0.0`. |
| **`R7-G4` Neural match/nonmatch comparison** | **`PASS`** | `comp_match_d100 = +0.6264 (p=1.91e-6, 20/20)`, `comp_nonmatch_d100 = +0.6981 (p=1.91e-6, 20/20)`, `pfc_s_choice_nm_minus_m_d100 = +1.1042 Hz (p=5.04e-4, 16/20)`. |
| **`R7-G5` Unconfounded closed-loop behavior & ablations** | **`PASS`** | `delta_px_nm_minus_m_y_d100 = +0.0504 (p=1.91e-6, 20/20, y_ortho_acc = 1.0)`; `NoWM = -0.0035 (p=0.0887, acc=0.325, max_d=0.0, abl=+0.0539, p=1.91e-6, 20/20)`; `NoComp = -0.0002 (p=0.9226, acc=0.575, m_wm=+0.8750, max_d=0.0, abl=+0.0505, p=1.91e-6, 20/20)`. |
| **`R7-G6` `dt = 0.05 ms` robustness** | **`PASS`** | `30/30` done, `0` aborts, `max_cell_rate_hz = 20.38 < 40.0`, `nostim_max_m_wm = 0.0`, `d100_delay_m_wm_sel = 0.8757`. |

## 2. Lineage Progression (`R7 v1` → `R7 v2` → `R7 v3`)

| Lineage | Trigger | Seeds | `R7-G1` | `R7-G2` | `R7-G3` | `R7-G4` | `R7-G5` | `R7-G6` | Verdict |
|---|---|---|:-:|:-:|:-:|:-:|:-:|:-:|---|
| **`v1`** | `diff` (`dy >= 0.32`) | `[14441..14460]` | FAIL | PASS | FAIL | PASS | PASS | PASS | `PARTIAL_NEGATIVE (4/6)` |
| **`v2`** | `schmitt` (`y_hi=0.40, k=1`) | `[14461..14480]` | PASS | FAIL | FAIL | PASS | PASS | PASS | `PARTIAL_NEGATIVE (4/6)` |
| **`v3`** | `schmitt` (`y_hi=0.40, k=2`) | `[14481..14500]` | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **`QUALIFIED (6/6)`** |

## 3. Additional Validated Results & Preserved Limitations

- **Variable-delay orthogonal `y`-axis `delta_px(NM-M)` (`n = 20`):**
  - `D = 0.60 s`: `+0.0544 (p=1.91e-6, 20/20, acc=1.00)`
  - `D = 1.00 s`: `+0.0504 (p=1.91e-6, 20/20, acc=1.00)`
  - `D = 1.80 s`: `+0.0484 (p=1.91e-6, 20/20, acc=0.925)`
  - `dist (1.40 s, K at +0.60 s)`: `+0.0561 (p=1.53e-5, 18/20, acc=0.90)`
  - `Alpha0` (`alpha = 0.0`): `+0.0659 (p=1.91e-6, 20/20, acc=1.00)`
- **Secondary non-gating metric:** `delay_pfc_m_sel_d100 = +0.0754 Hz (p = 0.5856, 11/20)` at `g_wm_pA = 45.0 pA` (preserved honestly; stronger delay-period `PFC(M)` spiking expression remains a future opportunity without retuning `R7 v3`).
- **Consumed seeds:** `[14481..14500]` are now exposed/archived.
