# Lite Rung 7 (`fixation dms`) — Pre-Execution Qualification Specification

**Author:** HN  
**Status:** `FROZEN_PRE_EXEC` (critic `8b3b2ea6` `ACCEPT 96/100`; ready for single-shot `[14441..14460]`)  
**Design & dev-check basis:** [`DESIGN_LITE_R7_DMS.md`](DESIGN_LITE_R7_DMS.md) · [`techtree_lite_r7_dms_devcheck_8.json`](../../../works/fixation-oglo/data/techtree_lite_r7_dms_devcheck_8.json)  
**Module:** [`jomission/omission_techtree/lite_r7_dms.py`](../../../jomission/omission_techtree/lite_r7_dms.py) (zero changes to `adexeph_tfne.py`, `lite_r1..r6`, `lite_r6_fourglo.py`, `lite_r6_fundaid.py`, `lite_r6_egm.py`)  
**Reserved Qualification Seeds:** `LITE_R7_QUAL_SEEDS_20 = [14441..14460]` (`dt = 0.05 ms` on `[14441..14446]`).  
**Locked / Untouched:** Confirmatory `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`; `R1–R6` `[14101..14420]`; `empirical_omission_data_accessed = false`; `g_om_pA = 0.0`.

---

## 1. Frozen Mechanism & Parameter Set (`DMSParams`)

- `tau_r_ctx_s = 0.08`, `r_ctx_base_hz = 8.0`, `y_norm_hz = 8.0`, `wta_margin = 0.20`, `env_decay = 0.85`
- `evt_thr = 0.32`, `ref_steps = 10`, `onset_lag_steps = 12`
- `tau_wm_s = 6.0`, `m_lock = 0.70`
- `g_wm_pA = 45.0`, `g_choice_pA = 160.0`
- `u_dep = 1.20`, `stim_pA = 220.0`, `stim_dur_steps = 5`, `sample_start_step = 150`, `tail_steps = 35`, `choice_window_steps = 20`, `evoked_window_steps = 8`, `g_om_pA = 0.0`

## 2. Unconfounded Qualification Battery Design

Because `devcheck_8` (`[14421..14428]`) proved that single-pair `x`-axis `AB - AA` carries a `+0.18` direct sensory-motor push (`NoWM_AB - NoWM_AA = +0.1801`), the frozen qualification runner for `[14441..14460]` **MUST** use `DMS_QUAL_CONDITIONS` and `DMS_QUAL_DT005_COND_NAMES` from `lite_r7_dms.py` (NOT the dev `DMS_CONDITIONS` / `DMS_DT005_COND_NAMES`):
- **Nominal `D = 1.00 s` (counterbalanced):** `AA_D100`, `BB_D100`, `CC_D100`, `DD_D100` vs `AB_D100`, `BA_D100`, `CD_D100`, `DC_D100`.
- **Variable delays (orthogonal `y`-axis):** `D = 0.60 s` and `D = 1.80 s` (`CC/DD/CD/DC`).
- **Mid-delay distractor (`D = 1.40 s`, `K` at `+0.60 s`):** `ACA_dist`, `ACB_dist`, `CAC_dist`, `CAD_dist` (primary unconfounded behavioral contrast: `CAD_dist - CAC_dist`).
- **Ablations on orthogonal `y`-axis:** `NoWM_{CC,DD,CD,DC}`, `NoComp_{CC,DD,CD,DC}`, `Alpha0_{CC,DD,CD,DC}`.
- **Silence:** `NoStim`.
- **`dt = 0.05 ms` subset (`[14441..14446]`, `DMS_QUAL_DT005_COND_NAMES`):** `NoStim`, `CC_D100`, `CD_D100`, `CAC_dist`, `CAD_dist`.

## 3. Qualification Gates (`R7-G1..R7-G6`, `n = 20`, exact paired sign-flip two-sided `p_sf < 0.05`)

| Gate | Requirement |
|---|---|
| **`R7-G1` Closure, determinism & firewall** | 100% trials completed, `0` aborts, `all_finite = true`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0` |
| **`R7-G2` NoStim silence & zero premature comparison** | `NoStim max_m_wm < 0.05`, `NoStim max_d < 0.05`, `D100 max_sample_d < 0.05` |
| **`R7-G3` Delay retention & distractor immunity** | `delay_m_wm_sel_d100 > 0.70 (p_sf < 0.05)`, `delay_m_wm_sel_dist > 0.70 (p_sf < 0.05)`, `dist_max_m_wm_other < 0.05` |
| **`R7-G4` Neural match/nonmatch comparison** | `comp_match_d100 > 0.40 (p_sf < 0.05)`, `comp_nonmatch_d100 > 0.40 (p_sf < 0.05)`, `pfc_s_choice_nm_minus_m_d100 > 0.0 (p_sf < 0.05)` |
| **`R7-G5` Unconfounded closed-loop behavior & ablations** | `delta_px_nm_minus_m_y_d100 > 0.0 (p_sf < 0.05)`, `y_ortho_acc > 0.75`, `NoWM` collapses `d_match = d_nonmatch = 0.0`, satisfies `delta_px_nm_minus_m_y_d100 - delta_px_nm_minus_m_y_nowm > 0.0 (p_sf < 0.05)` and `|delta_px_nm_minus_m_y_nowm| < |delta_px_nm_minus_m_y_d100| / 2`; `NoComp` preserves `delay_m_wm_sel_y_nocomp > 0.70`, collapses `d_match = d_nonmatch = 0.0`, satisfies `delta_px_nm_minus_m_y_d100 - delta_px_nm_minus_m_y_nocomp > 0.0 (p_sf < 0.05)` and `|delta_px_nm_minus_m_y_nocomp| < |delta_px_nm_minus_m_y_d100| / 2` |
| **`R7-G6` `dt = 0.05 ms` robustness** | `n = 6` (`[14441..14446]`, `DMS_QUAL_DT005_COND_NAMES`): 100% completed, `0` aborts, `max_cell_rate_hz < 40.0`, `NoStim max_m_wm < 0.05`, `delay_m_wm_sel_d100 > 0.70` evaluated on the `dt = 0.05 ms` subset (`CC_D100`, `CD_D100`) |

## 4. Secondary Reported Metrics (Non-Gating, Preserved Honestly)

- `delay_pfc_m_sel_d100` (Hz): observed `+0.2679 Hz (p = 0.4375, 3/8)` in `devcheck_8` at `g_wm_pA = 45.0 pA`; reported verbatim without post-hoc retuning.
- `Alpha0` vs `alpha = 0.02`: ephaptic coupling comparison (`max_cell_rate_hz`, comparator purity, `delta_px`).
- Variable delay retention curve across `D ∈ {0.60, 1.00, 1.80} s`.
