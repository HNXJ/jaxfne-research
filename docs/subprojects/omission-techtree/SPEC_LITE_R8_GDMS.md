# Lite Rung 8 (`fixation gdms`) — Pre-Execution Qualification Specification

**Author:** HN  
**Status:** `FROZEN_PRE_EXEC` (reserved qualification seeds `[14521..14540]` **NOT executed**)  
**Design & dev-check basis:** [`DESIGN_LITE_R8_GDMS.md`](DESIGN_LITE_R8_GDMS.md) · [`techtree_lite_r8_gdms_devcheck_8.json`](../../../works/fixation-oglo/data/techtree_lite_r8_gdms_devcheck_8.json)  
**Module:** [`jomission/omission_techtree/lite_r8_gdms.py`](../../../jomission/omission_techtree/lite_r8_gdms.py) (`GDMS_QUAL_CONDITIONS`, 30 rows; `GDMS_QUAL_DT005_COND_NAMES`, 6 rows)  
**Qualification Seeds:** `LITE_R8_QUAL_SEEDS_20 = [14521..14540]` (`dt = 0.05 ms` on `[14521..14526]`).  
**Locked / Untouched:** Confirmatory `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`; `R1–R7` `[14101..14500]`; `g_om_pA = 0.0`; `empirical_omission_data_accessed = false`.

---

## 1. Qualification Gates (`R8-G1..R8-G6`, `n = 20`, exact paired sign-flip two-sided `p_sf < 0.05`)

| Gate | Requirement |
|---|---|
| **`R8-G1` Closure, determinism & firewall** | 100% completed, `0` aborts, `all_finite = true`, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`, `repeat_diff == 0.0`, `g_om_pA == 0.0` |
| **`R8-G2` NoStim silence & zero premature comparison** | `nostim_max_m_l2 < 0.05`, `nostim_max_d < 0.05`, `d100_max_sample_d < 0.05` |
| **`R8-G3` Vector retention & distractor immunity** | `cos_ret_y_d100 >= 0.90 (p_sf < 0.05)`, `cos_ret_dist >= 0.90 (p_sf < 0.05)`, `dist_max_m_other < 0.05`, `AC_AC delay_cos_ret_mean >= 0.90` |
| **`R8-G4` Graded psychometric curve & diagonal blends** | `spearman_d_diff >= 0.90`, `comp_nm_minus_m_y_d100 > 0.0 (p_sf < 0.05)`, `comp_ac_bd_minus_ac_ac > 0.0 (p_sf < 0.05)`, `pfc_s_choice_nm_minus_m_y_d100 > 0.0 (p_sf < 0.05)` |
| **`R8-G5` Unconfounded behavior & ablations** | `spearman_dpx >= 0.80`, `delta_px_nm_minus_m_y_d100 > 0.0 (p_sf < 0.05)`, `y_ortho_acc > 0.75`; `NoWM` collapses `d = 0.0`, `ablation_y_nowm > 0.0 (p_sf < 0.05)`, `|nowm| < |full|/2`; `NoComp` preserves `cos_ret_y_nocomp >= 0.90`, collapses `d = 0.0`, `ablation_y_nocomp > 0.0 (p_sf < 0.05)`, `|nocomp| < |full|/2` |
| **`R8-G6` `dt = 0.05 ms` robustness** | `n = 6` (`[14521..14526]`, `GDMS_QUAL_DT005_COND_NAMES`): 100% completed, `0` aborts, `max_cell_rate_hz < 40.0`, `dt005_nostim_m_l2 < 0.05`, `dt005_cos_ret >= 0.90` (`C_CD000`, `C_CD050`, `C_CD100`) |
