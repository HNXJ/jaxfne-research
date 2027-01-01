# Lite Rung 7 v2 (`fixation dms`) — Pre-Execution Qualification Specification

**Author:** HN  
**Status:** `FROZEN_PRE_EXEC` (fresh disjoint seeds `[14461..14480]` **NOT executed**)  
**Prior lineage (preserved immutably):** `Lite R7 v1` (`179ae21e`, `PARTIAL_NEGATIVE`, `4/6 PASS`, consumed seeds `[14441..14460]`) — [`SYNTHESIS_LITE_R7_DMS.md`](SYNTHESIS_LITE_R7_DMS.md)  
**Module:** [`jomission/omission_techtree/lite_r7_dms.py`](../../../jomission/omission_techtree/lite_r7_dms.py) (`onset_mode="diff"` default preserves R7 v1 bit-for-bit)  
**Qualification Seeds:** `LITE_R7_V2_QUAL_SEEDS_20 = [14461..14480]` (`dt = 0.05 ms` on `[14461..14466]`).  
**Locked / Untouched:** Confirmatory `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`; `R1–R6` `[14101..14420]`; consumed `R7 v1` `[14441..14460]`; `g_om_pA = 0.0`; `empirical_omission_data_accessed = false`.

---

## 1. Single Principal Delta Over `Lite R7 v1`

1. **Diagnosed root cause in `R7 v1` (`14445`, `14452`):** Both seeds reached full `y_tgt = 0.800` on Sample `A`, yet the slew-rate detector (`dy = y_tgt - y_env >= 0.32`) missed both because `y_tgt` ramped smoothly across 3 steps (`14445`: `0.207 → 0.425 → 0.660 → 0.800`, max `dy = 0.234`; `14452`: `0.221 → 0.514 → 0.799 → 0.800`, max `dy = 0.293`). Missing the Sample allowed either an opponent rebound (`CC_D100`, `t = 158`) or distractor `C` (`ACA_dist`, `t = 187`) to latch `m_wm`.
2. **Exact R7 v2 replacement (`DMS_V2_PARAMS`):** Biophysical hysteresis **Schmitt-trigger** onset detector (`onset_mode="schmitt"`, `y_hi = 0.40`, `y_lo = 0.10`, `ref_steps = 10`):
   - Fires `u_evt[m] = 1.0`, `armed[m] = False`, `ref_ctr[m] = ref_steps` when `armed[m]` and `ref_ctr[m] == 0` and `y_tgt[m] >= y_hi`.
   - Re-arms `armed[m] = True` when `(not armed[m])` and `ref_ctr[m] == 0` and `y_tgt[m] <= y_lo`.
   - Verified on `[14445, 14452]`: `10/10` perfect (`NoStim = 0.000`, `AA/CC_D100 m_s = 0.872`, `ACA/CAC_dist m_s = 0.816`, `m_o = 0.000`, `0` aborts).
3. **`ITI` state hygiene:** Resets `dms = DMSState.zeros(dms_params)` whenever `cur_state == TrialState.ITI` under `onset_mode != "diff"` so an aborted retry never leaks stale `onset_buf`.

All other parameters (`tau_r_ctx_s=0.08`, `r_ctx_base_hz=8.0`, `y_norm_hz=8.0`, `wta_margin=0.20`, `onset_lag_steps=12`, `tau_wm_s=6.0`, `m_lock=0.70`, `g_wm_pA=45.0`, `g_choice_pA=160.0`, `u_dep=1.20`, `stim_pA=220.0`, `g_om_pA=0.0`), **`DMS_QUAL_CONDITIONS` (33 rows)**, **`DMS_QUAL_DT005_COND_NAMES` (5 rows)**, and **all 6 gates `R7-G1..R7-G6`** remain **100% unchanged** from [`SPEC_LITE_R7_DMS.md`](SPEC_LITE_R7_DMS.md).
