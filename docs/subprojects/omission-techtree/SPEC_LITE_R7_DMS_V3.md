# Lite Rung 7 v3 (`fixation dms`) — Pre-Execution Qualification Specification

**Author:** HN  
**Status:** `FROZEN_PRE_EXEC` (fresh disjoint seeds `[14481..14500]` **NOT executed**)  
**Prior lineages (preserved immutably):**
- `Lite R7 v1` (`179ae21e`, `PARTIAL_NEGATIVE`, `4/6 PASS`, consumed `[14441..14460]`) — [`SYNTHESIS_LITE_R7_DMS.md`](SYNTHESIS_LITE_R7_DMS.md)
- `Lite R7 v2` (`97d60d06`, `PARTIAL_NEGATIVE`, `4/6 PASS`, `0/660` aborts, consumed `[14461..14480]`) — [`SYNTHESIS_LITE_R7_DMS_V2.md`](SYNTHESIS_LITE_R7_DMS_V2.md)

**Module:** [`jomission/omission_techtree/lite_r7_dms.py`](../../../jomission/omission_techtree/lite_r7_dms.py) (`onset_mode="diff"` preserves R7 v1 bit-for-bit; `dwell_steps=1` preserves R7 v2 bit-for-bit)  
**Qualification Seeds:** `LITE_R7_V3_QUAL_SEEDS_20 = [14481..14500]` (`dt = 0.05 ms` on `[14481..14486]`).  
**Locked / Untouched:** Confirmatory `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`; `R1–R6` `[14101..14420]`; consumed `R7 v1/v2` `[14441..14480]`; `g_om_pA = 0.0`; `empirical_omission_data_accessed = false`.

---

## 1. Single Principal Delta Over `Lite R7 v2`

- **Exact change (`DMS_V3_PARAMS`):** `dwell_steps = 2` (`40 ms` sustained persistence above `y_hi = 0.40` before firing the Schmitt trigger; `y_hi = 0.40`, `y_lo = 0.10`, `ref_steps = 10` unchanged from `R7 v2`).
- **40-seed empirical ROC calibration on already-consumed `[14441..14480]` (zero peeking at `[14481..14500]`):**
  - `NoStim` max consecutive steps above `y_hi = 0.40`: **`1`** (`0/40` false alarms for `k = 2`).
  - Pre-sample (`t < 150`) max consecutive steps above `y_hi = 0.40` across both `AA` and `CC`: **`0/40`** false alarms for `k = 2`.
  - Sample (`t ∈ [150..160]`) min consecutive steps above `y_hi = 0.40`: **`2`** (`40/40` `AA` hits + `40/40` `CC` hits for `k = 2`).
  - Every `y_hi ∈ {0.35, 0.40, 0.45, 0.50}` at `k = 2` achieved `0/40` FA and `80/80` hits; `y_hi = 0.40` preserves exact single-delta parity with `R7 v2`.

All other parameters, **`DMS_QUAL_CONDITIONS` (33 rows)**, **`DMS_QUAL_DT005_COND_NAMES` (5 rows)**, and **all 6 gates `R7-G1..R7-G6`** remain **100% unchanged** from [`SPEC_LITE_R7_DMS.md`](SPEC_LITE_R7_DMS.md).
