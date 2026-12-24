# Fixation-GLO — Post-Freeze Extension Synthesis: `FIXATION-GLO-WX-CORRESP-V1`

**Status:** **QUALIFIED WITH MINOR EDITS** (independent audit `ca3c22f9`; **frozen Fixation-GLO `2f8b1ac9` untouched**) · Fresh disjoint seeds `WX_EXT_DEV_8 = [2050..2057]` ONLY.  
**Date:** 2026-12-23  
**Sealed Spec:** [`docs/programme/SPEC_FIXATION_GLO_WX_CORRESP_V1.md`](SPEC_FIXATION_GLO_WX_CORRESP_V1.md) (`OPT_WX_ISOLATED_LAMINAR_3ARM`, `ocma-automata` vote `88.0/100`)  
**Receipt:** [`results/fixation_boat/fixation_glo_wx_corresp_v1.json`](../../results/fixation_boat/fixation_glo_wx_corresp_v1.json) (`229.7 s` run time on GPU via `suite_lock.py`)  
**Companion Analytical Note:** [`docs/programme/NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md`](NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md)  
**Firewall:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · Retired `2018..2042`, `3018..3034`, `4018..4034` mechanically refused.

---

## 1. Three-Arm Results (Estimator Identical to Frozen `P3`)

| Arm | `V1 LO` (`M / S / D`) (Hz) | **`V1 LO S − M`** (Hz) | `E` p4 (`V1/V4/PFC`) | `GO` (`V1/PFC`) | `P5` ratio | `PFC_tgt dP4` (mean `[min, max]`) | Guardrails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `WX_C0_Frozen_B8A_Ref` | `+2.65 / +3.05 / +0.01` | `+0.404` (`5/8, p=0.250`) | `6.62 / 7.18 / 13.57` | `-0.029 / +0.958` | `0.0299` | `+21.03 [15.90, 28.61]` | **`true`** |
| `WX_C1_V1_MS_Gain_Matched` (`M→S 1.35, V1→V4 0.85`) | `+2.63 / +4.01 / +0.01` | `+1.372` | `7.70 / 9.96 / 17.94` | `-0.026 / +2.932` | `0.0088` | **`+37.21 [27.23, 45.81]`** | **`false`** (`≥ 30 Hz`) |
| `WX_C2_V1_SS_Recurrent` (`S→S 1.60`) | `+2.66 / +3.34 / +0.01` | `+0.678` (`5/8, p=0.117`) | `6.80 / 7.86 / 14.53` | `-0.026 / +1.058` | `0.0246` | `+22.48 [16.36, 30.65]` | **`true`** |

## 2. Paired Contrasts (`m = 2`, Exact Holm Floor `2/128 = 0.015625`)

| Contrast | Mean (Hz) | 95% CI | `n_pos` | Raw `p_sf` | `p_Holm` | Guardrail Verdict |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| `c1_minus_c0_V1_S_minus_M` | **`+0.9679`** | `[+0.6080, +1.3277]` | `8/8` | `0.00781` | **`0.015625`** | **REJECTED (`PFC_tgt dP4 = +37.21 Hz ≥ 30`)** |
| `c2_minus_c0_V1_S_minus_M` | **`+0.2739`** | `[+0.1392, +0.4086]` | `8/8` | `0.00781` | **`0.015625`** | **ADMISSIBLE (`all_pass = true`)** |

## 3. Mechanistic Conclusion & Independent Critic Caveats (`ca3c22f9`)

- **Feedforward `M→S` boost (`C1`) vs local `L2/3` recurrence (`C2`):** Boosting `M→S` (`C1`) reproduces the prior `B8_B` downstream burst trade-off (`7/8` seeds exceed `PFC_tgt dP4 = 30 Hz`, even after trimming `V1→V4` to `0.85×`). Isolated local `S→S` recurrence (`C2`) raises `V1 S−M` consistently (`+0.274 Hz`, `8/8`, `p_Holm = 0.015625`) while keeping `V1 GO` silent (`-0.026 Hz`) and mean `PFC_tgt dP4` well below ceiling (`+22.48 Hz`; single-seed max `30.65 Hz`).
- **Caveat 1 — `P3` NOT claimed "solved" vs zero:** Fresh-seed `WX_C0` gives `V1 S−M = +0.404 Hz` (`[-0.370, +1.179], p_sf = 0.250`) vs retired `CONF_SEEDS_8` `-0.147 Hz` (`[-1.169, +0.875]`), reflecting large across-seed variance (`SD = 0.93 Hz`). Absolute `WX_C2` `V1 S−M = +0.678 Hz` (`[-0.159, +1.515], p_sf = 0.117, 5/8 > 0`) is **not independently significant vs zero**.
- **Caveat 2 — Guardrail code scope:** `glo_wx_corresp_v1.py` checks `p5_ratio < 0.15` numerically; qualitative `P5` checks hold across all 3 arms (`PFC GO` all `8/8 > 0, p_sf = 0.00781`; `V1 GO` all `p_sf ≥ 0.27`).
- **Caveat 3 — Frozen `2f8b1ac9` untouched:** All results live strictly in this separate post-freeze lineage (`git diff --stat 2f8b1ac9 -- paper/jomission_fixation_glo_v2_wx/` is empty).
