# Fixation-GLO — Post-Freeze Bounded Extension Spec: `FIXATION-GLO-WX-CORRESP-V1`

**Status:** `SEALED_PRE_EXECUTION` (`OPT_WX_ISOLATED_LAMINAR_3ARM`, selected by `ocma-automata` vote `88.0/100`, `docs/programme/automata_log_fixation_glo_ext.jsonl`).  
**Date:** 2026-12-23  
**Frozen Manuscript Preservation:** `paper/jomission_fixation_glo_v2_wx/` (`2f8b1ac9`, `25/25` SHA-256 manifest) is **strictly untouched**.  
**Disjoint Seeds (Fresh):** `WX_EXT_DEV_8 = [2050, 2051, 2052, 2053, 2054, 2055, 2056, 2057]` (all retired `2018..2042`, `3018..3034`, `4018..4034` seeds mechanically refused).  
**Empirical Omission Firewall:** `zero_omissions_verified = true`, `empirical_omission_data_accessed = false`.

---

## 1. Scientific Question (`P3: V1 S − M` Laminar Enrichment)

In frozen `Fixation-GLO` (`CONF_SEEDS_8`), `P3` (`V1 S − M` local-oddball enrichment) failed (`-0.147 Hz`, `95% CI [-1.169, +0.875]`). Prior `B8_B` confounded 4 simultaneous V1 parameter edits. Here we isolate **two clean laminar mechanisms** against a matched frozen-`B8_A` baseline on fresh `WX_EXT_DEV_8 = [2050..2057]`:

| Arm | `v1_ms_scale` (`M→S`) | `v1_ss_scale` (`S→S`) | `ff14_scale` (`V1→V4`) | Hypothesis |
| --- | ---: | ---: | ---: | --- |
| `WX_C0_Frozen_B8A_Ref` | `1.00` | `1.00` | `FROZEN_W["ff14_scale"]` (`1.00×`) | Fresh-seed replication reference |
| `WX_C1_V1_MS_Gain_Matched` | `1.35` | `1.00` | `0.85 × FROZEN_W["ff14_scale"]` | Feedforward `M→S` gain with matched `V1→V4` drive |
| `WX_C2_V1_SS_Recurrent` | `1.00` | `1.60` | `FROZEN_W["ff14_scale"]` (`1.00×`) | Local `L2/3` recurrent `S→S` amplification |

All other `B8_A` parameters (`err_pfc_gain = 0.70`, `use_cascade = true`, `use_dual_sign_pe = true`, `v4_direct_bypass = 0.0`, `k_v = 0.0`, `zero_u_ab_oracle_in_pfc = true`) are held **100% frozen**.

---

## 2. Primary Endpoints & Noncompensatory Guardrails (`n = 8`, Paired vs `C0`)

- **Target metric:** `V1_LO_S_minus_M_hz` (`(LO_V1_S - LO_V1_M)` per seed, `> 0`).
- **Primary paired contrasts (`m = 2`, exact Holm floor `2/128 = 0.015625`):**
  1. `c1_minus_c0_V1_S_minus_M`
  2. `c2_minus_c0_V1_S_minus_M`
- **Hard guardrails (reject any arm that violates):**
  - `P5` `V1` GO silence: `|PFC_GO|` preserved and `|V1_GO| / |PFC_GO| < 0.15`;
  - `PFC_tgt_dP4_intact_hz < 30.0 Hz`;
  - Active `E` rates in `[2.0, 20.0] Hz` across `V1, V4, PFC`.
- **Negative results preserved verbatim:** If neither `C1` nor `C2` achieves `V1 S − M > 0` while passing all guardrails, report the failure cleanly without post-hoc retuning.
