# Fixation-OGLO — 5-Area Stage 1 Synthesis (Opus-Revised, v1)

**Status:** **`A5_S1_A1_M1_FF2p5` ADMISSIBLE (`all_pass = true`)** · `OGLO5_CONF_SEEDS_8 = [4027..4034]` remains **LOCKED**.
**Date:** 2026-12-21
**Sealed Spec SHA:** `4fce9318` (`docs/programme/SPEC_FIXATION_OGLO_5AREA_STAGE1_V1.md`)
**Review Record:** `docs/programme/OPUS_ARGUMENT_FIXATION_OGLO_5AREA_STAGE1_2026-12-21.md`
**Receipt:** `results/fixation_oglo/fixation_oglo_5area_stage1_v1.json` (`960.4 s`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`)
**Empirical Firewall:** `empirical_omission_data_accessed = false`.

---

## 1. Key Scientific Outcomes

1. **Feedforward trim (`FEF→PFC: 2.8 → 2.5`) passes ALL admissibility (`A1` & `A2`), outperforming `PFC inh_scale: 1.30 → 1.40` (`A3`):**
   - `A5_S1_A1_M1_FF2p5`: `p4 PFC E = 19.69 Hz` (passes the `20.0 Hz` admissibility ceiling with `0.31 Hz` headroom, `all_pass = true`, though `0.69 Hz` above the tighter `19.0 Hz` spec target), `E(p1–4) = 5.83/5.03/7.08/10.69/15.74 Hz`, `gate(fx/D/O/sel) = 0.0006/0.1082/0.6677/+0.5595`, `PFC(O_fx/O_del/O_id) = +3.38/+2.96/+1.04 Hz` (normalized `0.2103 / 0.1832 / 0.0657`), `FEF(O_del/O_id) = +1.22/+0.44 Hz`, `LO_V1 = +1.78 Hz`.
   - `A5_S1_A2_M0_FF2p5`: `p4 PFC E = 19.19 Hz` (`all_pass = true`), `sel = -0.0232`, `PFC(O_fx/O_del/O_id) = -0.06/-0.16/+0.02 Hz`.
   - `A5_S1_A3_M1_INH1p40` (sensitivity only): **still misses ceiling** (`p4 PFC E = 20.72 Hz`, `all_pass = false`).
2. **Mystery of the `20 Hz` ceiling miss resolved — U-shaped response, NOT a monotonic ramp:**
   - Position-resolved intact PFC E rates (`A1`): **`p1 = 17.99`, `p2 = 11.89`, `p3 = 13.39`, `p4 = 19.69 Hz`** (same U-shape in `FEF`: `13.24 / 7.66 / 8.30 / 13.54 Hz`).
   - `p1` reflects fresh onset; `p2/p3` dip under STD depression of repeated `A`; `p4` rebounds sharply as the **local oddball `B`** on an un-adapted channel.
3. **Tempo-transfer falsifier (`A4`: `400/400 ms` = `800 ms` SOA, `f_osc = 1.00 Hz` frozen) did NOT trigger (`tempo_falsifier_triggered = false`):**
   - Selectivity stayed strongly positive (`sel = +0.4756`, `fx = 0.0008`, `D = 0.0265`, `O = 0.5021`; only `-0.0839` below `A1`, `p_Holm = 0.04688`), and `O_temp_vs_delay_PFC` was **+3.03 Hz** (`A1 − A4 = -0.0769 Hz`, `p_sf = 0.51562`).
   - Faster `800 ms` SOA raised `PFC E` to `p1 = 21.37 Hz` and `p4 = 22.07 Hz` (`all_pass = false`) and deepened `p3` negativity (`-0.222 → -0.548 Hz, p_sf = 0.0078125`).
4. **Exact discrete Holm cap (`m = 6`) cleared:** **5/6** primary contrasts cleared **`p_Holm = 0.046875 < 0.05`** (`a1_minus_a2` selectivity `+0.5827`, `O_del PFC +3.1155 Hz`, `O_id PFC +1.0166 Hz`, `O_del FEF +1.2753 Hz`, `a1_minus_a4` selectivity `+0.0839`). Only `a1_minus_a4_O_temp_delay_PFC` was null (`-0.0769 Hz, p_Holm = 0.515625`) — confirming survival of tempo transfer!

---

## 2. Primary Contrasts (`m = 6`, `n = 8` Independent Seeds)

| Contrast | Mean | 95% CI | `n_pos` | Raw `p_sf` | `p_Holm` |
|---|---:|---|---:|---:|---:|
| `a1_minus_a2_selectivity` | +0.5827 | [+0.5370, +0.6283] | 8/8 | 0.00781 | **0.04688** |
| `a1_minus_a2_O_temp_delay_PFC` | +3.1155 | [+1.6905, +4.5404] | 8/8 | 0.00781 | **0.04688** |
| `a1_minus_a2_O_ident_pooled_PFC` | +1.0166 | [+0.5264, +1.5067] | 8/8 | 0.00781 | **0.04688** |
| `a1_minus_a2_O_temp_delay_FEF` | +1.2753 | [+0.5740, +1.9766] | 8/8 | 0.00781 | **0.04688** |
| `a1_minus_a4_selectivity` | +0.0839 | [+0.0429, +0.1249] | 8/8 | 0.00781 | **0.04688** |
| `a1_minus_a4_O_temp_delay_PFC` | -0.0769 | [-0.3626, +0.2088] | 3/8 | 0.51562 | 0.51562 |

**Secondary (descriptive; computed on active `p1–p4` mean rather than `p4` alone as sketched in spec):** `a3_minus_a1_E_p1p4_PFC = +0.8391 Hz` (`8/8`, `p_sf = 0.0078125`); `a3_minus_a1_O_temp_delay_PFC_norm = +0.0093` (`7/8`, `p_sf = 0.015625`); `a1_minus_a2_E_p1p4_PFC = +0.3114 Hz` (`8/8`, `p_sf = 0.0078125`).

---

## 3. Open Limitations & Next Step

- **5-area confirmation readiness:** `A5_S1_A1_M1_FF2p5` is now the clean admissible 5-area candidate (`p4 PFC E = 19.69 Hz`, margin `0.31 Hz` below `20.0 Hz`). A prospective confirmation spec on locked `OGLO5_CONF_SEEDS_8 = [4027..4034]` (with `m <= 6` primary contrasts) can be prepared once owner authorizes it.
- **Note on `p3` & clock:** `p3` identity omission in `A1` remains mildly negative (`-0.222 Hz, p_sf = 0.3203`). Although `A4` did not collapse at `800 ms` SOA (`sel = +0.4756`), an input-entrained / phase-resetting oscillator remains the principled future replacement for fixed `f_osc`.
- **Empirical omission firewall (`/mnt/f/nwb-omission`)** remains strictly locked.
