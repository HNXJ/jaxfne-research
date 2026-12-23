# Fixation-OGLO — 5-Area Stage 5: Calibrated Schmitt-IOI & Headroom Repair (v1)

**Status:** `SEALED_PRE_EXECUTION` (`OPT_B_ONTH080_REFR055_FF2P35`, selected by `ocma-automata` vote `88.8/100`, `docs/programme/automata_log_fixation_oglo.jsonl`).  
**Date:** 2026-12-23  
**Diagnostic Basis:** [`results/fixation_oglo/fixation_oglo_5area_stage4_ioi_diag_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage4_ioi_diag_v1.json) (`303.8 s`, `OGLO5_DEV_SEEDS_8 = [4018..4025]`):
- **Root cause of Stage 4 `T_hat` downward bias (`-9.5% / -15.4% / -17.8%`):** Bimodal short-IOI contamination (`21.9% / 33.6% / 41.9%` `< 0.85 * SOA`) from both (a) intra-stimulus double-triggers (`p1` total edges `990 / 1068 / 1110` vs `960` trials; `ev0` transiently hits `0.0` inside stimulus slots while `refr_s = 0.35 s < slot_dur`) and (b) delay-slot noise crossings (`d1..d4` `ev0_max_mean = 0.13–0.24 > ON_TH = 0.16`, `~35–52` false edges per slot). Clean mode was already accurate to `±6 ms` (`p50 = 0.998 / 1.196 / 1.494 s`).
- **Root cause of `A2` (`SOA=1000 ms`) headroom risk (`p4 PFC E = 19.81 Hz`, max seed `23.09 Hz`):** `ff_pfc_mean = 0.0713` accounts for **`90.6%`** of excitatory drive entering PFC (`err_pos = 5.1%`, `err_neg = 2.9%`, `nmda = 1.4%`).

**Runner:** `scripts/run_fixation_oglo_5area_stage5.py` → `results/fixation_oglo/fixation_oglo_5area_stage5_v1.json`.

---

## 1. Frozen Deltas Relative to Stage 4

1. **Schmitt onset threshold:** `ON_TH: 0.16 → 0.80` (`>3.3×` above delay-slot noise `0.24`, `>8×` below weakest stimulus peak `6.49`). `OFF_TH = 0.04` unchanged.
2. **Adaptive causal refractory:** `refr_eff = max(0.35, 0.55 * t_hat)` (blocks intra-stimulus double-triggers while preserving sensitivity to downward SOA shifts from `1.50 s` to `1.00 s`: `0.55 * 1.50 = 0.825 s < 1.00 s`).
3. **Matched feedforward trim:** `FEF → PFC: 2.50 → 2.35` across **all 4 arms** (including `A1_Fixed1Hz` control) so every `A3 − A1` primary contrast remains strictly unconfounded.

All other Stage 4 parameters (`strict_on_dur_reset = true`, sustain `0.040 s`, `eta_T = 0.35`, `T_init = 0.70 s`, `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, `symmetric_iti_decay = true`, `continuous_amp_env_iti_decay = true`) are held **100% frozen**.

---

## 2. Four Arms & Pre-Registered Targets (`m = 4 <= 6`)

| Arm | `adaptive_ioi` | `FEF → PFC` | True SOA (ms) | Role |
|---|---|---:|---:|---|
| `A5_S5_A1_Fixed1Hz_SOA1200` | `False` (`1.00 Hz`) | `2.35` | `1200` | Matched negative clock control |
| `A5_S5_A2_CalSchmitt_SOA1000` | `True` | `2.35` | `1000` | Standard-tempo bias & headroom check |
| `A5_S5_A3_CalSchmitt_SOA1200` | `True` | `2.35` | `1200` | Primary head-to-head vs `A1` |
| `A5_S5_A4_CalSchmitt_SOA1500` | `True` | `2.35` | `1500` | Slow-tempo bias & selectivity check |

**Primary paired contrast family (`m = 4`, exact Holm floor `4/128 = 0.03125 < 0.05` at `n = 8`):**
`a3_minus_a1_selectivity`, `a3_minus_a1_O_temp_delay_PFC`, `a3_minus_a1_O_ident_pooled_PFC`, `a3_minus_a1_O_temp_delay_FEF`.

**Quantitative Stage 5 repair targets (pre-registered):**
- `|T_hat - SOA| / SOA < 0.03` across all three adaptive SOAs (`1000 / 1200 / 1500 ms`);
- `short_ioi_frac (< 0.85 * SOA) < 0.05` across all three adaptive SOAs;
- `A2 p4 PFC E < 19.0 Hz` (`≥ 1.0 Hz` headroom below `20.0 Hz` admissibility ceiling);
- `admissibility.all_pass == true` for all `4/4` arms.

**Strict firewall & holds:** `empirical_omission_data_accessed = false`, `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked, `seed_2026_executed = false`.
