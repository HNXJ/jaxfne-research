# Fixation-OGLO — 5-Area Stage 1 Specification (Opus-Revised, v1)

**Status:** `SEALED_PRE_EXECUTION` (`OGLO5_DEV_SEEDS_8 = [4018..4025]` ONLY; `OGLO5_CONF_SEEDS_8 = [4027..4034]` locked).
**Date:** 2026-12-21
**Baseline:** `dev@f13f72bc` (Stage 0 sealed at `results/fixation_oglo/fixation_oglo_5area_stage0_v1.json`).
**Review Record:** `docs/programme/OPUS_ARGUMENT_FIXATION_OGLO_5AREA_STAGE1_2026-12-21.md` (Claude Opus CLI objections adopted).
**Runner:** `scripts/run_fixation_oglo_5area_stage1.py` -> `results/fixation_oglo/fixation_oglo_5area_stage1_v1.json`.

---

## 1. Strict Blind Firewall & Seed Guards

- `empirical_omission_data_accessed = false`. Zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.
- **Dev seeds:** `OGLO5_DEV_SEEDS_8 = [4018..4025]`.
- **Locked confirmation seeds:** `OGLO5_CONF_SEEDS_8 = [4027..4034]`.
- **Future confirmation multiplicity cap:** `m <= 6` primary contrasts (`6/128 = 0.046875 < 0.05` under exact two-sided sign-flip Holm at `n = 8`).
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, continuous exponential ITI decay across all dynamical states, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`.
- **Deferred:** `FB_SCALES_5` feedback-propagation boosting is explicitly excluded (rate-carry / firewall-target-seeking risk).

---

## 2. Four Pre-Registered Stage 1 Arms (`OGLO5_DEV_SEEDS_8`)

| Arm | Mode | `FF_SCALES_5[3]` (`FEF→PFC`) | `INH_SCALES_5[4]` (`PFC`) | `stim/delay` (ms) | `f_osc` (Hz) | Role |
|---|---|---:|---:|---:|---:|---|
| `A5_S1_A1_M1_FF2p5` | `cos` | **2.5** | 1.30 | 500 / 500 | 1.00 | Principal candidate (rate-only selection: `p4 PFC E <= 19.0 Hz`) |
| `A5_S1_A2_M0_FF2p5` | `sensory_only` | **2.5** | 1.30 | 500 / 500 | 1.00 | Matched null on identical substrate |
| `A5_S1_A3_M1_INH1p40` | `cos` | 2.8 | **1.40** | 500 / 500 | 1.00 | Sensitivity arm only (never selected over `A1`) |
| `A5_S1_A4_M1_FF2p5_SOA800ms` | `cos` | **2.5** | 1.30 | **400 / 400** | 1.00 | Tempo-transfer falsifier (1.25 Hz stimulus vs frozen 1.00 Hz clock) |

---

## 3. Required New Diagnostics & Primary Contrasts (`m = 6 <= 6`)

- **Position-resolved intact E rates:** `mean_rates_by_pos_intact_hz[area][p1|p2|p3|p4]` to quantify the `p1 -> p4` feedforward buildup ramp.
- **Baseline-normalized omission effects:** `O_fx / E(p1-4)`, `O_del / E(p1-4)`, `O_id / E(p1-4)` for `FEF` and `PFC` so rate scaling is separated from mechanism loss.
- **Pre-registered paired contrasts (`m = 6`):**
  1. `a1_minus_a2_selectivity`
  2. `a1_minus_a2_O_temp_delay_PFC`
  3. `a1_minus_a2_O_ident_pooled_PFC`
  4. `a1_minus_a2_O_temp_delay_FEF`
  5. `a1_minus_a4_selectivity` (tempo-transfer falsifier)
  6. `a1_minus_a4_O_temp_delay_PFC` (tempo-transfer falsifier)
- **Secondary (descriptive) contrasts:** `a3_minus_a1_p4_PFC_E`, `a3_minus_a1_O_temp_delay_PFC_norm`, `a1_minus_a2_p4_PFC_E`.
- **Predeclared falsifier for `A4`:** If `A4` collapses selectivity (`sel <= 0`) and flips `O_temp_vs_delay_PFC <= 0` similarly to Stage 0 `M2` detune, conclude that the current fixed-`f_osc` oscillator behaves as a **hard-coded clock rather than a tempo-general predictor** and prioritize an input-entrained / phase-resetting oscillator for the next stage.
