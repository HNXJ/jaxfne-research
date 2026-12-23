# Fixation-OGLO — 5-Area Prospective Confirmation Spec (v2, UNSIGNED DRAFT)

**Status:** **`UNSIGNED DRAFT — PENDING EXPLICIT OWNER AUTHORIZATION (DO NOT EXECUTE)`**  
**Date:** 2026-12-23 *(updated from Stage 4 draft to Stage 5 calibrated Schmitt-IOI; Stage 4 history preserved below)*  
**Derived From:** Stage 5 sealed receipt [`results/fixation_oglo/fixation_oglo_5area_stage5_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage5_v1.json) (`OPT_B_ONTH080_REFR055_FF2P35`, [`SYNTHESIS_FIXATION_OGLO_5AREA_STAGE5_V1.md`](SYNTHESIS_FIXATION_OGLO_5AREA_STAGE5_V1.md), independent critic `cb6365bf`: `QUALIFIED_WITH_MINOR_EDITS`)  
**Superseded Stage 4 History:** `OPT_B_STRICT_SCHMITT_ONLY` (`ON_TH = 0.16`, fixed `refr_s = 0.35 s`, `FEF → PFC = 2.50`, [`SYNTHESIS_FIXATION_OGLO_5AREA_STAGE4_V1.md`](SYNTHESIS_FIXATION_OGLO_5AREA_STAGE4_V1.md)) exhibited `-9.5% / -15.4% / -17.8%` `T_hat` downward bias from `21.9% / 33.6% / 41.9%` short-IOI contamination and `A2 p4 PFC E = 19.81 Hz` (`0.19 Hz` headroom). Stage 5 reduced bias to `-0.090% / -0.067% / -0.047%` and short-IOI to `0.042% / 0.083% / 0.083%`.  
**Held Confirmation Seeds (LOCKED):** `OGLO5_CONF_SEEDS_8 = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]`  
**Strict Firewall:** `empirical_omission_data_accessed = false` · `seed_2026_executed = false` · `seed_1377_executed = false`

---

## 1. Frozen Model & Zero-Tuning Rule

Upon owner authorization, execute **once** with **zero parameter changes** relative to Stage 5:
- Architecture: 5-area laminar spiking hierarchy (`V1 → V4 → TEO → FEF → PFC`, **`FEF → PFC = 2.35`** across all 4 arms), **phenomenological causal** calibrated strict-reset Schmitt-IOI oscillator (`strict_on_dur_reset = true`, **`ON_TH = 0.80`**, `OFF_TH = 0.04`, sustain `0.040 s`, **`refr_eff = max(0.35, 0.55 * t_hat)`**, `eta_T = 0.35`, `T_init = 0.70 s`).
- Controls: `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, `symmetric_iti_decay = true`, `continuous_amp_env_iti_decay = true`.
- Execution authority: pinned `jaxfne==0.5.17` (no unreleased `dev` substitution).

---

## 2. Four Frozen Arms

| Arm | `adaptive_ioi` | `FEF → PFC` | True SOA (ms) | Role |
| --- | --- | ---: | ---: | --- |
| `A5_C1_Fixed1Hz_SOA1200` | `False` (fixed `1.00 Hz`) | `2.35` | `1200` | Matched negative clock control |
| `A5_C2_CalSchmitt_SOA1000` | `True` | `2.35` | `1000` | Standard-tempo confirmation |
| `A5_C3_CalSchmitt_SOA1200` | `True` | `2.35` | `1200` | Primary head-to-head vs `C1` |
| `A5_C4_CalSchmitt_SOA1500` | `True` | `2.35` | `1500` | Slow-tempo boundary confirmation |

---

## 3. Primary Confirmatory Family (`m = 4 <= 6`, Exact Holm Floor `4/128 = 0.03125 < 0.05`)

All tests are two-sided exact paired sign-flip permutations across `n = 8` confirmation seeds with Holm–Bonferroni correction over the fixed `m = 4` family (report parametric `paired_t_p` and 95% CI alongside verbatim):

1. `c3_minus_c1_selectivity` (`gate_selectivity_omit_minus_delay`, direction `> 0`)
2. `c3_minus_c1_O_temp_delay_PFC` (`Hz`, direction `> 0`)
3. `c3_minus_c1_O_ident_pooled_PFC` (`Hz`, direction `> 0`; *borderline parametric `paired_t_p = 0.05001` in Stage 5 dev*)
4. `c3_minus_c1_O_temp_delay_FEF` (`Hz`, direction `> 0`)

**Admissibility rule (noncompensatory):** Each arm must pass `admissibility.all_pass == true` including mean `p4 PFC E <= 20.0 Hz`. **Pre-registered risk:** `A5_S5_A2` hit `19.119 Hz` in Stage 5 dev (`a2_p4_pfc_e_lt_19_0_hz = False`, `0.881 Hz` headroom below `20.0 Hz`, Stage 4 per-seed `SD = 2.36 Hz`). A ceiling failure on `C2` is recorded verbatim as an admissibility failure — no post-outcome retuning or seed replacement.

**Required secondary diagnostics (unadjusted, non-confirmatory):**
- **Per-seed min/mean/max `p4 PFC E`** (to expose individual-seed excursions above `20 Hz`).
- **`O_ident_by_pos_hz` (`p2 / p3 / p4`)** alongside pooled `O_ident` (to preserve the adaptation-driven negative `p3` effect verbatim: Stage 5 `A3 = +1.553 / -0.429 / +0.364 Hz`).
- Per-arm `T_hat` mean/SD relative bias vs true SOA (`1.00 / 1.20 / 1.50 s`), `short_ioi_frac_lt_85pct_soa`, `fx_mean_gate_neg`, `O_temp_vs_fx_hz`, and `A4` (`1500 ms`) slow-tempo attenuation.

---

## 4. Stopping Rule & Immutable Receipt

- Run **once** on `OGLO5_CONF_SEEDS_8 = [4027..4034]`. Retire all 8 seeds permanently upon completion.
- Write immutable receipt to `results/fixation_oglo/fixation_oglo_5area_prospective_confirm_v1.json` recording `spec_sha`, `code_sha`, `jaxfne_version`, `empirical_omission_data_accessed = false`, all per-seed arrays, per-seed `p4 PFC E` min/max, `O_ident_by_pos`, and exact Holm-adjusted `p`-values.
- **No automatic empirical unblinding** (`nwb-omission` remains owner-locked regardless of outcome).

---

## 5. Owner Decision Needed Before Execution

1. Execute this Stage 5 (`FEF → PFC = 2.35`, `ON_TH = 0.80`, `refr_eff = max(0.35, 0.55 * t_hat)`) `m = 4` spec on `OGLO5_CONF_SEEDS_8 = [4027..4034]` as-is (**recommended** if accepting `0.881 Hz` `A2` headroom with per-seed max reported), **OR**
2. Authorize one brief pre-confirm dev trim (`FEF → PFC: 2.35 → 2.20`) on `OGLO5_DEV_SEEDS_8` to push `A2 p4 PFC E` comfortably below `18.5 Hz` before locking confirmation.
