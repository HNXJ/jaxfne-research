# Fixation-OGLO — 5-Area Prospective Confirmation Spec (v1, UNSIGNED DRAFT)

**Status:** **`UNSIGNED DRAFT — PENDING EXPLICIT OWNER AUTHORIZATION (DO NOT EXECUTE)`**  
**Date:** 2026-12-23  
**Derived From:** Stage 4 sealed receipt [`results/fixation_oglo/fixation_oglo_5area_stage4_v1.json`](../../results/fixation_oglo/fixation_oglo_5area_stage4_v1.json) (`OPT_B_STRICT_SCHMITT_ONLY`, [`SYNTHESIS_FIXATION_OGLO_5AREA_STAGE4_V1.md`](SYNTHESIS_FIXATION_OGLO_5AREA_STAGE4_V1.md))  
**Held Confirmation Seeds (LOCKED):** `OGLO5_CONF_SEEDS_8 = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]`  
**Strict Firewall:** `empirical_omission_data_accessed = false` · `seed_2026_executed = false` · `seed_1377_executed = false`

---

## 1. Frozen Model & Zero-Tuning Rule

Upon owner authorization, execute **once** with **zero parameter changes** relative to Stage 4:
- Architecture: 5-area laminar spiking hierarchy (`V1 → V4 → TEO → FEF → PFC`, `FEF → PFC = 2.5`), strict-reset Schmitt-IOI oscillator (`strict_on_dur_reset = true`, `ON_TH = 0.16`, `OFF_TH = 0.04`, sustain `0.040 s`, refractory `0.35 s`, `eta_T = 0.35`, `T_init = 0.70 s`).
- Controls: `use_is_stim_flag = false`, `v4_direct_bypass = false`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, `symmetric_iti_decay = true`, `continuous_amp_env_iti_decay = true`.
- Execution authority: pinned `jaxfne==0.5.17` (no unreleased `dev` substitution).

---

## 2. Four Frozen Arms

| Arm | `strict_on_dur_reset` | True SOA (ms) | Role |
| --- | --- | ---: | --- |
| `A5_C1_Fixed1Hz_SOA1200` | `False` (fixed `1.00 Hz`) | 1200 | Negative clock control |
| `A5_C2_StrictSchmitt_SOA1000` | `True` | 1000 | Standard-tempo confirmation |
| `A5_C3_StrictSchmitt_SOA1200` | `True` | 1200 | Primary head-to-head vs `C1` |
| `A5_C4_StrictSchmitt_SOA1500` | `True` | 1500 | Slow-tempo boundary confirmation |

---

## 3. Primary Confirmatory Family (`m = 4 <= 6`, Exact Holm Floor `4/128 = 0.03125 < 0.05`)

All tests are two-sided exact paired sign-flip permutations across `n = 8` confirmation seeds with Holm–Bonferroni correction over the fixed `m = 4` family:

1. `c3_minus_c1_selectivity` (`gate_selectivity_omit_minus_delay`, direction `> 0`)
2. `c3_minus_c1_O_temp_delay_PFC` (`Hz`, direction `> 0`)
3. `c3_minus_c1_O_ident_pooled_PFC` (`Hz`, direction `> 0`; *null in Stage 4 dev `p_Holm = 0.17969` — explicitly tested, no post-hoc dropping*)
4. `c3_minus_c1_O_temp_delay_FEF` (`Hz`, direction `> 0`)

**Admissibility rule (noncompensatory):** Each arm must pass `admissibility.all_pass == true` including `p4 PFC E <= 20.0 Hz`. **Pre-registered risk:** `A5_S4_A2` hit `19.81 Hz` in Stage 4 dev (`0.19 Hz` headroom below `20.0 Hz`). A ceiling failure on `C2` is recorded verbatim as an admissibility failure — no post-outcome retuning or seed replacement.

**Secondary diagnostics (unadjusted, non-confirmatory):** Per-arm `T_hat` mean/SD bias vs true SOA (`1.00 / 1.20 / 1.50 s`), `fx_mean_gate_neg`, `O_temp_vs_fx_hz`, and `p3` identity omission sign.

---

## 4. Stopping Rule & Immutable Receipt

- Run **once** on `OGLO5_CONF_SEEDS_8 = [4027..4034]`. Retire all 8 seeds permanently upon completion.
- Write immutable receipt to `results/fixation_oglo/fixation_oglo_5area_prospective_confirm_v1.json` recording `spec_sha`, `code_sha`, `jaxfne_version`, `empirical_omission_data_accessed = false`, all per-seed arrays, and exact Holm-adjusted `p`-values.
- **No automatic empirical unblinding** (`nwb-omission` remains owner-locked regardless of outcome).

---

## 5. Owner Decision Needed Before Execution

1. Confirm whether to execute this exact `m = 4` spec on `OGLO5_CONF_SEEDS_8 = [4027..4034]` as-is (**recommended** if prioritizing clean Stage 4 replication), **OR**
2. Defer confirmation until a separate Stage 5 dev investigation characterizes the residual `9.5%–17.8%` `T_hat` downward bias and raises `A2` headroom below `19.0 Hz`.
