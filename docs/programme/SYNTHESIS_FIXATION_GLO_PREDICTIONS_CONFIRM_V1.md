# Synthesis: Fixation-GLO Single-Shot Prospective Prediction Confirmation (`PRED_CONF_SEEDS_8`)

- **Frozen Pre-Execution Spec:** `docs/programme/SPEC_FIXATION_GLO_BLOCK10_PREDICTIONS_PROSPECTIVE_V1.md` (sealed at `60ae8c69`)
- **Baseline SHA:** `6079d43eacdf8c1ba2196b0cc743c32d668a4d61`
- **Frozen Architecture:** `B8_A_GainMatched_DualSign` (`err_pfc_gain = 0.70`, smooth equal-`tau`-safe `C3` cascade, zero `V1` edits, zero shortcuts)
- **Immutable Receipt:** `results/fixation_boat/fixation_glo_block10_predictions_confirm_v1.json` (`tier = 2`, `wall_clock_s = 942.2 s`)
- **Confirmation Seeds (NOW PERMANENTLY RETIRED):** `PRED_CONF_SEEDS_8 = [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]` (`pred_conf_seeds_permanently_retired = True`)
- **Admissibility:** **`all_pass = True`** across all `12/12` conditions (9 Part I replication + 3 Part II strictly unseen perturbations).
- **Hard Locks Preserved:** `zero_omissions_verified = True`, `Fixation-OGLO` locked, `seed_2026_executed = False`, `conf_seeds_executed = False`, `use_is_stim_flag = False`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v_neural_arms = 0.0`.

---

## 1. Pre-Registered Verdict Summary (`5 CONFIRMED`, `1 UNCONFIRMED`, `0 FALSIFIED`)

| Endpoint | Verdict | Key Verbatim Outcome (`n = 8` independent networks) |
|---|---|---|
| **`P_A`** (SOA bandpass vs monotonic LO) | **`CONFIRMED`** | All 4 contrasts hit `p_sf = 0.00781`, `p_Holm = 0.03125`, `q_BH = 0.00846`. `Nom − FastSOA PFC GO = +1.103 Hz [0.262, 1.945]`, `Nom − SlowSOA = +2.057 Hz [1.201, 2.913]`. |
| **`P_B`** (`N_rep` turnover) | **`CONFIRMED`** | `Rep3 − Nom = +1.309 Hz [0.521, 2.097]`; `Nom − Rep6 = +1.492 Hz [0.654, 2.329]` (both `p_Holm = 0.01563`, `q_BH = 0.00846`). |
| **`P_C`** (`ITI` carryover) | **`CONFIRMED`** | `Nom − ShortITI = +0.835 Hz [0.291, 1.379]` (`p_Holm = 0.00781`, `q_BH = 0.00846`). `LongITI = +2.366 Hz` (descriptive; no equivalence claim). |
| **`P_D`** (Opposite-sign `τ_STD` inversion) | **`UNCONFIRMED`** | 3/4 contrasts confirmed (`FastSTD − Nom V1 LO = −1.576 Hz`, `SlowSTD − Nom V1 LO = +2.100 Hz`, `SlowSTD − Nom PFC GO = −2.074 Hz`, all `p_Holm = 0.03125`), while `FastSTD − Nom PFC GO = +1.013 Hz [−0.428, +2.453]`, `d_z = +0.588` reached `p_sf = p_Holm = q_BH = 0.0625` (same sign, narrowly above `0.05`). Preserved verbatim. |
| **`U_1`** (Seed-aware overlap law, Part I) | **`CONFIRMED`** | Within-seed Pearson `r = −0.877 [−0.928, −0.826]`, Spearman `ρ = −0.919 [−0.961, −0.876]`, OLS slope `−5.064 Hz/cos [−6.970, −3.159]` (all `p_sf = 0.00781`). LOCO `R² = 0.712`, `RMSE = 0.634 Hz`, worst dropped-condition mean seed `ρ = −0.893`. Pooled mean (secondary): `r = −0.947`, `ρ = −0.983`. |
| **`U_2`** (3 strictly unseen perturbations, Part II) | **`CONFIRMED`** | Directional contrasts confirmed (`MidSOA − Nom V1 LO = +0.744 Hz [0.659, 0.828]`, `Joint − Nom PFC GO = +5.145 Hz [3.882, 6.408]`, both `p_Holm = 0.01563`). **Honest OOS nonlinear residual:** linear fit `train_rmse = 0.381 Hz` vs `oos_rmse = 2.014 Hz` (seed-level mean `2.094 Hz [1.499, 2.688]`), driven by superlinear amplification of `U_Joint_Rep3_FastSTD` (`obs = +7.367 Hz` vs `pred = +4.197 Hz`, `err = +3.170 Hz`). |

---

## 2. All 12 Conditions (Verbatim Means)

| Part | Condition | `cos(h_pen, h_fin)` | `V1 LO` (Hz) | `V4 LO` (Hz) | `PFC GO` (Hz) [95% CI] | `p_sf` | `ΔP3 / ΔP4` |
|---|---|---|---|---|---|---|---|
| I | `Nominal` | `0.676` | `+1.59` | `+3.11` | `+2.22 [1.36, 3.08]` | `0.0078` | `+0.45 / +2.67` |
| I | `P_A_FastSOA` | `0.777` | `+3.54` | `+8.83` | `+1.12 [0.72, 1.52]` | `0.0078` | `−0.26 / +0.86` |
| I | `P_A_SlowSOA` | `0.921` | `+0.39` | `+0.59` | `+0.16 [0.01, 0.32]` | `0.0391` | `+0.37 / +0.54` |
| I | `P_B_Rep3` | `0.436` | `+1.57` | `+3.03` | `+3.53 [2.10, 4.96]` | `0.0078` | `−0.75 / +2.78` |
| I | `P_B_Rep6` | `0.866` | `+1.58` | `+3.09` | `+0.73 [0.42, 1.04]` | `0.0078` | `+1.18 / +1.91` |
| I | `P_C_ShortITI` | `0.712` | `+1.58` | `+3.11` | `+1.39 [0.93, 1.85]` | `0.0078` | `−0.12 / +1.26` |
| I | `P_C_LongITI` | `0.557` | `+1.59` | `+3.11` | `+2.37 [1.51, 3.22]` | `0.0078` | `+0.64 / +3.01` |
| I | `P_D_FastSTD` | `0.232` | `+0.01` | `−0.15` | `+3.23 [1.77, 4.69]` | `0.0078` | `−0.78 / +2.46` |
| I | `P_D_SlowSTD` | `0.947` | `+3.69` | `+5.28` | `+0.15 [−0.12, 0.41]` | `0.2344` | `+0.39 / +0.54` |
| II | `U_MidSOA_0p75s` | `0.609` | `+2.33` | `+5.08` | `+3.45 [2.20, 4.71]` | `0.0078` | `+0.03 / +3.49` |
| II | `U_Rep5_MidITI` | `0.850` | `+1.56` | `+2.96` | `+1.00 [0.45, 1.54]` | `0.0156` | `+0.53 / +1.53` |
| II | `U_Joint_Rep3_FastSTD` | `0.173` | `+0.38` | `+0.80` | `+7.37 [5.54, 9.19]` | `0.0078` | `−2.57 / +4.80` |

## 3. Permanent Retirement
`PRED_CONF_SEEDS_8 = [2035..2042]` are permanently retired alongside `seed 2026` and `CONF_SEEDS_8 = [2027..2034]`. Re-execution of `scripts/run_fixation_glo_block10_predictions_confirm_v1.py` is mechanically refused.
