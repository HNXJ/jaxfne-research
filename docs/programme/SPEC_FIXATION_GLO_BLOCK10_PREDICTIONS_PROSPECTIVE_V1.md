# SPEC: Fixation-GLO Predictive Confirmation & Unseen-Perturbation Generalization Protocol (v1)

- **Status:** PROPOSED — **AWAITING OWNER AUTHORIZATION (DO NOT EXECUTE)**
- **Baseline SHA (Frozen):** `6079d43eacdf8c1ba2196b0cc743c32d668a4d61` (`HNXJ/jaxfne-research@dev`)
- **Reference Architecture (Frozen):** `B8_A_GainMatched_DualSign` (`FROZEN_W` / `FROZEN_R` + smooth equal-`tau`-safe 2-stage continuous-time cascade `C3` + gain-normalized dual-sign prediction error `err_pfc_gain = 0.70`; zero `V1` weight edits)
- **Fail-Closed Single-Shot Runner:** `scripts/run_fixation_glo_block10_predictions_confirm_v1.py` (refuses execution without `--owner-authorized-single-shot`, refuses overwriting existing receipt, blocks `{2026} | DEV_SEEDS_8 | CONF_SEEDS_8`)
- **Parent Developmental Receipts (Read-Only):**
  - `results/fixation_boat/fixation_glo_block9_mediation_v1.json` (`DEV_SEEDS_8`)
  - `results/fixation_boat/fixation_glo_block10_predictions_v1.json` (`DEV_SEEDS_8`)
  - `results/fixation_boat/fixation_glo_block10_seedaware_qual_v1.json` (`DEV_SEEDS_8` seed-aware `U-1`, LOCO, Holm/BH, admissibility)
  - `results/fixation_boat/fixation_glo_block11_identifiability_v1.json` (`jaxfne==0.5.17`, JAX `float64` `jacfwd`)
- **Immutable Prior Confirmation (DO NOT MODIFY):** `results/fixation_boat/fixation_glo_prospective_confirm_v1.json`, `docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md`, `scripts/run_fixation_glo_prospective_confirm_v1.py`.
- **Fresh Held-Out Confirmation Seeds (PROPOSED):** `PRED_CONF_SEEDS_8 = [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]`
  - Strictly disjoint from `DEV_SEEDS_8 = [2018..2025]`, permanently retired `seed 2026`, and permanently retired `CONF_SEEDS_8 = [2027..2034]`.
  - **Single-shot retirement rule:** Upon execution, `PRED_CONF_SEEDS_8` are permanently retired (`pred_conf_seeds_permanently_retired = True`).
- **Omission Firewall & Holds:** STRICTLY LOCKED (`zero_omissions_verified = True`; `Fixation-OGLO` locked; no `origin/main` push or publication).
- **Zero Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control.

---

## 1. Exact Frozen Estimator, Sequence Generation & Condition Tiers

- **Simulation parameters:** `dt_ms = 2.0`, `N_HAB = 120`, `N_MAIN = 100` (`lo_prob = 0.80`), `N_CTRL = 80` (`50/50`), `SOA = 2 * slot_dur_s`, `t_skip = min(30, max(5, t_p // 8))`, exact `C3` cascade (`tau1 ∈ [1.2, 1.8] s`, `tau2 = 1.2 * tau1`, `alpha = 0.85`, `beta = 0.65`, `sigma = 0.045`, `gate = 0.04`), `W_pred` error-driven delta rule with activity-gated decay (`η = 0.30, γ = 0.01, W_max = 2.5`).
- **`tau_std_s` scope:** Scales **both** presynaptic input depression `x_std` and `V1 M → S` depression `x_ms` identically.
- **Exact firing-rate estimator:** Raw slot-mean excitatory firing rate (`area="V1"/"PFC", group="E"`, `mean(sp_t, axis=0) * 500.0` Hz; no `moving_mean_last(..., 5)` smoothing, no `t_skip` exclusion on rate means), double contrast `(P_N − P_{N-1})_main − (P_N − P_{N-1})_ctrl`.
- **Sequence generator:** `jomission.fixation_boat.glo_prediction_battery::generate_stratified_nrep_seqs` — exact stratified counts (`80 LO / 20 GO` in `main`, `40 / 40` in `ctrl`), counterbalanced by `si % 2 == 0` (`[2035, 2037, 2039, 2041]`: `std = AAAB`, `odd = AAAA`; `[2036, 2038, 2040, 2042]`: `std = BBBA`, `odd = BBBB`).

### Part I — Fresh-Network Replication (9 Block 10B Conditions)
Replicates the 9 perturbations previously evaluated on `DEV_SEEDS_8`. **Tier 1** runs only the locally D-optimal 4-condition subset **`D3_SUBSET_NAMES = (Nominal, P_A_FastSOA, P_B_Rep3, P_D_FastSTD)`**; **Tier 2** runs all 9 replication conditions plus Part II.

| Condition Name | `slot_dur_s` | `SOA` (s) | `ITI` (s) | `N_rep` | `tau_STD` (s) | Tier |
|---|---|---|---|---|---|---|
| `Nominal` | `0.50` | `1.00` | `2.00` | `4` | `0.65` | 1 & 2 |
| `P_A_FastSOA` | `0.25` | `0.50` | `2.00` | `4` | `0.65` | 1 & 2 |
| `P_B_Rep3` | `0.50` | `1.00` | `2.00` | `3` | `0.65` | 1 & 2 |
| `P_D_FastSTD` | `0.50` | `1.00` | `2.00` | `4` | `0.25` | 1 & 2 |
| `P_A_SlowSOA` | `1.00` | `2.00` | `2.00` | `4` | `0.65` | 2 only |
| `P_B_Rep6` | `0.50` | `1.00` | `2.00` | `6` | `0.65` | 2 only |
| `P_C_ShortITI` | `0.50` | `1.00` | `0.50` | `4` | `0.65` | 2 only |
| `P_C_LongITI` | `0.50` | `1.00` | `6.00` | `4` | `0.65` | 2 only |
| `P_D_SlowSTD` | `0.50` | `1.00` | `2.00` | `4` | `1.50` | 2 only |

### Part II — Generalization to 3 Strictly Unseen Perturbations (Tier 2 Only)
These 3 conditions have **never** been simulated on `DEV_SEEDS_8`, `seed 2026`, or `CONF_SEEDS_8`. They test true out-of-condition **generalization**, distinct from Part I fresh-network replication.

| Condition Name | `slot_dur_s` | `SOA` (s) | `ITI` (s) | `N_rep` | `tau_STD` (s) | Test Purpose |
|---|---|---|---|---|---|---|
| `U_MidSOA_0p75s` | `0.375` | `0.75` | `2.00` | `4` | `0.65` | Interpolated `SOA` test (`V1 LO > Nom`) |
| `U_Rep5_MidITI` | `0.50` | `1.00` | `1.00` | `5` | `0.65` | Joint unseen `N_rep × ITI` interpolation |
| `U_Joint_Rep3_FastSTD` | `0.50` | `1.00` | `2.00` | `3` | `0.35` | Joint unseen amplification (`PFC GO > Nom`) |

---

## 2. Independent Network-Level Inference & Multiplicity Treatment

- **Primary inferential unit:** Independent network realization (`seed`, `n = 8`). Exact two-sided sign-flip `p_sf` over all `2^8 = 256` sign assignments (`p_sf_min = 2/256 = 0.0078125`), `t`-based 95% CIs (`df = 7`), Cohen's `d_z`.
- **Why global Bonferroni/Holm is NOT used on exact `p_sf`:** Across `m = 13` primary contrasts (11 replication + 2 unseen), global Bonferroni (`α/13 = 0.00385`) and ranks 1–6 of global Holm are **algebraically unattainable** at `n = 8` (`p_sf_min = 0.0078125`).
- **Pre-registered multiplicity control (`apply_family_and_global_multiplicity`):**
  1. **Primary:** **Within-family Holm–Bonferroni** on exact `p_sf` (`α_FWER = 0.05` per family: `P_A` `m=4`, `P_B` `m=2`, `P_C` `m=1`, `P_D` `m=4`, `P_UNSEEN` `m=2`). Smallest step threshold is `0.05/4 = 0.0125 > 0.0078125` — **mathematically attainable in every family.**
  2. **Secondary (reported verbatim):** Global **Benjamini–Hochberg FDR** (`q_BH`) on exact `p_sf` across all primary contrasts, plus within-family Holm on parametric `paired_t_p`.
- **Global non-equivalence rule:** Nonsignificance never establishes equivalence or zero effect. Every null or inconclusive contrast reports point estimate, 95% CI, `d_z`, `p_sf`, `p_Holm`, and `q_BH`.

---

## 3. Physiological Admissibility Gate (Per Condition)

Checked automatically in `check_perturbation_admissibility`:
- **`Nominal`:** `finite_all_seeds`, `V1/V4/PFC E` rates in `[2.0, 20.0] Hz`, `|V1 GO| / |PFC GO| < 0.15`, `PFC allE ΔP4 > ΔP3`, `PFC allE ΔP4 > 0.0`, `PFC_tgt ΔP4 < 30.0 Hz`.
- **All perturbation conditions (8 replication + 3 unseen):** `finite_all_seeds`, `V1/V4/PFC E` rates in `[1.0, 25.0] Hz`.
- *(Developmental baseline verified on `DEV_SEEDS_8`: `all_pass = True` across all 9 replication conditions.)*

---

## 4. Pre-Registered Primary Endpoints, `U-1` (Seed-Aware), & `U-2` (OOS Generalization)

| Family | Contrast(s) (Paired, `n = 8`; `DEV_SEEDS_8` `p_Holm`) | Confirmation Criterion (`p_Holm < 0.05`) | Explicit Falsifier (`p_Holm < 0.05`) |
|---|---|---|---|
| **`P_A`** | `FastSOA − Nom (V1 LO)` (`0.0313`), `SlowSOA − Nom (V1 LO)` (`0.0313`), `Nom − SlowSOA (PFC GO)` (`0.0313`), `Nom − FastSOA (PFC GO)` (`0.4375`, desc.) | `FastSOA > Nom` & `SlowSOA < Nom` on `V1 LO`, AND `Nom > SlowSOA` on `PFC GO` | Reverse sign on `V1 LO` or `FastSOA > Nom` on `PFC GO` |
| **`P_B`** | `Rep3 − Nom (PFC GO)` (`0.0234`), `Nom − Rep6 (PFC GO)` (`0.0156`) | `Rep3 > Nom` AND `Nom > Rep6` | Either sign reverses significantly |
| **`P_C`** | `Nom − ShortITI (PFC GO)` (`0.0078`) | `Nom > ShortITI` (`LongITI − Nom` descriptive only; no equivalence claim) | `ShortITI > Nom` significantly |
| **`P_D`** | `FastSTD − Nom` & `SlowSTD − Nom` on `V1 LO` (`0.0313 / 0.0313`) and `PFC GO` (`0.0469 / 0.0313`) | `SlowSTD > Nom > FastSTD` on `V1 LO` AND `FastSTD > Nom > SlowSTD` on `PFC GO` | Same-sign shift of `V1 LO` and `PFC GO` |
| **`U_1`** *(Seed-Aware)* | Within-seed `ρ_s`, `r_s`, and OLS slope `β_s` of `PFC GO_s ~ cos(h_pen, h_fin)_s` across the 9 Part I conditions (`DEV_SEEDS_8`: `r̄ = −0.862`, `ρ̄ = −0.773`, `β̄ = −3.51 Hz/cos`, all `p_sf = 0.00781`; LOCO `R² = 0.672`, `RMSE = 0.491 Hz`) | `ρ̄ ≤ −0.60` AND seed-level `p_sf < 0.05` (pooled condition-mean `ρ` reported strictly as secondary) | `ρ̄ ≥ −0.20` |
| **`U_2`** *(Unseen OOS)* | Fit `PFC GO ~ cos` strictly on Part I (9 conditions); predict Part II (3 unseen conditions) + directional contrasts `MidSOA − Nom (V1 LO)` & `Joint − Nom (PFC GO)` | `MidSOA > Nom (V1 LO)` AND `Joint > Nom (PFC GO)` (`p_Holm < 0.05`); report `RMSE_OOS` vs `RMSE_train` verbatim | Either directional contrast reverses significantly |

**Tier-1-only aggregation rule (`overall_tier1_pass`):** `True` iff `P_A` (`FastSOA > Nom` on `V1 LO`), `P_B` (`Rep3 > Nom` on `PFC GO`), and `P_D` (`FastSTD < Nom` on `V1 LO` AND `FastSTD > Nom` on `PFC GO`) all reach `CONFIRMED` (`p_Holm < 0.05`) with zero `FALSIFIED` contrasts. `P_C`, `U_1`, and `U_2` are marked `DEFERRED_TO_TIER_2`.

---

## 5. Local D-Optimality Scope & Preserved Unidentifiability (From Block 11)

`D3 = (Nominal, P_A_FastSOA, P_B_Rep3, P_D_FastSTD)` is **locally information-optimal within the evaluated 9-condition design space** (greedy sequential D-optimality on the local `FIM = J^T Σ⁻¹ J` at `θ_true` using `jaxfne==0.5.17` `float64` `jacfwd`, regularized at `ε = 10⁻⁸`: `log det(FIM + εI): −46.53 → +13.41 nats`, `rank: 3/6 → 5/6`, `κ: ∞ [floor-clamped 6.35×10¹³] → 4.18×10⁶`). It does **not** claim global optimality over arbitrary continuous experimental designs. Under `D3`, **preserve all unidentifiable parameter directions**: only `g_err` is two-sidedly bounded (`5.07 / 5.86` at `χ²₁,₀.₉₅ = 3.84`), `tau_STD` is lower-bounded only (`4.18` at `0.325 s`; `0.72` at `1.04 s`), and `u_STD, tau_1, r_tau, sigma` remain sloppy without direct internal-state probes.

---

## 6. Authorization & Single-Shot Execution Command

Requires explicit owner authorization naming `PRED_CONF_SEEDS_8 = [2035..2042]` and the selected tier (`--tier 2` recommended to test both Part I replication and Part II unseen-perturbation generalization):

```bash
/home/hamm/.venvs/py315/bin/python /home/hamm/.claude/bin/suite_lock.py \
  --label fixation-glo-pred-confirm-v1 --ram-gb 8 --cpus 2 --vram-gb 4 -- \
  /home/hamm/.venvs/jomission0517gpu/bin/python -u \
  scripts/run_fixation_glo_block10_predictions_confirm_v1.py \
  --owner-authorized-single-shot --tier 2
```
