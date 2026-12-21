# SPEC: Fixation-GLO Novel Predictive Experiments — Prospective Confirmation Protocol (v1)

- **Status:** PROPOSED — **AWAITING OWNER AUTHORIZATION (DO NOT EXECUTE)**
- **Reference Architecture (Frozen):** `B8_A_GainMatched_DualSign` (exact `FROZEN_W` / `FROZEN_R` + smooth equal-`tau`-safe 2-stage continuous-time cascade `C3` + gain-normalized dual-sign prediction error `err_pfc_gain = 0.70`; zero `V1` weight edits)
- **Parent Development Receipts:**
  - `results/fixation_boat/fixation_glo_block9_mediation_v1.json` (`DEV_SEEDS_8`)
  - `results/fixation_boat/fixation_glo_block10_predictions_v1.json` (`DEV_SEEDS_8`)
  - `results/fixation_boat/fixation_glo_block11_identifiability_v1.json` (`jaxfne==0.5.17`, JAX `float64` `jacfwd`)
- **Immutable Prior Confirmation (DO NOT MODIFY):** `results/fixation_boat/fixation_glo_prospective_confirm_v1.json`, `docs/programme/SPEC_FIXATION_GLO_PROSPECTIVE_CONFIRM_V1.md`, `scripts/run_fixation_glo_prospective_confirm_v1.py`.
- **Fresh Held-Out Prediction Confirmation Seeds (PROPOSED):** `PRED_CONF_SEEDS_8 = [2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042]`
  - Strictly disjoint from `DEV_SEEDS_8 = [2018..2025]`.
  - Strictly disjoint from permanently retired `seed 2026`.
  - Strictly disjoint from permanently retired `CONF_SEEDS_8 = [2027..2034]`.
  - **Single-shot retirement rule:** Immediately upon execution, `PRED_CONF_SEEDS_8` are permanently retired from all future blind confirmation.
- **Omission Firewall & Holds:** STRICTLY LOCKED (`zero_omissions_verified = True`; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`; `Fixation-OGLO` locked; no `origin/main` push or publication).
- **Zero Shortcuts:** `use_is_stim_flag = False`, zero trial-boundary resets, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`, paired-plasticity control.

---

## 1. Frozen Model & Condition Tiers

Zero retuning, parameter edits, seed replacement, or architecture substitution is permitted before or during confirmation. Counterbalancing follows `si % 2 == 0` (`[2035, 2037, 2039, 2041]`: `std = AAAB`, `odd = AAAA`; `[2036, 2038, 2040, 2042]`: `std = BBBA`, `odd = BBBB`).

### Tier 1 — Minimal D-Optimal 4-Condition Core Battery (`D3_Greedy_DOptimal_4Cond`)
Selected strictly by greedy D-optimality on the `jaxfne==0.5.17` `float64` `jacfwd` Fisher Information Matrix (`log det(FIM + 1e-8 I): −46.53 → +13.41 nats`, `rank: 3/6 → 5/6`, `κ: ∞ [floor-clamped 6.35×10¹³] → 4.18×10⁶`):

| Condition Name | `slot_dur_s` | `SOA` (s) | `ITI` (s) | `N_rep` | `tau_STD` (s) | Role |
|---|---|---|---|---|---|---|
| `Nominal` | `0.50` | `1.00` | `2.00` | `4` | `0.65` | Reference baseline |
| `P_A_FastSOA` | `0.25` | `0.50` | `2.00` | `4` | `0.65` | `P-A` fast-SOA arm; breaks `M1/M2/M3` degeneracy |
| `P_B_Rep3` | `0.50` | `1.00` | `2.00` | `3` | `0.65` | `P-B` short-sequence turnover arm |
| `P_D_FastSTD` | `0.50` | `1.00` | `2.00` | `4` | `0.25` | `P-D` opposite-sign `tau_STD` inversion arm |

### Tier 2 — Full 9-Condition Prediction Surface (Adds 5 Bracketing Conditions)

| Condition Name | `slot_dur_s` | `SOA` (s) | `ITI` (s) | `N_rep` | `tau_STD` (s) | Role |
|---|---|---|---|---|---|---|
| `P_A_SlowSOA` | `1.00` | `2.00` | `2.00` | `4` | `0.65` | `P-A` slow-SOA decay arm |
| `P_B_Rep6` | `0.50` | `1.00` | `2.00` | `6` | `0.65` | `P-B` long-sequence overlap arm |
| `P_C_ShortITI` | `0.50` | `1.00` | `0.50` | `4` | `0.65` | `P-C` short-ITI carryover arm |
| `P_C_LongITI` | `0.50` | `1.00` | `6.00` | `4` | `0.65` | `P-C` long-ITI decay ceiling arm |
| `P_D_SlowSTD` | `0.50` | `1.00` | `2.00` | `4` | `1.50` | `P-D` slow-STD suppression arm |

---

## 2. Primary Inferential Unit & Statistical Discipline

- **Primary inferential unit:** Independent network realization (`seed`, `n = 8`; exact two-sided sign-flip `p_sf` over all `2^8 = 256` sign assignments, minimum attainable `p_sf = 2/256 = 0.0078125`; `t`-based 95% CIs, `df = 7`; Cohen's `d_z`). Trials are never pooled across seeds.
- **Global non-equivalence rule:** Nonsignificance never establishes equivalence or zero effect. Every null or inconclusive contrast reports its point estimate, 95% CI, `d_z`, and `p_sf`.

---

## 3. Pre-Registered Primary Endpoints & Directional Falsifiers

| ID | Pre-Registered Prediction (`DEV_SEEDS_8` Anchor) | Primary Paired Contrast (`n = 8`) | Confirmation Criterion | Explicit Falsifier |
|---|---|---|---|---|
| **`P-A`** | `SOA` bandpass for `PFC GO` vs monotonic `V1 LO` decay | `P_A_FastSOA − Nominal (V1 LO)` (`+1.91 Hz`); `Nominal − P_A_SlowSOA (PFC GO)` (`+1.40 Hz`); `Nominal − P_A_FastSOA (PFC GO)` (`+0.72 Hz`, ns on dev) | `FastSOA > Nom` on `V1 LO` (`p_sf < 0.05`), `SlowSOA < Nom` on `V1 LO` (`p_sf < 0.05`), AND `Nom > SlowSOA` on `PFC GO` (`p_sf < 0.05`). Report `Nom − FastSOA` verbatim without requiring significance. | `P_A_FastSOA` exceeds `Nominal` significantly on `PFC GO` (`p_sf < 0.05`) OR `V1 LO` fails monotonic ordering `FastSOA > Nom > SlowSOA`. |
| **`P-B`** | Repetition-count turnover (`N_rep`: `3 > 4 > 6` on `PFC GO`) | `Nominal − P_B_Rep3 (PFC GO)` (`−1.21 Hz`); `Nominal − P_B_Rep6 (PFC GO)` (`+1.19 Hz`) | `Rep3 > Nom` (`p_sf < 0.05`) AND `Nom > Rep6` (`p_sf < 0.05`). | Either sign reverses significantly (`p_sf < 0.05`). |
| **`P-C`** | `ITI` carryover (`ShortITI < Nominal ≈ LongITI` on `PFC GO`) | `Nominal − P_C_ShortITI (PFC GO)` (`+0.57 Hz`); `P_C_LongITI − Nominal (PFC GO)` (`−0.01 Hz`) | `Nom > ShortITI` (`p_sf < 0.05`). Report `LongITI − Nom` descriptively with 95% CI (do **not** claim equivalence). | `ShortITI > Nom` significantly (`p_sf < 0.05`). |
| **`P-D`** | Paradoxical opposite-sign `tau_STD` inversion (`V1 LO` rises while `PFC GO` falls with slower `tau_STD`) | `FastSTD − Nom` & `SlowSTD − Nom` on BOTH `V1 LO` (`−1.56 / +2.07 Hz`) and `PFC GO` (`+1.42 / −1.50 Hz`) | `SlowSTD > Nom > FastSTD` on `V1 LO` (both `p_sf < 0.05`) AND `FastSTD > Nom > SlowSTD` on `PFC GO` (both `p_sf < 0.05`). | Same-sign perturbation of `V1 LO` and `PFC GO` under `tau_STD` scaling. |
| **`U-1`** | Unifying geometric overlap law across all 9 conditions | Spearman `ρ` and Pearson `r` between condition-mean `cos(h_pen, h_fin)` and `PFC GO` (`DEV`: `r = −0.940, ρ = −0.950`) | `ρ ≤ −0.70` and two-sided `p < 0.05` across the 9 condition means. | `ρ > −0.50` or positive slope. |

*(For Tier 1-only execution, `P-B` evaluates `Rep3 > Nom` only, `P-D` evaluates `FastSTD` vs `Nom` only, and `P-C`/`U-1` are deferred to Tier 2.)*

---

## 4. Cross-Family Model Discrimination Check (From Block 11)

Upon completing Tier 1 (`D3`) or Tier 2, compute noise-normalized RMSE fits (`OBS_SIGMA = [0.20, 0.45, 0.35, 0.25, 0.30]`) of the four rival differentiable families (`M1_STD_Cascade2`, `M2_STD_Cascade1`, `M3_SFA_Cascade2`, `M4_STD_SlotClock`) against the held-out `PRED_CONF_SEEDS_8` condition means. Confirm whether `M1_STD_Cascade2` remains strictly separable from `M4_STD_SlotClock` and whether `M1/M2/M3` remain quantitatively distinguishable (`off-diag RMSE > 0.03`). Report all parameter estimates alongside the honest Block 11 identifiability disclosure: under `D3`, only `g_err` is two-sidedly bounded (`5.07` lower, `5.86` upper) at `χ²₁,₀.₉₅ = 3.84`, `tau_STD` is lower-bounded only (`4.18` at `0.325 s`; `0.72` at `1.04 s`), and `u_STD, tau_1, r_tau, sigma` remain sloppy without dedicated internal-state probes.

---

## 5. Execution Guardrails & Owner Authorization

1. **No execution until explicit owner sign-off** naming `PRED_CONF_SEEDS_8` and the selected tier (Tier 1 or Tier 2).
2. The future runner must enforce `guard_seed` blocking `seed 2026`, `CONF_SEEDS_8`, and `DEV_SEEDS_8`, and refuse to overwrite an existing receipt.
3. Archive all outcomes verbatim, including failures, null intervals, and non-monotonic points.
4. Preserve the omission firewall, `Fixation-OGLO` hold, blank manuscript author metadata, and `origin/main` push restriction.
