# Fixation-OGLO Stage 1 Pre-Execution Specification — Convex Omission PE, ITI Quenching & Causal Ablation (v1)

**Status:** `SEALED_BEFORE_EXECUTION` (zero empirical omission data accessed; zero Stage 1 spiking simulations run prior to commit).
**Date:** 2026-12-21
**Repository:** `HNXJ/jaxfne-research` (`dev`)
**Baseline Stage 0 Commit:** `e385ab34` (`results/fixation_oglo/fixation_oglo_stage0_blind_screen_v1.json`, `QUALIFIED_WITH_MINOR_EDITS` by independent critic `fa23300f`).
**Frozen Reference Lineage:** `Fixation-GLO` `B8_A_GainMatched_DualSign` frozen at `2f8b1ac9de9f954bf71c7b5ac09b240b9e31aee6` (read-only; never modified).

---

## 1. Strict Blind Omission Firewall & Boundaries

- `empirical_omission_data_accessed = false`. Zero files under `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new` are accessed during Stage 1.
- **Disjoint Seed Namespace:** `OGLO_DEV_SEEDS_8 = [3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]` ONLY.
  - `OGLO_CONF_SEEDS_8 = [3027..3034]` remains **RESERVED** (never executed without separate explicit owner authorization).
  - Fixation-GLO locked/retired seeds `[2018..2025]`, `2026`, `[2027..2034]`, `[2035..2042]` are strictly forbidden.
- **Immutable prior records:** `results/fixation_oglo/fixation_oglo_stage0_blind_screen_v1.json` and `jomission/fixation_oglo/oglo_mechanisms.py` are untouched so Stage 0 remains bit-for-bit reproducible.
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, zero trial-boundary resets.

---

## 2. Analytical Basis (Derived from Stage 0 + Critic `fa23300f`)

### Theorem OGLO-1 (Linear-L1 Identity-Blindness & Convex Sufficiency)
On an omitted slot ($\mathbf{r}_{\mathrm{obs}} = \mathbf{0}$), linear $L_1$ negative prediction error
$$
E_{L_1}(\hat{\mathbf{p}}) = \sum_{c \in \{A, B\}} \max(0, \hat{p}_c)
$$
assigns identical total drive $\bar{r}$ to a deterministic prediction $(\bar{r}, 0)$ and a uniform random prediction $(\bar{r}/2, \bar{r}/2)$. Under V1 short-term depression (STD) on repetitive predictable trials ($\bar{r}_{\mathrm{main}} < \bar{r}_{\mathrm{ctrl}}$), linear $L_1$ yields strictly negative $O_{\mathrm{ident}} = \mathrm{main} - \mathrm{ctrl}$ (accounting for Stage 0 `M1 = -0.392 Hz`, `M2 = -0.257 Hz`, both $p_{\mathrm{sf}} = 0.0156$).

For any strictly convex per-channel nonlinearity $\phi$ with $\phi(0) = 0$ — tested here via:
- **Smooth quadratic:** $\phi_{\mathrm{quad}}(e) = g_q \, e^2$ ($g_q = 2.0$), where $(\bar{r})^2 > 2(\bar{r}/2)^2 = \bar{r}^2/2$ (2× selectivity gain at matched drive),
- **Biophysical firing threshold:** $\phi_{\mathrm{th}}(e) = g_{\mathrm{th}} \max(0, e - \theta_{\mathrm{neg}})$ ($g_{\mathrm{th}} = 2.0, \theta_{\mathrm{neg}} = 0.25$), where a half-split uniform prediction falls at or below threshold while a concentrated deterministic prediction clears threshold,

Jensen's inequality / Schur-convexity breaks $L_1$ identity-blindness and yields $O_{\mathrm{ident}} > 0$ **without** any oracle block label or trial-type flag.

### Discovery OGLO-2 (Post-ITI `fx` Gating Carryover)
In Stage 0, `M2_EntrainedOsc_Gate` ($\tau_{\mathrm{osc}} = 1.6\text{ s}$, $A_{\mathrm{th}} = 0.05$) decayed only to $e^{-2.0/1.6} = 0.287 > 0.05$ across `iti_s = 2.0 s` ($= 2 \times \mathrm{SOA}$, landing in-phase at `fx`), driving negative `delay - fx = -1.99 Hz` and negative `O_temp_vs_fx = -0.55 Hz`.
Reducing $\tau_{\mathrm{osc}}$ to $0.85\text{ s}$ and raising $A_{\mathrm{th}}$ to $0.12$ preserves single-SOA bridging ($e^{-1.0/0.85} = 0.308$) while quenching across `d4 + iti = 2.5 s` ($e^{-2.5/0.85} = 0.053 < 0.12$) with **zero** trial-boundary resets.

---

## 3. Critic `fa23300f` Remediations Included in Stage 1

1. **Full 9-slot diagnostics:** Record mean `gate_neg`, `err_neg`, and `PFC E` firing rate across all 9 slots `(fx, p1, d1, p2, d2, p3, d3, p4, d4)` on intact trials, plus explicit `fx_mean_gate_neg` and `fx_mean_err_neg`.
2. **Continuous `prev_ev` ITI decay:** Replace Stage 0's `prev_ev_i * 0.0` boundary zeroing with exact exponential decay `prev_ev_n = prev_ev_i * exp(-iti_s / 0.040)` matching `r_v4_ab`'s 40 ms filter time constant.
3. **Inherited `B8_A` convention (explicitly documented):** `r_v4_ab` and membrane/synaptic states (`v, r, ga, gpv, gsst, gn`) carry over directly from end-of-`d4` to `fx` without explicit `iti_s` decay, preserving exact compatibility with frozen `Fixation-GLO` `B8_A`.

---

## 4. Six-Arm Stage 1 Matrix (`OGLO_DEV_SEEDS_8`, `120/120/120/120`, `500 ms` slot / `500 ms` delay, `iti = 2.0 s`)

All arms share frozen `B8_A` weights, conductances, `C3` cascade constants, and `err_pfc_gain = 0.70`. `pred_sum_th = 0.05`, `cos_th = 0.35`, `drive_gain = 1.0`, `neg_gain = 1.0` are fixed across all arms (no tuning on `OGLO_DEV_SEEDS_8`).

| Arm ID | Gate Mechanism | `omega` | `tau_osc` (s) | `amp_th` | `err_neg` Nonlinearity | Role |
|---|---|---|---|---|---|---|
| `S1_M2_Base_Linear` | Entrained 2D oscillator | `2π / 1.0` | `1.60` | `0.05` | `linear`: `max(0, p - r)` | Stage 0 reference anchor (+9-slot logging, continuous `prev_ev`) |
| `S1_M2_Quench_Linear` | Entrained 2D oscillator | `2π / 1.0` | `0.85` | `0.12` | `linear`: `max(0, p - r)` | Isolates ITI quenching (Discovery OGLO-2) |
| `S1_M2_Quench_Quad` | Entrained 2D oscillator | `2π / 1.0` | `0.85` | `0.12` | `quad`: `2.0 * max(0, p - r)^2` | Tests Theorem OGLO-1 smooth convexity |
| `S1_M2_Quench_Thresh` | Entrained 2D oscillator | `2π / 1.0` | `0.85` | `0.12` | `thresh`: `2.0 * max(0, p - r - 0.25)` | Tests Theorem OGLO-1 biophysical firing threshold |
| `S1_M2_Detune_Ablation` | Entrained 2D oscillator | `2π / 0.667` | `0.85` | `0.12` | `quad`: `2.0 * max(0, p - r)^2` | Causal 1.5× frequency-detuning ablation on `S1_M2_Quench_Quad` |
| `S1_M3_Cascade_Quad` | `(z1, z2)` ratio (`z2>0.08, z1<0.70*z2`) | — | — | — | `quad`: `2.0 * max(0, p - r)^2` | Oscillatory vs non-oscillatory comparison at matched convex PE |

---

## 5. Pre-Registered Stage 1 Paired Contrasts (`n = 8` seeds, exact two-sided `p_sf`)

1. **Quenching (`S1_M2_Quench_Linear − S1_M2_Base_Linear`):**
   - `fx_mean_gate_neg` (expected decrease)
   - `O_temp_vs_fx_PFC` (expected increase)
2. **Convexity — Theorem OGLO-1:**
   - `S1_M2_Quench_Quad − S1_M2_Quench_Linear` on `O_ident_PFC` (expected strictly positive shift and `O_ident_PFC > 0`)
   - `S1_M2_Quench_Thresh − S1_M2_Quench_Linear` on `O_ident_PFC` (expected strictly positive shift and `O_ident_PFC > 0`)
3. **Causal Frequency Entrainment (`S1_M2_Quench_Quad − S1_M2_Detune_Ablation`):**
   - `gate_selectivity_omit_minus_delay` (expected positive)
   - `O_temp_vs_delay_PFC` (expected positive)
4. **Mechanism Comparison (`S1_M2_Quench_Quad − S1_M3_Cascade_Quad`):**
   - `fx_mean_gate_neg`, `delay_mean_gate_neg`, `O_temp_vs_fx_PFC`, `O_temp_vs_delay_PFC`, `O_ident_PFC`

---

## 6. Admissibility & Preservation

- All 6 arms must pass `finite_all_seeds`, `rates_E_in_2_20_hz`, and `PFC_tgt_dP4_intact_lt_30_hz`, and preserve intact `LO_V1`.
- All results — including any negative, null, or ablation outcomes — are preserved verbatim in `results/fixation_oglo/fixation_oglo_stage1_blind_screen_v1.json`.
