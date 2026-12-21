# Fixation-OGLO Stage 2 Pre-Execution Specification — Symmetric ITI Decay, Smooth Onset & `p3`/`p4` Identity-Selectivity Diagnosis (v1)

**Status:** `SEALED_BEFORE_EXECUTION` (zero empirical omission data accessed; zero Stage 2 spiking simulations run prior to commit).
**Date:** 2026-12-21
**Repository:** `HNXJ/jaxfne-research` (`dev`)
**Baseline Commits:** Stage 0 `e385ab34` · Stage 1 `94ec3342` (`QUALIFIED_WITH_MINOR_EDITS` by critic `5269a72a`).
**Frozen Reference Lineage:** `Fixation-GLO` `B8_A_GainMatched_DualSign` frozen at `2f8b1ac9de9f954bf71c7b5ac09b240b9e31aee6` (read-only; never modified).

---

## 1. Strict Blind Omission Firewall & Boundaries

- `empirical_omission_data_accessed = false`. Zero files under `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new` are accessed during Stage 2.
- **Disjoint Seed Namespace:** `OGLO_DEV_SEEDS_8 = [3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]` ONLY.
  - `OGLO_CONF_SEEDS_8 = [3027..3034]` remains **RESERVED** (requires separate explicit owner authorization).
  - Fixation-GLO locked/retired seeds `[2018..2025]`, `2026`, `[2027..2034]`, `[2035..2042]` are strictly forbidden.
- **Immutable prior records:** `oglo_mechanisms.py`, `oglo_stage1.py`, `fixation_oglo_stage0_blind_screen_v1.json`, and `fixation_oglo_stage1_blind_screen_v1.json` are untouched.
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, zero trial-boundary resets.

---

## 2. Diagnostic Targets (From Stage 1 Critic `5269a72a`)

1. **Symmetric ITI decay (eliminating the `t=0` `fx` step-kick):**
   - Stage 1 decayed `prev_ev` by `exp(-iti_s / 0.040)` (`~1.9e-22`) while leaving `r_v4_ab` (`st[26]`) un-decayed from `d4`, injecting an in-phase step kick at `t=0` of `fx` (`fx_mean_gate_neg = 0.629` vs analytical `0.000`).
   - Stage 2 applies symmetric exponential ITI decay to both `r_v4_ab` and `prev_ev`:
     `r_v4_ab_n = r_v4_ab * exp(-iti_s / 0.040)`, `prev_ev_n = prev_ev * exp(-iti_s / 0.040)`.
   - Inherited `B8_A` convention: neural membrane/synaptic states (`st[:18]`) and delay buffers (`st[22:26]`) carry over directly from end-of-`d4` to `fx` without explicit `iti_s` decay.
2. **Subthreshold V4 noise pumping:**
   - Test biophysically thresholded onset kick `d_on = gate_pos * max(0, ev_sum - prev_ev)` (subthreshold spontaneous ripples below `gate_th` cannot pump the oscillator during `fx` or `d1..d4`; zero `is_stim` flag).
3. **`p3`/`p4` negative `O_ident_PFC` diagnosis:**
   - Stage 1 `S1_M2_Quench_Quad` boosted `p2` `O_ident_PFC` from `+0.159` to `+0.800 Hz`, while `p3` deepened from `-0.595` to `-1.111 Hz` and `p4` stayed `-0.298 Hz`.
   - Test conductance-matched static STD (`x_std = 0.7517, x_ms = 0.4361`, frozen `CONF_SEEDS_8` active-slot means) to directly separate V1 STD depression (`main < ctrl` drive) from `C3`/`W_pred` overlap.
4. **Direct diagnostic observables logged per seed:**
   - `fx` onset & amplitude: `fx_t0_ev_sum`, `fx_t0_amp`, `fx_mean_amp`, `fx_d_on_sum`, `fx_mean_gate_neg`, `fx_mean_err_neg`.
   - Per-position (`p2, p3, p4`) `main` vs `ctrl` prediction diagnostics: `pred_sum`, `pred_l2_sq`, `pred_sharpness` (`pred_l2_sq / max(pred_sum^2, 1e-6)`), `h_norm`, `z2_mean`, and `err_neg_omit`.
   - Full 9-slot intact diagnostics: `gate_neg`, `err_neg`, `pfc_e_hz`.

---

## 3. Five-Arm Stage 2 Matrix (`OGLO_DEV_SEEDS_8`, `120/120/120/120`, `500 ms` slot / `500 ms` delay, `iti = 2.0 s`)

All arms share frozen `B8_A` weights, conductances, `C3` cascade constants, `err_pfc_gain = 0.70`, `tau_osc = 0.85 s`, `amp_th = 0.12`, `cos_th = 0.35`, `pred_sum_th = 0.05`, `drive_gain = 1.0`, `neg_gain = 1.0`.

| Arm ID | `omega` | Onset Kick `d_on` | STD Mode | `err_neg` NL | Role |
|---|---|---|---|---|---|
| `S2_A_SymITI_Linear` | `2π / 1.0` | raw `max(0, Δev)` | dynamic | `linear` | Isolates symmetric `r_v4_ab`+`prev_ev` ITI decay vs Stage 1 `S1_M2_Quench_Linear` |
| `S2_B_SymITI_Quad` | `2π / 1.0` | raw `max(0, Δev)` | dynamic | `quad` (`g=2.0`) | Symmetric ITI decay + quadratic PE |
| `S2_C_SymITI_SmoothOnset_Quad` | `2π / 1.0` | `gate_pos * max(0, Δev)` | dynamic | `quad` (`g=2.0`) | Eliminates subthreshold V4 noise pumping |
| `S2_D_NoSTD_SmoothOnset_Quad` | `2π / 1.0` | `gate_pos * max(0, Δev)` | static (`0.7517 / 0.4361`) | `quad` (`g=2.0`) | Discriminates V1 STD depression vs `C3`/`W_pred` overlap at `p3`/`p4` |
| `S2_E_Detune_SmoothOnset_Quad` | `2π / 0.667` | `gate_pos * max(0, Δev)` | dynamic | `quad` (`g=2.0`) | Causal 1.5× frequency-detuning ablation on `S2_C` |

---

## 4. Pre-Registered Paired Contrasts (`n = 8` seeds, exact two-sided `p_sf`)

1. **Smooth onset (`S2_C − S2_B`):** `fx_mean_gate_neg`, `fx_mean_amp`, `O_temp_vs_fx_PFC`.
2. **Dynamic STD vs static STD (`S2_D − S2_C`):** `O_ident_PFC` at `p2`, `p3`, `p4`, and `pooled`; `pred_l2_sq_diff` (`main − ctrl`) at `p2`, `p3`, `p4`.
3. **Causal frequency entrainment (`S2_C − S2_E`):** `gate_selectivity_omit_minus_delay`, `O_temp_vs_delay_PFC`.

---

## 5. Admissibility & Preservation

- Non-ablation arms (`S2_A`, `S2_B`, `S2_C`) must pass `finite_all_seeds`, `rates_E_in_2_20_hz`, `PFC_tgt_dP4_intact_lt_30_hz`, and preserve intact `LO_V1 > 1.0 Hz`.
- `S2_D` is an intentional `STD−` mechanistic ablation: `E` rates remain in `[2, 20] Hz` and `PFC_tgt_dP4_intact < 30 Hz`, while `intact_LO_V1` is expected to drop sharply toward `~0.25 Hz` (matching `CONF_SEEDS_8` `STD−`).
- All outputs are preserved verbatim in `results/fixation_oglo/fixation_oglo_stage2_blind_screen_v1.json`.
