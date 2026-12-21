# Fixation-OGLO Stage 3 Pre-Execution Specification — Scale-Free `fx` Quenching & Divisive Basis Normalization (`p4` Diagnosis, v1)

**Status:** `SEALED_BEFORE_EXECUTION` (zero empirical omission data accessed; zero Stage 3 spiking simulations run prior to commit).
**Date:** 2026-12-21
**Repository:** `HNXJ/jaxfne-research` (`dev`)
**Baseline Commits:** Stage 0 `e385ab34` · Stage 1 `94ec3342` · Stage 2 `bed7f955` (`QUALIFIED_WITH_MINOR_EDITS` by critic `28df4033`).
**Frozen Reference Lineage:** `Fixation-GLO` `B8_A_GainMatched_DualSign` frozen at `2f8b1ac9de9f954bf71c7b5ac09b240b9e31aee6` (read-only; never modified).

---

## 1. Strict Blind Omission Firewall & Boundaries

- `empirical_omission_data_accessed = false`. Zero files under `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new` are accessed during Stage 3.
- **Disjoint Seed Namespace:** `OGLO_DEV_SEEDS_8 = [3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]` ONLY.
  - `OGLO_CONF_SEEDS_8 = [3027..3034]` remains **RESERVED** (requires separate explicit owner authorization).
  - Fixation-GLO locked/retired seeds `[2018..2025]`, `2026`, `[2027..2034]`, `[2035..2042]` are strictly forbidden.
- **Immutable prior records:** `oglo_mechanisms.py`, `oglo_stage1.py`, `oglo_stage2.py`, and all Stage 0–2 receipts are untouched.
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, zero trial-boundary resets (continuous exponential ITI decay for `x_std`, `x_ms`, `z1`, `z2`, `r_v4_ab`, `prev_ev`, `ox`, `oy`, and `amp_env`).

---

## 2. Scientific Basis (Derived Directly from Stage 2 `bed7f955`)

### 2.1 Amplitude-Gap & Scale-Free Homeostatic Oscillator Envelope (`fx` Quenching)
Stage 2 verified `fx_t0_ev_sum = 0.0` and `S2_C − S2_B = 0.0000`, isolating `fx_t0_amp = 0.568` (`fx_mean_amp = 0.489`) as in-phase `(ox, oy)` oscillator carryover across the integer-multiple `2.0 s` ITI (`= 2 × 1.0 s`) from a much larger multi-pulse steady-state amplitude (`~10.7`). Stage 3 tests:
- **Calibrated fixed threshold (`S3_A`):** `amp > 1.20` (no envelope).
- **Scale-free homeostatic envelope (`S3_B..E`):** `amp > max(0.12, 0.35 * amp_env)` where `amp_env` is an exponential moving average of oscillator amplitude (`tau_env = 4.0 s`, continuous `exp(-iti_s / 4.0)` ITI decay, initialized at `0.0` and warmed causally during habituation).

### 2.2 Theorem OGLO-2 (Unnormalized Dual-Bank Basis Inflation on Random Sequences)
Stage 2 `S2_D` (static STD) showed matched `z2_mean` at `p4` (`main = 0.297` vs `ctrl = 0.291`), yet `ctrl_h_norm = 1.584 > main_h_norm = 1.356` and `ctrl_pred_sum = 1.185 > main_pred_sum = 0.889` (`O_ident_p4 = −0.466 Hz`), because `W_v1_trace` splits into two stimulus-selective half-banks (`A` vs `B`): random `R-R-R` activates **both** half-banks simultaneously, inflating `||h||_2` by up to `sqrt(2)` and inflating `W_p @ h`.

Divisive contextual basis normalization
$$
\tilde{\mathbf{h}} = \frac{\mathbf{h}}{\|\mathbf{h}\|_2 + 0.25}
$$
maps both `main` and `ctrl` onto a bounded unit-norm manifold (`||\tilde{h}||_2 <= 1`, with `h = 0 -> h_tilde = 0`) without any oracle flag. Applied identically in both prediction `pred = W_p @ h_tilde` and the error-driven delta update `dw = 0.30 * (r_sl - pred) ⊗ h_tilde - 0.01 * (W_p * h_tilde)`.

---

## 3. Five-Arm Stage 3 Matrix (`OGLO_DEV_SEEDS_8`, `120/120/120/120`, `500 ms` slot / `500 ms` delay, `iti = 2.0 s`)

All arms share frozen `B8_A` weights, conductances, `C3` cascade constants, `err_pfc_gain = 0.70`, `tau_osc = 0.85 s`, `cos_th = 0.35`, `pred_sum_th = 0.05`, `drive_gain = 1.0`, `neg_gain = 1.0`, symmetric `r_v4_ab`+`prev_ev` ITI decay (`tau = 0.040 s`), `gate_pos`-gated `d_on`, and quadratic `err_neg` (`g_quad = 2.0`).

| Arm ID | `omega` | Amplitude Gate | Basis `h` | STD Mode | Role |
|---|---|---|---|---|---|
| `S3_A_AmpTh1p2_Quad` | `2π / 1.0` | `amp > 1.20` | raw `h` | dynamic | Fixed amplitude-gap test |
| `S3_B_RelEnv_Quad` | `2π / 1.0` | `amp > max(0.12, 0.35 * amp_env)` | raw `h` | dynamic | Isolates scale-free homeostatic envelope |
| `S3_C_RelEnv_DivNormH_Quad` | `2π / 1.0` | `amp > max(0.12, 0.35 * amp_env)` | `h_tilde` | dynamic | Tests Theorem OGLO-2 with dynamic STD intact |
| `S3_D_RelEnv_DivNormH_NoSTD` | `2π / 1.0` | `amp > max(0.12, 0.35 * amp_env)` | `h_tilde` | static (`0.7517 / 0.4361`) | Tests `p2/p3/p4` all-positive `O_ident_PFC` |
| `S3_E_RelEnv_DivNormH_Detune` | `2π / 0.667` | `amp > max(0.12, 0.35 * amp_env)` | `h_tilde` | dynamic | Causal 1.5× frequency-detuning ablation on `S3_C` |

---

## 4. Pre-Registered Paired Contrasts (`n = 8` seeds, exact two-sided `p_sf`)

1. **Scale-free envelope vs fixed (`S3_B − S3_A`):** `fx_mean_gate_neg`, `O_temp_vs_fx_PFC`.
2. **Divisive basis normalization (`S3_C − S3_B`):** `O_ident_PFC` at `p2, p3, p4, pooled`; `diff_pred_sum_p4`.
3. **Divisive norm + static STD (`S3_D − S3_C`):** `O_ident_PFC` at `p2, p3, p4, pooled`.
4. **Causal frequency entrainment (`S3_C − S3_E`):** `gate_selectivity_omit_minus_delay`, `O_temp_vs_fx_PFC`, `O_temp_vs_delay_PFC`.

---

## 5. Additional Diagnostics, Admissibility & Preservation

- Full 9-slot intact diagnostics extended with `slot_9_amp` (mean oscillator amplitude per slot `(fx, p1, d1, p2, d2, p3, d3, p4, d4)`).
- `pred_diagnostics_by_pos` logs norms of the **actual basis used** (`h_tilde` when `div_norm_h=True`, raw `h` otherwise).
- Non-ablation arms (`S3_A, S3_B, S3_C`) must pass `finite_all_seeds`, `rates_E_in_2_20_hz`, `PFC_tgt_dP4_intact_lt_30_hz`, and preserve intact `LO_V1 > 1.0 Hz`. `S3_D` is an intentional `STD−` ablation (`LO_V1` expected to drop toward `~0.04 Hz`).
- All outcomes are preserved verbatim in `results/fixation_oglo/fixation_oglo_stage3_blind_screen_v1.json`.
