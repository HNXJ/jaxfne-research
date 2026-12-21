# Fixation-OGLO Stage 4 Pre-Execution Specification — Final Blind Developmental Qualification (v1)

**Status:** `SEALED_BEFORE_EXECUTION` (zero empirical omission data accessed; zero Stage 4 spiking simulations run prior to commit).
**Date:** 2026-12-21
**Repository:** `HNXJ/jaxfne-research` (`dev`)
**Baseline Commit:** `b2562e94` (`Stage 3` `QUALIFIED` by critic `e364d7e3`).
**Frozen Reference Lineage:** `Fixation-GLO` `B8_A_GainMatched_DualSign` frozen at `2f8b1ac9de9f954bf71c7b5ac09b240b9e31aee6` (read-only; never modified).

---

## 1. Strict Blind Omission Firewall & Boundaries

- `empirical_omission_data_accessed = false`. Zero files under `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new` are accessed.
- **Development seeds ONLY:** `OGLO_DEV_SEEDS_8 = [3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]`.
  - `OGLO_CONF_SEEDS_8 = [3027..3034]` remains **RESERVED AND LOCKED**.
  - Fixation-GLO locked/retired seeds `[2018..2025]`, `2026`, `[2027..2034]`, `[2035..2042]` are strictly forbidden.
- **Immutable prior records:** Stages 0–3 modules, receipts, and frozen Fixation-GLO (`2f8b1ac9`) are untouched.
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, continuous exponential ITI decay across all dynamical states (`x_std`, `x_ms`, `z1`, `z2`, `r_v4_ab`, `prev_ev`, `ox`, `oy`, `amp_env`).
- **No empirical optimization or retrospective redefinition:** `p3` identity selectivity is diagnosed, never hidden or redefined.

---

## 2. Seven-Arm Bounded Developmental Qualification Matrix (`OGLO_DEV_SEEDS_8`, `120/120/120/120`)

All arms share frozen `B8_A` weights, conductances, `C3` cascade constants, `err_pfc_gain = 0.70`, `tau_osc = 0.85 s`, `tau_env = 4.0 s`, `rel_th = 0.35`, `floor = 0.12`, `cos_th = 0.35`, `div_norm_h = True` (`eps = 0.25`), quadratic `err_neg` (`g_quad = 2.0`), symmetric `r_v4_ab`+`prev_ev` ITI decay (`tau = 0.040 s`), and `gate_pos`-gated `d_on`.

| Arm ID | `f_osc` (Hz) | Phase Gate | STD Mode | Stimulus / Delay Grid | Role |
|---|---|---|---|---|---|
| `S4_A_Ref_S3C` | `1.00` | `cos_p > 0.35` | dynamic | `500 / 500 ms` | Pass-1 `S3_C` reference; measures exact active-channel `(x_std_match, x_ms_match)` across non-omitted `p1..p4` (`t_skip = 30`) |
| `S4_B_MatchedStaticSTD` | `1.00` | `cos_p > 0.35` | static (`x_std_match, x_ms_match` from `S4_A`) | `500 / 500 ms` | Conductance- and operating-point-matched static-STD ablation |
| `S4_C_Freq_0p75Hz` | `0.75` (`−25%`) | `cos_p > 0.35` | dynamic | `500 / 500 ms` | Slow symmetric detune |
| `S4_D_Freq_1p25Hz` | `1.25` (`+25%`) | `cos_p > 0.35` | dynamic | `500 / 500 ms` | Fast symmetric detune |
| `S4_E_Freq_1p50Hz` | `1.50` (`+50%`) | `cos_p > 0.35` | dynamic | `500 / 500 ms` | Fast detune anchor |
| `S4_F_AmpMatched_NoPhase` | `1.00` | **constant duty `g_duty = 0.3876`** (phase removed) | dynamic | `500 / 500 ms` | Amplitude- and duty-matched no-phase control (`fx` envelope preserved) |
| `S4_G_Grid531ms` | `1.00` (frozen, zero retuning) | `cos_p > 0.35` | dynamic | `532 / 500 ms` (`266 × 2 ms` vs `531 ms`) | Canonical macaque slot-grid robustness (`jomission/paradigm/spec.py`, zero empirical omission leakage) |

Note on `S4_G_Grid531ms`: At `dt = 2.0 ms`, `531 ms` rounds to `266` steps (`532 ms`, `0.19%` discretization offset). Justified strictly by the published canonical paradigm timing in `jomission/paradigm/spec.py` (`SLOT_DURATION_MS`), with zero reference to any empirical omission recording.

---

## 3. Diagnostic Observables & 4-Layer `p3` Decomposition

1. **Operating-point matching (`S4_B` vs `S4_A`):**
   - `realized_std_active_slots`: exact `x_std_act_mean` and `x_ms_act_mean` across all active non-omitted `p1..p4` slots (`t_skip = 30`).
   - `mean_rates_active_p1p4_hz` (trial-average active operating point across `p1..p4`) AND `mean_rates_intact_p4_hz`.
2. **4-Layer `p3` Identity-Selectivity Decomposition (at `p2, p3, p4`, `main` vs `ctrl`):**
   - **Basis geometry:** `h_norm` (`main` vs `ctrl`), `cos(h_p2, h_p3)`, `cos(h_p3, h_p4)`.
   - **Prediction magnitude & sharpness:** `pred_sum`, `pred_l2_sq`, `pred_sharpness`, per-channel `pred_std_ch` & `pred_dev_ch`, and exact logarithmic factorization:
     $$\log\frac{\|\mathbf{p}_{\mathrm{main}}\|_2^2}{\|\mathbf{p}_{\mathrm{ctrl}}\|_2^2} = 2\log\frac{\sum_c p_{\mathrm{main},c}}{\sum_c p_{\mathrm{ctrl},c}} + \log\frac{\mathrm{sharp}_{\mathrm{main}}}{\mathrm{sharp}_{\mathrm{ctrl}}}.$$
   - **Adaptation:** per-slot `(x_std, x_ms)` at `p1, p2, p3, p4` (`main` vs `ctrl`).
   - **Readout:** end-of-slot `||W_p||_F` (`main` vs `ctrl`), `err_neg_omit` (`main` vs `ctrl`), and `PFC E` rate at `p2, p3, p4`.
3. **Full 9-slot intact diagnostics:** `gate_neg`, `err_neg`, `pfc_e_hz`, `amp`, `amp_env`.

---

## 4. Pre-Registered Paired Contrasts (`n = 8` seeds, exact two-sided `p_sf`)

- **Matched static-STD suppression (`S4_B − S4_A`):** `O_ident_PFC` (`p2, p3, p4, pooled`), `O_temp_vs_fx_PFC`, `O_temp_vs_delay_PFC`, `intact_LO_V1`, `mean_E_p1p4` residual (`V1, V4, PFC`).
- **Symmetric entrainment sweep & amplitude-matched no-phase control:** `S4_A − S4_C` (`0.75 Hz`), `S4_A − S4_D` (`1.25 Hz`), `S4_A − S4_E` (`1.50 Hz`), and `S4_A − S4_F` (no-phase) on `gate_selectivity_omit_minus_delay`, `O_temp_vs_delay_PFC`, and `O_temp_vs_fx_PFC`.
- **Canonical grid robustness (`S4_G − S4_A`):** `fx_mean_gate_neg`, `gate_selectivity_omit_minus_delay`, `O_temp_vs_fx_PFC`, `O_temp_vs_delay_PFC`, `O_ident_pooled_PFC`, `intact_LO_V1`.

---

## 5. Biophysical Plausibility Classification (Pre-Declared)

Stage 4 explicitly separates:
- **Phenomenological macroscopic operators:** the 2D damped oscillator `(ox, oy)` + slow envelope `amp_env` (representing an entrainable subthreshold rhythmic population gate, **not** emergent spiking oscillation in the 288-neuron LIF circuit) and algebraic divisive normalization `h_tilde = h / (||h||_2 + 0.25)`.
- **Established biological analogues:** cortical shunting divisive normalization (Carandini & Heeger, 2012), synaptic short-term depression (STD), and phase-resetting subthreshold entrainment / slow gain adaptation.

All Stage 4 outcomes are preserved verbatim in `results/fixation_oglo/fixation_oglo_stage4_dev_qual_v1.json`.
