# Fixation-OGLO — 5-Area Augmented Blind Developmental Screen Specification (v1)

**Status:** `SEALED_PRE_EXECUTION` (disjoint dev seeds `OGLO5_DEV_SEEDS_8`; `OGLO5_CONF_SEEDS_8` locked).
**Date:** 2026-12-21
**Lineage:** Augmented expansion of frozen 3-area `S3_C_RelEnv_DivNormH_Quad` (`dev@b2562e94`) into the canonical 5-area cortical hierarchy (`V1 -> V4 -> TEO -> FEF -> PFC`).
**Runner:** `scripts/run_fixation_oglo_5area_stage0.py` -> `results/fixation_oglo/fixation_oglo_5area_stage0_v1.json`.

---

## 1. Strict Blind Firewall & Disjoint Seed Namespaces

- `empirical_omission_data_accessed = false`. Zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.
- **Authorized developmental seeds:** `OGLO5_DEV_SEEDS_8 = [4018, 4019, 4020, 4021, 4022, 4023, 4024, 4025]`.
- **Reserved / locked confirmation seeds:** `OGLO5_CONF_SEEDS_8 = [4027, 4028, 4029, 4030, 4031, 4032, 4033, 4034]` (requires separate explicit owner authorization).
- **Strictly forbidden:** `OGLO_DEV_SEEDS_8 [3018..3025]`, `OGLO_CONF_SEEDS_8 [3027..3034]`, and ALL Fixation-GLO seeds `[2018..2042]` (incl. `seed 2026`).
- **Primary inferential unit:** Independent network realization (`n = 8` seeds; exact two-sided sign-flip `p_sf`, min `0.0078125`).

---

## 2. Canonical 5-Area Architecture (`480` LIF Neurons)

Each area has `96` LIF neurons (`N_L = 24` per layer M/S/D, `HALF_L = 12` per channel A/B, `N_E = 72`, `N_PV = 12`, `N_SST = 12`; `5 x 96 = 480` total). Local microcircuit distributions match `build_cb_weights` (`FROZEN_W`).

- **Areas:** `AREAS_5 = ("V1", "V4", "TEO", "FEF", "PFC")`.
- **Feedforward pathway (`S_E -> M_E`, 10 ms buffer = 5 steps @ `2 ms`):**
  - `V1 -> V4` (`ff_scale = 3.2`), `V4 -> TEO` (`2.8`), `TEO -> FEF` (`2.8`), `FEF -> PFC` (`2.8`).
- **Feedback pathway (`D_E -> S_E + D_E`, `sparse_fb_frac = 0.30`, 10 ms buffer):**
  - `PFC -> FEF` (`1.20`), `FEF -> TEO` (`1.00`), `TEO -> V4` (`0.80`), `V4 -> V1` (`0.10`).
- **Per-area inhibitory scaling:** `inh_scale = (1.0, 1.0, 1.0, 1.15, 1.30)` across `(V1, V4, TEO, FEF, PFC)`.
- **Sensory-to-association readout & predictive hub:** `TEO` superficial (`S_E`, delayed by 10 ms) drives the `C3` two-stage temporal cascade (`z1, z2`), divisively normalized basis `h_tilde` (`eps = 0.25`), learned readout `W_pred`, and macroscopic damped oscillator (`tau_osc = 0.85 s`, `tau_env = 4.0 s`, `rel_th = 0.35`, `floor = 0.12`, `cos_th = 0.35`).
- **Graded hierarchical mismatch & slow NMDA drive:**
  - `PFC`: `err_pfc_gain = 0.70` (`AMPA`, sparse `p_err = 0.125`), `nmda_v4_gain = 0.08` (`1.0x`).
  - `FEF`: `err_fef_gain = 0.45` (`AMPA`, sparse `p_err = 0.125`), `0.5x` slow `NMDA`.
- **Zero-shortcut invariants:** `use_is_stim_flag = false`, continuous exponential ITI decay across all dynamical variables (incl. `amp_env`, `r_teo_ab`, `prev_ev`), `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`.

---

## 3. Four Blind Developmental Arms (`OGLO5_DEV_SEEDS_8`)

| Arm | Frequency | Phase Gate | Purpose |
|---|---|---|---|
| `A5_M0_SensoryGated` | `1.00 Hz` | `gate_pos`-only (`err_neg` gated by sensory presence) | Replicate M0 sensory-gating paradox in 5-area hierarchy |
| `A5_M1_S3C_1p00Hz` | `1.00 Hz` | `RelEnv + cos(phi) > 0.35` | Canonical 5-area transfer of frozen 3-area `S3_C` |
| `A5_M2_S3C_Detune_1p25Hz` | `1.25 Hz` | `RelEnv + cos(phi) > 0.35` | Fast-detune entrainment control |
| `A5_M3_S3C_AmpMatched_NoPhase` | `1.00 Hz` | Constant duty `g_duty = 0.3876` | Amplitude/duty-matched no-phase control |

---

## 4. Primary Diagnostics & Admissibility

- **Admissibility:** Finite across all 8 seeds; intact `p4` E rates in `[2.0, 20.0] Hz` across all 5 areas; `PFC_tgt_dP4_intact_hz < 30.0 Hz`.
- **Per-area propagation:** `O_temp_vs_fx_hz`, `O_temp_vs_delay_hz`, `O_ident_pooled_hz`, `O_ident_by_pos_hz` (`p2/p3/p4`), `intact_LO_hz`, and laminar `XG - M` across all 5 areas (`V1, V4, TEO, FEF, PFC`).
- **Gating diagnostics:** `fx_mean_gate_neg`, `delay_mean_gate_neg`, `omit_mean_gate_neg`, `gate_selectivity_omit_minus_delay`.
- **Pre-registered paired contrasts (`A5_M1` vs `A5_M0`, `A5_M2`, `A5_M3`):** exact two-sided sign-flip `p_sf`.
- **Stop condition:** Halt and re-plan if any arm diverges (`NaN`/`Inf` or `> 50 Hz` saturation). Preserve all null, negative, or un-transferred findings verbatim.
