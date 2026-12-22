# Fixation-OGLO — Prospective Blind Confirmation Specification (v1)

**Status:** `PREPARED_NOT_EXECUTED` (requires explicit separate owner authorization before consuming `OGLO_CONF_SEEDS_8`).
**Date:** 2026-12-21
**Baseline SHA:** `b2562e94` (`Stage 3 QUALIFIED`) · Stage 4 dev qualification sealed at `29022e6f`.
**Frozen Candidate Architecture:** `S3_C_RelEnv_DivNormH_Quad` (`jomission/fixation_oglo/oglo_stage4.py`: `S4_A_Ref_S3C`).
**Fail-Closed Runner:** `scripts/run_fixation_oglo_prospective_confirm_v1.py` (refuses without `--owner-authorized-single-shot`).

---

## 1. Strict Blind Firewall & Single-Shot Seed Ledger

- `empirical_omission_data_accessed = false`. Zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.
- **Single-shot confirmation seeds:** `OGLO_CONF_SEEDS_8 = [3027, 3028, 3029, 3030, 3031, 3032, 3033, 3034]` (permanently retired upon execution).
- **Strictly forbidden:** `OGLO_DEV_SEEDS_8 [3018..3025]`, Fixation-GLO seeds `[2018..2042]` (incl. `seed 2026`).
- **Primary inferential unit:** Independent network realization (`n = 8` seeds; exact two-sided sign-flip `p_sf`, min `0.0078125`; within-family Holm-Bonferroni + global BH FDR).

---

## 2. Frozen Architecture & Zero-Shortcut Invariants

- Frozen `B8_A` weights, conductances, `C3` cascade constants, `err_pfc_gain = 0.70`, `tau_osc = 0.85 s`, `f_osc = 1.00 Hz`, `tau_env = 4.0 s`, `rel_th = 0.35`, `floor = 0.12`, `cos_th = 0.35`, `div_norm_h = True` (`eps = 0.25`), quadratic `err_neg` (`g_quad = 2.0`), symmetric `r_v4_ab`+`prev_ev` ITI decay (`tau = 0.040 s`), `gate_pos`-gated `d_on`.
- `use_is_stim_flag = false`, `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`, zero trial-boundary resets.
- **Canonical 12-condition paradigm:** `120 / 120 / 120 / 120` stratified blocks (`70/10/10/10` intact/p2/p3/p4), counterbalanced A/B across seeds.

---

## 3. Four Separate Pre-Registered Endpoint Families

*No endpoint may be redefined, dropped, or pooled after `OGLO_CONF_SEEDS_8` runs. `p3` identity negativity under dynamic STD is explicitly preserved as a scientific prediction, never hidden.*

| Family | Pre-Registered Endpoints | Frozen Pass / Confirmation Criterion |
|---|---|---|
| **F1 — Temporal Omission** | `fx_mean_gate_neg`, `gate_selectivity_omit_minus_delay`, `O_temp_vs_fx_PFC`, `O_temp_vs_delay_PFC` | `fx_mean_gate_neg < 0.05`; `gate_selectivity > 0.25`; both `O_temp` contrasts `> 0` with `p_Holm < 0.05` |
| **F2 — Identity Omission** | `O_ident_PFC` at `p2`, `p3`, `p4`, and `pooled` | Reported separately with `p_Holm`; expected pattern from dev: `p2 > 0`, `p4 > 0`, `pooled > 0`, **`p3` adaptation-depressed (`< 0` preserved verbatim if reproduced)** |
| **F3 — Local Oddball & Admissibility** | `intact_LO_V1`, `intact_LO_V4`, `intact_LO_PFC`, `finite_all_seeds`, `rates_E_in_2_20_hz`, `PFC_tgt_dP4_intact_lt_30_hz` | All 3 `LO > 0` (`p_Holm < 0.05`) and `admissibility.all_pass == True` on `S3_C` |
| **F4 — Mechanistic Ablations & Grid Robustness** | Rate-preserving static STD (`x_std=0.7517, x_ms=0.4361`, **note:** replace single-pass `S4_B` before execution if owner wishes exact `S3_D` parity); symmetric detune (`0.75 / 1.25 / 1.50 Hz`); amplitude-matched no-phase control (`g_duty = 0.3876`); `531 ms` (`532/500 ms`) canonical grid | `S3_C` beats `0.75/1.25/1.50 Hz` detune and no-phase control (`p_Holm < 0.05`); `531 ms` preserves `fx < 0.05`, `sel > 0.20`, `O_fx > 0`, `O_del > 0`, `LO_V1 > 1.0` |

---

## 4. Stopping Rules & Post-Confirmation Protocol

- **Single-shot immutability:** Once `results/fixation_oglo/fixation_oglo_prospective_confirm_v1.json` is written, `OGLO_CONF_SEEDS_8` are permanently retired and cannot be re-executed.
- **No post-hoc tuning:** All unconfirmed, null, or failed endpoints are archived verbatim.
- **Empirical unblinding:** Remains strictly locked behind a separate explicit owner authorization after prospective blind confirmation is independently audited.
