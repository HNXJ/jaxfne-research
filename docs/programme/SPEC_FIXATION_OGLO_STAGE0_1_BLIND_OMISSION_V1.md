# Fixation-OGLO Stage 0–1 Pre-Execution Specification — Blind Omission Screen (v1)

**Status:** `SEALED_BEFORE_EXECUTION` (zero empirical omission data accessed; zero Stage 0 spiking simulations run prior to commit).
**Date:** 2026-12-21
**Repository:** `HNXJ/jaxfne-research` (`dev`)
**Frozen Reference Lineage:** `Fixation-GLO` `B8_A_GainMatched_DualSign` frozen at `2f8b1ac9de9f954bf71c7b5ac09b240b9e31aee6` (read-only; never modified).
**Mathematical Foundation:** `docs/subprojects/omission/OMISSION_MATHEMATICAL_SPEC_2026-12-09.md` (Theorems 1–3; single shared-weight dynamical-memory requirement).

---

## 1. Strict Blind Omission Firewall & Scope

- `empirical_omission_data_accessed = false`. Zero files under `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new` are opened, read, inspected, or referenced during Stage 0.
- This specification defines a **purely forward, first-principles blind screen** of four competing prediction-error gating mechanisms on top of the frozen `B8_A` cortical hierarchy (`288` neurons: `V1`, `V4`, `PFC`, `96` neurons/area).
- No empirical omission outcome informs parameter selection, arm design, or pass/fail interpretation.
- **Reserved Owner Decisions (`OMISSION_MATHEMATICAL_SPEC_2026-12-09.md` §5):** `D-OM-1` (final training mixture/violation rate), `D-OM-2` (sensory cue convention), and `D-OM-3` (canonical macaque `531 ms` slot grid vs. `500 ms` `B8_A` grid) remain explicitly open for Stage 1+; Stage 0 adopts the `B8_A`-matched `500 ms` slot / `500 ms` delay grid (`SOA = 1.00 s`) for clean controlled comparison against frozen `Fixation-GLO`.

---

## 2. Disjoint Seed Namespaces

| Set | Seeds | Status |
|---|---|---|
| `OGLO_DEV_SEEDS_8` | `[3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025]` | **Authorized for Stage 0 blind screen only** |
| `OGLO_CONF_SEEDS_8` | `[3027, 3028, 3029, 3030, 3031, 3032, 3033, 3034]` | **RESERVED — never executed without separate explicit owner authorization** |
| Fixation-GLO locked/retired | `[2018..2025]`, `2026`, `[2027..2034]`, `[2035..2042]` | **Permanently locked/retired — forbidden in OGLO** |

Independent network realization (`seed`) is the primary inferential unit (`n = 8`).

---

## 3. Canonical 12-Condition OGLO Paradigm

Condition definitions are imported directly from `jomission/paradigm/conditions.py` (`CANONICAL_CONDITIONS`):

| Family | Intact | `p2` omission | `p3` omission | `p4` omission |
|---|---|---|---|---|
| `A` | `AAAB` | `AXAB` | `AAXB` | `AAAX` |
| `B` | `BBBA` | `BXBA` | `BBXA` | `BBBX` |
| `R` (random control) | `RRRR` | `RXRR` | `RRXR` | `RRRX` |

- **Token encoding:** `0 = stimulus_A`, `1 = stimulus_B`, `2 = stimulus_omitted (X)`. On `X` slots, temporal slot geometry is preserved identically and external sensory drive is zeroed (`u_ab = [0, 0]`).
- **Counterbalancing:** For seed index `si`, even `si` assigns family `A` as the predictable `main` family (`std = A`, `dev = B`); odd `si` assigns family `B` (`std = B`, `dev = A`).
- **Random family `R`:** Each non-omitted position draws uniformly and independently from `{A, B}` with seed-specific RNG; omitted positions are set to `2`.
- **Exact stratified block counts (zero empty cells):**
  - `habituation`: `N_HAB = 120` (100% intact standard `AAAB` or `BBBA`)
  - `main`: `N_MAIN = 120` (`84` intact, `12` `p2`, `12` `p3`, `12` `p4`; `70/10/10/10` split, shuffled)
  - `ctrl_warmup`: `N_CTRL_WARMUP = 120` (100% intact `RRRR`)
  - `ctrl`: `N_CTRL = 120` (`84` intact `RRRR`, `12` `RXRR`, `12` `RRXR`, `12` `RRRX`; `70/10/10/10` split, shuffled)
- **Temporal grid (`B8_A`-matched):** `dt_ms = 2.0 ms`, `slot_dur_s = 0.50 s` (`t_p = 250` steps/slot), `delay_dur_s = 0.50 s`, `SOA = 1.00 s`, `iti_s = 2.0 s`, 9 slots per trial: `(fx, p1, d1, p2, d2, p3, d3, p4, d4)`.

---

## 4. Zero-Shortcut Invariants

All four arms MUST satisfy:
1. `use_is_stim_flag = False`: `h(z2)`, `pred_ab`, and mismatch gating are evaluated identically across all 9 slots `(fx, p1, d1, p2, d2, p3, d3, p4, d4)`. No slot-index clock, no oracle stimulus-presence flag.
2. **No trial-boundary resets:** Membrane, synaptic, STD (`x_std`, `x_ms`), cascade (`z1`, `z2`), and oscillator state (where present) propagate continuously across slots and evolve strictly over `iti_s` between trials.
3. **No bypasses:** `v4_direct_bypass = 0.0`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`.
4. **Shared-weight frozen evaluation (`OMISSION_MATHEMATICAL_SPEC` Theorem 1):** One shared `W_pred` circuit per seed evolves via online error-driven plasticity (updating only on sensory-driven slots or matching the arm's causal gating rule, never conditioned on trial-type labels).

---

## 5. Four Competing Stage 0 Arms

All arms share the exact frozen `B8_A` synaptic weights, conductances, `C3` cascade constants, and `err_pfc_gain = 0.70`. Only the negative-prediction-error (`err_neg = max(0, pred_ab - rv4_n)`) gating rule differs:

| Arm ID | Negative-PE Gating Rule | Pre-Execution Hypothesis |
|---|---|---|
| `M0_Frozen_B8A` | `gate_neg = I(v4_ev_sum > gate_th)` (sensory-gated, unmodified `B8_A`) | **Sensory-Gating Paradox:** near-zero omission signal because `v4_ev_sum <= gate_th` during `X`. |
| `M1_Ungated_NegPE` | `gate_neg = I(pred_sum > 0.05)` (ungated whenever prediction is active) | **Blank-Delay False-Alarm Trap:** detects omissions but triggers spurious `err_neg` during normal blank delays `d1..d3`. |
| `M2_EntrainedOsc_Gate` | Entrained 2D damped-oscillator phase bank (Theorem 3): exact matrix-exponential step with `ω = 2π / 1.0 s`, `τ_osc = 1.6 s`, driven solely by positive `V4` onset transients `max(0, Δr_v4)` (no external clock). Opens `gate_neg` when oscillator amplitude `A > a_th` and phase projection predicts a slot onset (`x_osc / A > cos_th`), with `v4_ev_sum <= gate_th` suppressed only for positive-PE conflict or combined identically with `gate_pos`. | **Constructive Oscillatory Phase Gate:** suppresses blank-delay false alarms while allowing omission-slot `err_neg` when entrained to the `1.0 s` SOA. |
| `M3_CascadeRatio_Gate` | Non-oscillatory `(z1, z2)` cascade-ratio phase gate using the existing `C3` trace state (no oscillator): opens `gate_neg` when `mean(z2) > θ_2` and `mean(z1) < ρ_th · mean(z2)` (fast trace decayed, slow trace still elevated). | **Non-Oscillatory Cascade Gate:** discriminates whether oscillatory phase entrainment (`M2`) is necessary beyond the existing two-timescale `C3` cascade. |

Exact fixed hyperparameters for Stage 0 (no tuning on `OGLO_DEV_SEEDS_8` prior to first run):
- `M1`: `pred_sum_th = 0.05`
- `M2`: `omega = 2 * pi / 1.0`, `tau_osc = 1.6 s`, `drive_gain = 1.0`, `amp_th = 0.05`, `cos_th = 0.35`, `pred_sum_th = 0.05`, `neg_gain = 1.0`
- `M3`: `z2_th = 0.08`, `rho_th = 0.70`, `pred_sum_th = 0.05`, `neg_gain = 1.0`

In all arms, `err_pos = gate_pos * max(0, rv4_n - pred_ab)` (with `gate_pos = I(v4_ev_sum > gate_th)`), and `err_ab = err_pos + gate_neg * neg_gain * max(0, pred_ab - rv4_n)` (for `M0`, `gate_neg == gate_pos`). Plasticity updates `W_pred` strictly via the causal rule matching `B8_A` (`do_u = mean(gate_pos[t_skip:]) > 0.25`) so that Stage 0 isolates the **readout/gating mechanism** from learning-rate drift.

---

## 6. Primary Stage 0 Estimands & Diagnostic Gates

Computed per independent seed (`n = 8`, `OGLO_DEV_SEEDS_8`), with exact two-sided sign-flip permutation p-values:

1. **Blank-delay false-alarm diagnostic (`FA_delay`):**
   - Mean `err_neg` drive and mean PFC `E` firing-rate excess on intact blank delays `d1..d3` minus `fx` (and `d2 - p1` / `d_k - fx`).
   - Analytical pass criterion for avoiding the Blank-Delay False-Alarm Trap: `M2`/`M3` mean `gate_neg` on blank delays `d1..d3` substantially below `M1` (`< 0.25`) and omission-slot `gate_neg` substantially above blank-delay `gate_neg` (`O_gate - D_gate > 0.20`).
2. **Temporal omission response (`O_temp`):**
   - Omission slot (`p2, p3, p4` pooled and separate) minus baseline `fx`, and omission slot minus matched blank delay (`p_k(X) - d_{k-1}`), across `V1`, `V4`, `PFC`.
3. **Identity-specific expectation contrast (`O_ident`):**
   - `main` omission (`AXAB/AAXB/AAAX` or B-family) minus `ctrl` random omission (`RXRR/RRXR/RRRX`) at matched slot position (`O_p2`, `O_p3`, `O_p4`, and pooled).
4. **Laminar contrast (`XG - M`):**
   - Extragranular (`S` + `D`) minus granular (`M`) omission response (`O_temp` and `O_ident`) per area (`V1`, `V4`, `PFC`).
5. **Intact `LO` preservation:**
   - Intact `main` `P4 - P3` minus intact `ctrl` `P4 - P3` (`V1`, `V4`, `PFC`), verifying that omission gating does not abolish established `B8_A` local oddball sensitivity.
6. **Physiological admissibility:**
   - All metrics finite across 8 seeds; mean intact `P4` excitatory rates in `[2.0, 20.0] Hz` per area (`V1`, `V4`, `PFC`); `PFC_tgt_dP4 < 30.0 Hz`.

---

## 7. Preservation & Re-Plan Triggers

- All Stage 0 outputs (including `M0` paradox, `M1` false alarms, and any null/negative `M2`/`M3` result) are written verbatim to `results/fixation_oglo/fixation_oglo_stage0_blind_screen_v1.json`.
- **Re-plan trigger:** If neither `M2` nor `M3` suppresses blank-delay false alarms while maintaining selective omission-slot responses, or if either breaks `B8_A` physiological admissibility (`E` outside `[2, 20] Hz` or `PFC_tgt_dP4 >= 30 Hz`), stop and re-plan before Stage 1.
