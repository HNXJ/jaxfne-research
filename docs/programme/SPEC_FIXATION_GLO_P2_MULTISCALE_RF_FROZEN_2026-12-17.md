# Fixation-GLO P2 — Multiscale Temporal Receptive-Field Protocol (FROZEN, EXECUTED)

- **Status:** `ACCEPTED & CLOSED (2026-12-17) — EXPLORATORY ARCHITECTURAL COMPARISON (AUTHORIZED — EXECUTED ONCE ON 2026-12-17, jaxfne==0.5.17, verdict=INCONCLUSIVE)`
- **Date:** `2026-12-17`
- **Execution state:** `p2_multiscale_executed: true`
- **Parent lineage:** `_temp_collab_glo_p2_multiscale_exec` (building on P1 `63411576`, P1 drive-confound closure `9966a876`, and `origin/dev@d019e664` `jaxfne==0.5.17` baseline)
- **Hard holds preserved:** `seed 2026` strictly locked (`guard_seed`), `OGLO` omission firewall (`zero omissions`), `k_v = 0.0`, zero `u_ab` oracle in PFC (`spiking_v4_m_invariant`), zero expansion into Allen LGN or additional mechanisms, and `JaxFNE` in `maintenance_only`.

---

## 1. Scientific Question & P1 Foundation

P1 drive-confound closure (`fixation_glo_p1_drive_confound_closure_v1.json`) established on exploratory seeds `[2018..2021]` that **coverage uniformity** (per-channel local normalization at baseline drive `C_local = 0.9858`) contributes decisively beyond aggregate drive:
- At matched high drive (`sum_h = 1.52 vs 1.71` at `sigma_h = 0.015`), `local - global_matched` yields `AAAA_GO = +4.961 ± 0.966 Hz` (SEM, 95% CI `[+1.888, +8.035]`) and held-out 4-way `h_pre` decoding `+0.115 ± 0.010` (`[+0.083, +0.146]`).
- At matched baseline drive (`sum_h = 0.97 vs 0.86` at `sigma_h = 0.015`), `local_matched - global` yields `AAAB_GO = +6.561 ± 1.342 Hz` (`[+2.291, +10.831]`) and `pos4_h = +0.108 ± 0.011` (`[+0.074, +0.143]`).

**P2 Question:** Under strictly matched population, parameter, training, and per-channel locally normalized aggregate-drive budgets (`C_target = 0.9858`), does a **multiscale temporal RF architecture** (`h = [alpha * h_narrow, beta * h_broad]`) improve the precision–robustness trade-off relative to single-width **narrow**, **intermediate**, and **broad** architectures?

---

## 2. Frozen Matched-Budget Architectures

All four architectures share identical:
- **Population budget:** `n_trace = 24` total (`12` units per A/B channel); identical 3-area LIF circuit (`V1`, `V4`, `PFC`: `72 E + 12 PV + 12 SST` each).
- **Parameter budget:** `W_p` shape `(2, 24)` = `48` trainable predictive weights; identical `lr = 0.30`, decay `0.01`, clip `[0, 2.5]`.
- **Training budget:** `n_hab = 40`, `n_main = 60` (`100` trials per block) at `dt = 1.0 ms` under `M1 (80% AAAB / 20% AAAA)` and `M2 (80% AAAA / 20% AAAB)`.
- **Aggregate-drive budget:** Per-channel local normalization to `C_target = 0.9858` whenever active channel sum `> 1e-6` (`0.0` otherwise). Both aggregate RF activation (`sum_h`, `||h||_2^2`) and postsynaptic drive (`pred_raw = W_p @ h`, `pred_clipped`, `|W_p|`) are recorded.

| Architecture | Per-channel RF layout (12 units/ch) | Drive normalization |
| --- | --- | --- |
| **Narrow (`N`)** | `12` units at `sigma_h = 0.015`, `theta = linspace(0.20, 0.88, 12)` | Local per-channel sum = `C_target` |
| **Intermediate (`I`)** | `12` units at `sigma_h = 0.040`, `theta = linspace(0.20, 0.88, 12)` | Local per-channel sum = `C_target` |
| **Broad (`B`)** | `12` units at `sigma_h = 0.080`, `theta = linspace(0.20, 0.88, 12)` | Local per-channel sum = `C_target` |
| **Multiscale (`M`)** | `6` narrow (`sigma_h = 0.015`, `linspace(0.20, 0.88, 6)`) + `6` broad (`sigma_h = 0.080`, `linspace(0.20, 0.88, 6)`) | Sub-band local sums `alpha = 0.5 * C_target` (narrow) + `beta = 0.5 * C_target` (broad), total = `C_target` |

*(One unnormalized `raw(sigma_h = 0.040)` historical anchor row is also logged for provenance without retuning.)*

---

## 3. Experimental Design

- **Paired seeds & inferential scope:** All 8 development seeds `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` (`seed 2026` strictly excluded). Because seeds `2018–2021` informed P1/P2 design, the 8 development seeds support **exploratory architectural comparison**, not independent confirmation. Both pooled 8-seed (`2018–2025`) paired contrasts AND the transparent 4+4 split (`2018–2021` P1-exploratory vs `2022–2025` fresh dev seeds) are reported.
- **Existing jitter conditions:** `jitter_ms in {0.0, 40.0, 80.0}` ms (`4` architectures × `3` jitters = `12` cells, plus `raw(0.040)` anchor at `0, 80 ms`).
- **Realized resource accounting:** Explicitly distinguish **nominal normalization budgets** (`12` units/ch, `48` trainable weights, `C_target = 0.9858`) from **realized drive** (`p4 sum_h_pre`, `p4 ||h||_2^2`, postsynaptic `pred_raw = W_p @ h`, `pred_clipped`, `|W_p|`), **realized firing rates** (`V1/V4/PFC` `E/PV/SST`), and **realized synaptic-event costs** (`syn_events_per_trial`).
- **Statistical reporting:** Every metric reports paired `mean`, `sem` (explicitly labeled SEM), and `t`-based `95% CI` (`df = 7`, `t_{0.975, 7} = 2.3646`).

---

## 4. Frozen Metrics & Primary Contrasts

1. **Functional GLO responses (`M1` vs `M2`, `PFC/V4/V1`):**
   - `AAAA_p4_minus_p3_GO_hz`, `AAAB_p4_minus_p3_GO_hz`, `AAAA_p4_only_hz`, `AAAB_p4_only_hz`, and `p3` prediction interference (`p3_PFC_E_AAAA_M1_minus_M2_hz`, `p3_pred_chA_interference`).
2. **Held-out ordinal decoding (strictly blocked 2-fold chronological trials `[0:30] <-> [30:60]`, zero temporal leakage):**
   - 4-way sequence-position accuracy (`p1..p4`) and `p3 <-> p4` confusion on `M2` (`h_pre_24` and `PFC_E_72`).
   - Stimulus-matched binary `p3 vs p4` accuracy on `M2 AAAA` trials (`h_pre_24` and `PFC_E_72`).
3. **Temporal generalization:**
   - Paired absolute jitter differences (`40 - 0 ms`, `80 - 0 ms`) for `AAAA_GO`, `AAAB_GO`, `AAAA_p4_only`, `AAAB_p4_only`.
   - Cross-jitter held-out decoding: train on `0 ms` `[0:30]`, test on held-out `40 ms` and `80 ms` `[30:60]`.
4. **Physiological rates, postsynaptic drive & synaptic-event costs:**
   - Mean `V1/V4/PFC` `E/PV/SST` rates (Hz); `pred_raw`, `pred_clipped`, `|W_p|`; and **synaptic-event cost** = mean total spikes/trial × outgoing synaptic fan-out across all local (`W_ee, W_epv, W_esst, W_pve, W_sste`) and inter-area (`W_ff, W_fb`) projections.

**Primary paired contrasts (`M` vs every individual homogeneous baseline `X in {N, I, B}` AND explicitly vs the strongest relevant homogeneous comparator `X* = argmax_{X in {N, I, B}} metric(X)` on each axis, never merely their average):**
- `Delta_GO_sym(M - X*)`: paired difference in `min(AAAA_GO, AAAB_GO)` at `0 ms` and `80 ms`.
- `Delta_dec_p3p4(M - X*)`: paired difference in held-out `M2 AAAA` `p3 vs p4` accuracy (`PFC_E_72` and `h_pre_24`).
- `Delta_xjit(M - X*)`: paired difference in cross-jitter `0 ms -> 80 ms` 4-way position accuracy.
- `Delta_cost(M - I)`: relative change in realized synaptic-event cost and `PFC_E` firing rate.

---

## 5. Frozen 4-Way Decision & Stopping Criteria

Do not force inconclusive evidence into equivalence or falsification:

- **`MULTISCALE_SUPERIOR`:** `M` satisfies rate (`PFC_E` within `±15%` of `I`) and realized synaptic-event cost (`<= +10%` of `I`) bounds, achieves strictly positive `AAAA_GO` and `AAAB_GO` at `0 ms` & `80 ms`, and beats the strongest relevant homogeneous comparator (`M - X*` 95% CI `> 0`) on at least one of `{Delta_GO_sym(80ms), Delta_dec_p3p4, Delta_xjit}` with no statistically significant regression (95% CI `< 0`) against `X*` on any other primary metric.
- **`MULTISCALE_EQUIVALENT`:** For every primary metric, `M - X*`'s entire 95% CI lies inside the pre-specified equivalence band (`|Delta_GO_sym| <= 0.75 Hz`, `|Delta_dec_p3p4| <= 0.03`, `|Delta_xjit| <= 0.03`, `|Delta_cost| <= 5%`).
- **`MULTISCALE_INFERIOR` (falsification):** At least one single-width baseline (`N`, `I`, or `B`) strictly dominates `M` (95% CI of `M - X < 0` on a primary metric with no compensating `> 0` superiority on another), OR `M` fails positive `AAAA_GO`/`AAAB_GO` at `0 ms`/`80 ms` (95% CI `< 0`), OR exceeds the `+10%` realized synaptic-event cost ceiling (95% CI `> +10%`).
- **`INCONCLUSIVE`:** Neither superiority, equivalence, nor inferiority is met at 8-seed precision (95% CIs straddle zero and extend outside the equivalence band).
- **Stopping rule:** Execute this frozen 8-seed protocol **once** on `jaxfne==0.5.17`; record all positive, null, negative, and inconclusive outcomes verbatim with zero post-hoc parameter or criterion adjustments.

---

## 6. P2 Closure Summary (2026-12-17)

- **Disposition:** Accepted and closed as an exploratory architectural comparison with an **`INCONCLUSIVE`** superiority verdict (`fixation_glo_p2_multiscale_rf_v1.json`, commit `8b9ff351`, `90/90` pytest PASS on `jaxfne==0.5.17`, independent non-writer audit `ACCEPT`).
- **No further RF-width sweeps or seed expansion** are initiated solely to obtain significance.
- **Follow-on zero-simulation mechanistic investigation:** `results/fixation_boat/fixation_glo_p2_mechanistic_analysis_v1.json` (`jomission/fixation_boat/glo_p2_mechanistic_analysis.py`) and smallest discriminating next-experiment proposal `docs/programme/SPEC_FIXATION_GLO_P3_BOTTLENECK_DISSECTION_PROPOSAL.md` (`UNSIGNED / HOLD`).
