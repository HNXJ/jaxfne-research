# Fixation-GLO P3 — Minimal 2×2 Bottleneck Dissection Protocol

- **Status:** `AUTHORIZED — EXECUTED ONCE ON 2026-12-17 (jaxfne==0.5.17, verdict=INCONCLUSIVE_OR_NEITHER)`
- **Date:** `2026-12-17`
- **Execution state:** `p3_bottleneck_executed: true`
- **Evidence base:** Zero-simulation tri-orientation mechanistic analysis of closed P2 outputs (`results/fixation_boat/fixation_glo_p2_mechanistic_analysis_v1.json`, derived from `fixation_glo_p2_multiscale_rf_v1.json`, `jaxfne==0.5.17`).
- **Hard holds preserved:** `seed 2026` strictly locked (`guard_seed`), `OGLO` omission firewall (`zero omissions`), `k_v = 0.0`, zero `u_ab` oracle in PFC, no RF-width sweep, no seed expansion, and `JaxFNE` in `maintenance_only`.

---

## 1. Dominant Remaining Bottlenecks Established by P2 Mechanistic Analysis

Zero-simulation analysis of the closed P2 outputs (`N`, `I`, `B`, `M`, `raw_040`) rules out RF basis width (`sigma_h`) and downstream cortical feedback (`PFC -> V4 -> V1`, stable `V4/PFC ~ 0.45–0.55`) as dominant bottlenecks once per-channel local normalization is applied. Instead, two coupled structural bottlenecks dominate:

1. **Upstream Representation Ceiling (`z_slow` saturation + 45% ITI carry-over):**
   - Across all 12 matched architecture × jitter cells, `h_pre_24` hits an architecture-invariant ceiling (`pos4_acc = 0.758–0.795`, `p3 <-> p4` confusion `= 0.258–0.289`, `aaaa_p3_vs_p4_acc = 0.676–0.724`).
   - Because all units read from a single slow leaky integrator (`tau_slow in [2.2, 2.8] s`, 2.0 s ITI carry-over `exp(-2.0/tau_slow) = 0.40–0.49`), `z_A(p3)` overlaps `z_A(p4)` across trials, driving `+1.04 to +2.27 Hz` `p3` prediction interference (`43.9%` of `AAAA_p4_only` and `77.5%` of `AAAB_GO - AAAA_GO` asymmetry in `intermediate 0ms`).
2. **Downstream Information Channel Collapse (Rank-2 rectified `err_ab` bottleneck):**
   - `h_pre_24` only enters `PFC_E_72` through `err_ab = max(0, r_v4_norm - clip(W_p @ h_pre, 0, 1.5))` ($\mathbb{R}^{24} \to \mathbb{R}^2$, half-wave rectified near zero on predicted `p3`/`p4` of `M2 AAAA`).
   - Consequently, 4-way ordinal accuracy collapses from `78.8%` (`0.919 bits` Fano lower bound) in `h_pre_24` to `40.9%` (`0.087 bits`, `9.5%` retained) in `PFC_E_72` (`intermediate 0ms`), and stimulus-matched `AAAA p3 vs p4` collapses from `72.3%` to near-chance `52.8%`.
   - Meanwhile, the multiplicative-decay delta rule (`eta/lambda = 30`) induces homeostatic weight compensation (`Spearman(||h||_2^2, |W_p|) = -0.972` across matched cells), absorbing RF-geometry differences (`||h||_2^2` varying `2.1×`) into `|W_p|` while holding `PFC_E` rates (`21.5–23.1 Hz`) and `syn_events` (`±0.81%`) nearly invariant.

---

## 2. Smallest Discriminating Next Experiment: Minimal 2×2 Factorial (`Factor A × Factor B`)

Freeze a **single** locally normalized architecture (`intermediate`, `sigma_h = 0.040`, `C_target = 0.9858`, `n_trace = 24`, `48` trainable `W_p` weights) at `jitter in {0, 80} ms` on the existing 8 development seeds (`DEV_SEEDS_8 = [2018..2025]`, zero seed expansion):

- **Factor A — Upstream Temporal State Geometry (`z_slow` ITI carry-over):**
  - `A0` (Baseline): Current `z_slow` (`tau_slow in [2.2, 2.8] s`, `40–49%` 2 s ITI carry-over).
  - `A1` (Fixation-delimited fast ITI decay): Apply fast ITI decay (`tau_iti = 0.25 s`, `< 0.04%` carry-over across 2 s ITI) while keeping within-trial `tau_slow in [2.2, 2.8] s`, `n_trace = 24`, and `48` weights identical.
- **Factor B — Downstream `h_pre -> PFC` Information Channel:**
  - `B0` (Baseline): Current rank-2 rectified `err_ab` only (`h_pre_24` hidden from `PFC_E_72`).
  - `B1` (Rate-matched fixed predictive-state projection): Add a fixed, sparse, firing-rate-neutral `h_pre_24 -> PFC` balanced `E/PV` projection alongside `err_ab` (calibrated once pre-run on `0 ms` to keep `PFC_E` within `±10%` of `A0B0`, zero adaptive retuning across seeds/jitters).

| Arm | Factor A (ITI carry-over) | Factor B (`h_pre -> PFC` channel) | Execution |
| --- | --- | --- | --- |
| `A0B0` | Baseline (`45%` carry-over) | Rank-2 rectified `err_ab` only | **Reused from P2 `intermediate`** |
| `A1B0` | Fast ITI decay (`tau_iti = 0.25 s`) | Rank-2 rectified `err_ab` only | **NEW** (`0, 80 ms`, 8 dev seeds) |
| `A0B1` | Baseline (`45%` carry-over) | Rate-matched `h_pre -> PFC` projection | **NEW** (`0, 80 ms`, 8 dev seeds) |
| `A1B1` | Fast ITI decay (`tau_iti = 0.25 s`) | Rate-matched `h_pre -> PFC` projection | **NEW** (`0, 80 ms`, 8 dev seeds) |

*(Only **3 new arms × 2 jitters = 6 cells**, less than half of P2's 14 cells.)*

---

## 3. Frozen Primary Contrasts & 4-Way Decision Matrix

Paired `n = 8` (`df = 7`, reporting mean ± SEM, 95% $t$-CI, and `2018–2021` vs `2022–2025` split) on:
- **Upstream targets:** `h_pre_24` `p3 <-> p4` confusion, `p3_PFC_E_AAAA_M1_minus_M2_hz`, `AAAA_GO`, and `|AAAB_GO - AAAA_GO|` asymmetry.
- **Downstream targets:** `PFC_E_72` 4-way `pos4_acc`, `aaaa_p3_vs_p4_acc`, and Fano MI retention ratio $I_{\text{Fano}}(\text{PFC}) / I_{\text{Fano}}(h_{\text{pre}})$.
- **Resource bounds:** `PFC_E` rate within `±15%` and realized `syn_events_per_trial` within `+10%` of `A0B0`.

| Verdict | Frozen Criterion (95% CI on pooled 8 dev seeds) | Permitted Inference |
| --- | --- | --- |
| `UPSTREAM_DOMINANT` | Main effect `A` reduces `h_pre` `p3 <-> p4` confusion (`CI < -0.05`) and `p3` interference (`CI < -0.5 Hz`) while Main effect `B` CI spans `0` on `PFC_E` decoding | ITI carry-over / `z_slow` saturation is the primary functional bottleneck. |
| `DOWNSTREAM_DOMINANT` | Main effect `B` increases `PFC_E` `pos4_acc` (`CI > +0.08`) and `p3 vs p4` (`CI > +0.05`) while Main effect `A` CI spans `0` on `p3` interference and `AAAA_GO` | Rank-2 rectified `err_ab` channel is the primary temporal-accessibility bottleneck. |
| `JOINT_BOTTLENECK` | Both Main effect `A` (upstream targets) and Main effect `B` (downstream decoding targets) pass their 95% CI criteria | Both upstream `z_slow` carry-over and downstream `err_ab` compression independently limit Fixation-GLO. |
| `INCONCLUSIVE_OR_NEITHER` | Neither `A` nor `B` meets its 95% CI criterion (or rate/cost bounds fail) | Refutes the tested ITI-reset / linear-projection remedies without automatically establishing an untested rival mechanism. |

---

## 4. Single-Pass Execution Receipt (2026-12-17, `jaxfne==0.5.17`)

- **Disposition:** **`INCONCLUSIVE_OR_NEITHER`** (`fixation_glo_p3_bottleneck_dissection_v1.json`, `upstream_hit: true`, `downstream_hit: true`, `rates_within_15pct_of_A0B0: false`, `syn_cost_within_10pct_of_A0B0: false`).
- **Rate/cost bound failure (`B1` rate confound + `A1B0` synaptic-event cost):**
  - `B1` (`h_pre_24 -> PFC` balanced `E/PV` projection) over-drove `PFC_E` to `52.72–53.12 Hz` (`A0B1`) and `45.11–45.71 Hz` (`A1B1`) vs `21.81 Hz` (`A0B0`), violating the `±15%` rate bound and `+10%` synaptic-event bound (`289k–353k` vs `136k`). Consequently, `B1`'s `PFC_E` decoding gains (`0.786–0.933` across `0/80 ms`) are **not** rate-matched.
  - **`A1B0` upstream effect & resource qualification:** Fast ITI decay (`tau_iti = 0.25 s`, `A1B0`) preserved physiological `p4` `PFC_E` (`20.60 Hz` at `0 ms`, `20.85 Hz` at `80 ms`, within `-5.5%` of `A0B0`) while reducing `h_pre_24` `p3 <-> p4` confusion (`0.269 -> 0.156`), halving `p3` interference (`+1.79 -> +0.79 Hz`), nearly doubling `AAAA_GO` (`+2.28 -> +4.46 Hz` at `0 ms`, `+2.06 -> +3.44 Hz` at `80 ms`), and reducing `AAAB - AAAA` asymmetry (`4.62 -> 3.18 Hz`). However, `A1B0` **also** exceeded the `+10%` trial-summed `syn_events_per_trial` bound (`161,157` / `161,517` vs `136,299` / `136,282`, **`+17.75%`**, 95% CI `[+14.69%, +20.81%]`) because resetting `z_slow` across the ITI increases early-slot prediction error. Preserved verbatim with zero retuning.
