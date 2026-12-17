# LANSA-P12 Specification: Endogenous Two-Area Interareal Loop & Superficial Theta Emergence

**Status:** `PROPOSED — AWAITING OWNER AUTHORIZATION (NO SPIKING EXECUTION STARTED)`  
**Date:** `2026-12-17`  
**Execution Authority (when authorized):** `jaxfne 0.5.17` (`manifests/current_state.json`, wheel digest `c0a21104...`)  
**Analytical Pre-Qualification Receipt:** `results/lansa_divergence/lansa_p12_loop_theory_v1.json`, `results/lansa_divergence/fig_lansa_p12_loop_theory.png` (verified by `tests/test_lansa_p12_loop_theory.py`)

---

## 1. Scientific Motivation (From `LANSA-P11` §5.1)

`LANSA-P11` (3-seed GPU, 11 local-column arms, zero external theta input) established a bounded negative result: none of the tested local-column mechanisms reproduced the empirical superficial theta-over-alpha/beta inversion (`PROTO Delta_(th-ab) = +0.1018`). Existing-output decomposition (`SPEC_LANSA_P11_SUPERFICIAL_THETA.md` §5.1) showed:
- Observation-operator cancellation is **not** the cause: under independent-cell circular-shift control (`circ`), superficial theta is already dominant (`circ_th_S/D = 1.3205`, `circ_Delta_(th-ab) = +0.0897`; range `1.07–1.98` across all 11 arms).
- Under live local recurrence (`T0`), superficial theta is amplified `10.2×`, but deep theta is amplified `~32.7×` (`3.20×` stronger than superficial), flipping `th_S/D` to `0.4128` while generating no narrowband theta bump (`sup_theta_peak_db = -7.81 dB`).

This motivates testing whether **endogenous two-area delayed corticocortical recurrence** (`V1 <-> V4`, zero prescribed theta input) can selectively enhance superficial theta coherence or shift the superficial-vs.-deep balance.

---

## 2. Analytical Pre-Qualification: Local Transfer Functions & Two-Area Loop Gain/Phase Conditions

Pure linearized analysis (`scripts/analyze_lansa_p12_loop_theory.py`, zero spiking simulations) using exact LANSA AdEx membrane/adaptation constants, Campagnola synaptic kinetics (`AMPA 2 ms`, `PV 4/8 ms`, `SST 15 ms`, `VIP 8 ms`, optional `NMDA 50–100 ms`), Chen 2023 counts, and Allen V1 connectivity audited across subcritical column gains $\kappa \in \{0.3, 0.6, 0.9\}$ yields three decisive constraints:

1. **Conduction delay alone does NOT select theta:**
   - At physiological round-trip interareal delay $D_{\mathrm{rt}} = 30\text{ ms}$ ($d_{\mathrm{FF}} = d_{\mathrm{FB}} = 15\text{ ms}$), a **fast AMPA-only positive-feedback loop** (`V1 S_E -> V4 M_E`, `V4 D_E -> V1 S_E`, phase condition $\Phi = 2\pi$) resonates at **`22.04 Hz`** (beta, NOT theta; `21.77 Hz` even with 50/50 AMPA+NMDA `100 ms` because fast AMPA dominates the $2\pi$ crossing).
2. **Physiologically admissible delays + net-inhibitory / slow-SST feedback plausibly support theta (`4–8 Hz`):**
   - For **net-inhibitory feedback** (`V4 D_E -> V1 S_SST -> V1 S_E`, phase condition $\Phi = \pi$):
     - Fast AMPA onto `S_SST` ($\tau_{\mathrm{SST}} = 15\text{ ms}$) at $D_{\mathrm{rt}} = 30\text{ ms}$: $f_{\mathrm{res}} = \mathbf{8.06\text{ Hz}}$ ($\phi_{\mathrm{col+syn}} = 93.0^\circ$, $\phi_{\mathrm{delay}} = 87.0^\circ$, `req_g_loop = 0.330`).
     - 50/50 AMPA+NMDA (`50 ms`) onto `S_SST` at $D_{\mathrm{rt}} = 30\text{ ms}$: $f_{\mathrm{res}} = \mathbf{7.54\text{ Hz}}$ (`req_g_loop = 0.527`); at $D_{\mathrm{rt}} = 40\text{ ms}$: $f_{\mathrm{res}} = \mathbf{6.74\text{ Hz}}$ (`req_g_loop = 0.513`).
     - 50/50 AMPA+NMDA (`100 ms`) onto `S_SST` at $D_{\mathrm{rt}} = 30\text{ ms}$: $f_{\mathrm{res}} = \mathbf{7.73\text{ Hz}}$.
   - **Design implication:** Testing only fast excitatory `V4 D_E -> V1 S_E` feedback would test an alpha/beta loop, not a theta loop. The physiological-delay recurrence arm (`A3`) must target `V1 S_SST` (disynaptic net-inhibitory feedback with 50/50 AMPA+NMDA `50 ms` kinetics, `D_rt = 30 ms`), where the analytical phase budget lands squarely in theta (`7.54 Hz`).
3. **Non-vacuous dispersed-delay control (`|M_disp(f)| = |E[exp(-i w (d - d_bar))]|`):**
   - Narrow physiological jitter ($\sigma_d = 3\text{ ms}$) is **vacuous at theta** (`|M_disp(6 Hz)| = 0.9936`, only `0.64%` attenuation).
   - Uniform `U[1, 29] ms` per direction (RT mean `30 ms`) gives only `8.95%` attenuation at `6 Hz` (`68.8%` at `20 Hz`).
   - **Selected non-vacuous control:** **50/50 Bimodal `{1, 29} ms` per direction** (exact matched mean `15 ms` per direction, RT mean `30 ms`), which delivers **`25.4%` attenuation at `6 Hz`** (`|M_disp| = 0.746`) and **`96.5%` attenuation at `20 Hz`** (`|M_disp| = 0.035`), cleanly separating phase-locked delay resonance from mean-delay/weight effects.

---

## 3. Revised Minimal 5-Arm Protocol (2 Areas × 5,000 Neurons, `n = 3` Paired Seeds, Rate-Matched)

All arms preserve **zero prescribed theta input**, `jaxfne 0.5.17` GPU provenance (with `envbind.PROBE` digest verification), Kirchhoff conservation (`< 1e-12`), and empirical firewalls (`seed 2026`, OGLO, `media-2.xlsx`).

| Arm | Coupling (`V1 <-> V4`) | Interareal Delay | Role / Hypothesis Tested |
|---|---|---|---|
| `A0_Uncoupled` | `g_FF = 0, g_FB = 0` | — | Isolated 2-column baseline (reproduces `LANSA-P11 T0` in `V1`). |
| `A1_FF_Only` | `g_FF > 0, g_FB = 0` (`V1 S_E -> V4 M_E`) | `d_FF = 15 ms` | Feedforward-only control: separates unidirectional FF drive from closed-loop recurrence. |
| `A2_MinDelay_Loop` | `g_FF > 0, g_FB > 0` (`V4 D_E -> V1 S_SST`, 50/50 AMPA+NMDA `50 ms`) | `d_FF = d_FB = 1 ms` (`D_rt = 2 ms`) | Minimal-delay recurrence: tests whether interareal coupling without physiological delay shifts theta/alpha-beta. |
| `A3_PhysDelay_Loop` | Same weights & kinetics as `A2` | `d_FF = d_FB = 15 ms` (`D_rt = 30 ms`) | Primary test: physiological-delay net-inhibitory loop (`f_res = 7.54 Hz` analytically). |
| `A4_DispersedDelay_Control` | Same weights & kinetics as `A3` | Per-edge 50/50 Bimodal `{1, 29} ms` per direction (RT mean `30 ms`) | Non-vacuous dispersed-delay control (`25.4%` attenuation at `6 Hz`, `96.5%` at `20 Hz`). |

---

## 4. Required Readouts & Falsification Criteria

To prevent conflating superficial enhancement with deep suppression or alpha/beta shifts, every arm and every seed (`per_seed` arrays persisted in JSON!) must report:
1. **Separate superficial vs. deep absolute power & coherent amplification:**
   - `sup_theta_raw`, `deep_theta_raw`, `sup_theta_self`, `deep_theta_self`, `M_sup_theta = sup_theta_raw / sup_theta_self`, `M_deep_theta = deep_theta_raw / deep_theta_self` (and identical decomposition for alpha/beta `10–30 Hz`).
2. **Ratio & inversion metrics:** `th_S/D`, `ab_S/D`, `Delta_(th-ab) = log10(th_S/D) - log10(ab_S/D)`, `r_th`, `r_ab`, `r_gm40`, `SSIM_100`.
3. **Endogenous oscillation & interareal phase-locking:** `sup_theta_peak_db` (positive narrowband bump vs. aperiodic baseline), `V1 S_E <-> V4 D_E` interareal theta & alpha/beta coherence and phase lag.
4. **Paired contrasts (`n = 3`, `df = 2`):** `A3 - A0`, `A3 - A1` (recurrence vs. FF-only), `A3 - A2` (physiological vs. minimal delay), and `A3 - A4` (phase-locked vs. non-vacuous dispersed delay).

---

## 5. Authorization Status

**HOLD:** No GPU simulation script has been executed. Awaiting Hamm's explicit authorization to implement and run `scripts/run_lansa_p12_interareal_theta.py`.
