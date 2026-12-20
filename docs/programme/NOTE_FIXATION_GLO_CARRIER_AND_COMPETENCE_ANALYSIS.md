# Fixation-GLO: Forensic Dissection of Autonomous Functional Competence and Carrier Dynamics

- **Date:** `2026-12-20`
- **Evidence Base (Zero-Simulation Forensic Audit):**
  - `results/fixation_boat/fixation_glo_phase7_fable_p0_v1.json` (Parts 1–4, `DEV_SEEDS_8 = [2018..2025]`, `k_v = 0.0`, zero omissions)
  - `results/fixation_boat/fixation_glo_p3_bottleneck_dissection_v1.json` (`jaxfne==0.5.17`, `verdict = INCONCLUSIVE_OR_NEITHER`)
  - `results/fixation_boat/fixation_glo_p2_multiscale_rf_v1.json` (`jaxfne==0.5.17`)
- **Hard Holds Preserved:** `seed 2026` strictly locked, `OGLO` omission firewall intact (`zero omissions`), `k_v = 0.0` on all neural motor arms, `zero_u_ab_oracle_in_pfc = true`.

---

## 1. Finding A-F1: Why Constant-Carrier `U3c` Beat Plastic `U2` in `phase7` (`0.734` vs `0.378`)

Direct inspection of `scripts/run_fixation_glo_phase7_fable_p0_controls.py` (`_causal_online_readout`, lines 919–929) identifies an exact architectural confound in the `phase7` Part 1 readout:
```python
s_est = 0.92 * s_est + 0.08 * (p4_dir * raw[ti])
sig[ti] = tanh(0.35 * copysign(1.0, s_est) * raw[ti])
```
- **For `U3c_Constant_Carrier_SameReadout` (`raw[ti] == 1.0`):** `s_est` reduces algebraically to a **noiseless 1-DOF exponential moving average (leaky integrator) of `p4_dir`**, which tracks the `ep1` (80% AAAB) $\leftrightarrow$ `ep2` (80% AAAA) block polarity directly and outputs a clean sign-switched predictive pulse.
- **For `U2_Plastic_RNN_PostDecoder` (`raw[ti] = d3_mean[ti] - mean(d3_mean[:10])`):** `raw[ti]` is a noisy, zero-centered scalar population firing rate. Multiplying `p4_dir * raw[ti]` cancels whenever `raw[ti]` fluctuates across zero, corrupting `s_est` and injecting trial-to-trial common-mode rate variance into `act[:, 0]`.
- **Scientific consequence:** `phase7` Part 1 did **not** yet separate neural sequence processing from a 1-DOF online leaky integrator. A valid test of carrier dynamics vs generalizable information processing must remove `s_est` entirely and route the endogenous neural predictive differential (`pred_chB - pred_chA` from `W_p @ h_pre` in `PFC`) directly into the motor loop, while evaluating the 1-DOF leaky integrator (`M2`) and a true constant DC carrier (`M1`, no learner) as separate matched comparators.

---

## 2. Finding A-F2: Why Spiking Active Fixation (`C4`) Stalls at `0.499–0.830` vs `C2` (`1.000`)

In `fixation_glo_phase7_fable_p0_v1.json` (Part 3 ladder, `n=8` seeds $\times$ `200` trials, `k_v = 0.0`):
- `C2_Causal_Filtered_PD` achieves `1.000` valid fixation across all 5 plant regimes (`beta=0.50, 0.05, 0.00, m=2.0, d=40ms`).
- `C4_Frozen_Spiking_ON_OFF` achieves `0.830` (`beta=0.50`), `0.564` (`beta=0.05`), `0.534` (`beta=0.00`), `0.499` (`m=2.0`), and `0.611` (`d=40ms`).

Three separable physical mechanisms explain this gap:
1. **Weight asymmetry & recruitment-offset DC bias:** `W_t2` has asymmetric opponent columns and non-zero `RECRUIT_OFFSETS`, producing a non-zero describing-function DC bias (`C4_Symmetrized` was measured in Part 2 describing function, not in the Part 3 closed-loop ladder).
2. **20 ms boxcar spike-count quantization:** With only `5` LIF neurons per motor pool and `DT_S = 0.020 s`, a single spike changes the decoded pool rate by `1 / (5 * 0.020) = 10.0 Hz`, corresponding to a discrete torque quantum of `F0_DECODER * 10 / 60` per spike.
3. **Lack of continuous postsynaptic conductance filtering:** Decoding raw 20 ms spike counts introduces staircase quantization noise into the derivative (ON/OFF) channel, degrading damping in low-friction (`beta=0.00`) and high-inertia (`m=2.0`) regimes.

---

## 3. Finding A-F3: `P3` Bottleneck Dissection Disposition

In `fixation_glo_p3_bottleneck_dissection_v1.json` (`verdict = INCONCLUSIVE_OR_NEITHER`):
- `A1B0` (fast ITI decay `tau_iti = 0.25 s`) kept `PFC_E` physiological (`20.60 Hz` vs `21.81 Hz`, `-5.5%`), halved `p3` interference (`+1.79 -> +0.79 Hz`), and nearly doubled `AAAA_GO` (`+2.28 -> +4.46 Hz`), failing only the `+10%` trial-summed `syn_events` bound (`+15.9%` to `+17.8%`) due to early-slot prediction reset.
- `A0B1` / `A1B1` over-drove `PFC_E` (`45–53 Hz`) because `g_h_pfc_e / g_h_pfc_pv` were uncalibrated.

---

## 4. Discriminating Hypotheses Tested in `P4` (`glo_p4_carrier_and_competence.py`)

- **H-A1 (Dynamical Stabilization):** Symmetrizing `W_t2` (`C4a`), adding biophysical postsynaptic exponential conductance filtering (`C4b`, $\tau_{\mathrm{syn}} = 15\text{ ms}$, `k_v = 0.0`), and scaling motor pool size (`C4c`, `20` neurons/pool at matched per-neuron rates) will progressively close the gap between spiking active fixation and deterministic `C3`/`C2` without any velocity oracle.
- **H-A2 (Common-Mode vs Carrier vs Generalizable Information Processing):** Removing `s_est` completely, a pure constant carrier (`M1`) will help one block and hurt the reversed block symmetrically (net balanced gain $\approx 0$); static 3-area `PFC` (`M4`) isolates unlearned carrier dynamics; plastic 3-area `PFC` (`M5`/`M5a`, `zero_u_ab_oracle_in_pfc=True`) will track both `ep1` and `ep2` reversals and generalize under `80 ms` timing jitter, while direct comparison against the matched 1-DOF leaky tracker (`M2`) will honestly quantify where neural sequence dynamics match, beat, or trail a simpler non-neural controller.

---

## 5. Observed `P4` Results (`results/fixation_boat/fixation_glo_p4_carrier_and_competence_v1.json`)

Executed on `2026-12-20` (`n = 8` development seeds `DEV_SEEDS_8 = [2018..2025]`, `seed_2026_locked = true`, `zero_omissions_verified = true`, `k_v_neural_arms = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`, `241.04 s`):

### Part A — Autonomous Spiking Active Fixation Competence (`200` trials/seed, `k_v = 0.0`)
| Regime | `C2` (Filtered PD) | `C4_Legacy` | `C4a_Sym` | `C4b_Syn` | `C4c_Pop20` | Scientific Finding |
| --- | --- | --- | --- | --- | --- | --- |
| `beta=0.50, m=1.0, d=0ms` | `1.000` | `0.133` | `0.751` | `0.789` | `0.793` | Symmetrizing `W_t2` + zeroing `RECRUIT_OFFSETS` lifts competence `+61.8 pp`; $\tau_{\mathrm{syn}}=15\text{ ms}$ adds `+3.8 pp`. |
| `beta=0.15, m=1.0, d=40ms` | `1.000` | `0.000` | `0.186` | `0.172` | `0.180` | Partial recovery (`+18.0 pp`), still far below `C2`. |
| `beta=0.05 / 0.00 / m=2.0` | `1.000` | `0.000` | `0.001–0.022` | `0.001–0.015` | `0.001–0.018` | **Honest negative boundary:** symmetrization, synaptic filtering, and 4x pool scaling do not overcome low-damping/high-inertia derivative-gain shortfall of frozen `W_t2`. |

### Part B — Carrier Dynamics vs Common-Mode Modulation vs Generalizable Information Processing (`p4 = 22`, `ep12`, `s_est`-free)
| Arm | `ep12` Valid Rate | Scientific Attribution |
| --- | --- | --- |
| `M0_Reactive_Only` | `0.000` | Pure dynamical stabilization baseline. |
| `M4_Static_3Area_PFC` | `0.000` | Unplastic 3-area spiking carrier dynamics carry zero predictive context. |
| `M1_Constant_Carrier_NoLearner` | `0.487` | Pure common-mode DC bias helps one block and hurts the reversed block symmetrically (~50% chance). |
| `M5_Plastic_3Area_PFC_A0_0ms` | `0.641` | Endogenous plastic `PFC` (`W_p @ h_pre`, zero `s_est`) beats `M1` (`+15.4 pp`) and `M4` (`+64.1 pp`). |
| `M5a_Plastic_3Area_PFC_A1_0ms` | `0.659` | Fast ITI decay (`tau_iti=0.25 s`) further improves valid rate (`+17.2 pp` over `M1`, `+65.9 pp` over `M4`). |
| `M5a_Plastic_3Area_PFC_A1_80ms` | `0.652` | Generalizes across `80 ms` timing jitter with minimal loss (`-0.7 pp`). |
| `M2_Simple_1DOF_LeakyTracker` | `0.677` | **Honest comparator result:** the simpler matched 1-DOF non-neural leaky tracker still slightly edges out `M5a` (`+1.8 pp`) on stationary block-polarity tracking. |

