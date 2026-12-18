# LANSA-P12 Specification: Endogenous Two-Area Interareal Loop & Superficial Theta Emergence

**Status:** `CLOSED — BOUNDED NEGATIVE ON INVERSION; POSITIVE ON INTERAREAL COHERENCE (Owner Ruling 2026-12-17; see §6)`  
**Date:** `2026-12-17`  
**Execution Authority:** `jaxfne 0.5.17` (`manifests/current_state.json`, wheel digest `c0a21104...`)  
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
   - **Design implication & realized connectivity mapping (Correction A):** Predicted phase-closure frequencies are hypotheses, not established oscillation frequencies; actual dynamics depend on realized loop gain, operating point, and nonlinear saturation. To verify that `req_g_loop = 0.527` maps to physiologically admissible realized connectivity (long-range excitatory drive `~15–25%` of local recurrent excitatory charge), we wire:
     - `FF (V1 S_E -> V4 M_E)`: `p_FF = 0.025` (`~47` syn/cell, `q_AMPA = 2.0 nS`, `tau = 2 ms`).
     - `FB (V4 D_E -> V1 S_SST)`: `p_FB = 0.06` (`~63` syn/cell), split 50/50 charge-conserving `AMPA (2 ms, 1.5 nS)` + `NMDA (50 ms, 0.06 nS)` (total charge `= 3.0 nS * 2 ms`, matching a single physiological `E -> SST` synapse).
     - Stationary baseline Poisson drive is calibrated **once** on `A0_Uncoupled` and held **fixed** across `A1–A4` (zero adaptive parameter retuning).
3. **Non-vacuous dispersed-delay control (Correction B — reconciled single-direction vs. round-trip notation):**
   - For independent per-direction delays $d \sim \text{Bimodal}\{1, 29\}\text{ ms}$ ($\bar{d} = 15\text{ ms}$, half-span $\Delta = 14\text{ ms}$):
     - Single-direction expectation: $|M_{\mathrm{1way}}(f)| = |\mathbb{E}[e^{-i 2\pi f(d - \bar{d})}]| = |\cos(2\pi f \cdot 0.014)|$ (`0.864` at `6 Hz`, `0.187` at `20 Hz`).
     - Round-trip independent product: $|M_{\mathrm{rt}}(f)| = |M_{\mathrm{1way}}(f)|^2 = \cos^2(2\pi f \cdot 0.014)$ (`0.746` at `6 Hz` -> `25.4%` attenuation; `0.035` at `20 Hz` -> `96.5%` attenuation).
   - Narrow physiological jitter ($\sigma_d = 3\text{ ms}$) is **vacuous at theta** (`|M_1way(6 Hz)| = 0.9936`, `0.64%` attenuation); `Uniform[1, 29] ms` per direction gives only `8.95%` round-trip attenuation at `6 Hz`.
   - **Characterization:** Bimodal `{1, 29} ms` is a **deliberately strong mechanistic dispersion intervention** chosen for non-vacuousness at theta, **not** a physiologically representative axonal delay distribution.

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
5. **Explicit 3-regime dynamical classifier (per arm & per seed):**
   - `UNSTABLE_OR_INADMISSIBLE`: any population rate blows up (`E > 25 Hz` or `PV > 80 Hz`), goes silent (`E < 0.2 Hz`), or produces non-finite values.
   - `SELF_SUSTAINED_OSCILLATION`: physiological rates AND sharp narrowband theta peak (`sup_theta_peak_db >= 6.0 dB` AND `coh_V1SE_V4DE_theta >= 0.50`).
   - `SUBCRITICAL_RESONANT_AMPLIFICATION`: physiological rates AND graded theta boost (`sup_theta_peak_db > 0 dB` OR positive paired `A3 - A0` / `A3 - A2` superficial theta power/coherence below self-sustained threshold).
   - `NO_THETA_RESONANCE`: physiological rates, `sup_theta_peak_db <= 0 dB`, and no positive paired `A3` theta enhancement over controls.

---

## 5. Authorization Status

**AUTHORIZED & SEALED (2026-12-17):** Sealed prior to GPU execution under `jaxfne 0.5.17`. Zero adaptive retuning, zero prescribed theta input, and all empirical firewalls preserved.

---

## 6. Observed 3-Seed GPU Results (`jaxfne 0.5.17`)

**Execution provenance (`OBSERVED`):** Full 3-seed GPU sweep (`seeds = [1001, 1002, 1003]`, `jax_backend = gpu`, `jaxfne = 0.5.17`, `digest = c0a211045f95`, `runtime_s = 752.33 s`, `kirchhoff_err = 1.67e-16`, `external_theta_drive = false`, `adaptive_retuning_across_arms = false`) recorded in `results/lansa_divergence/lansa_p12_interareal_theta_v1.json` and `results/lansa_divergence/fig_lansa_p12_interareal_theta.png` (verified by `tests/test_lansa_p12_interareal_theta.py`). Realized `A3` interareal connectivity: `FF = 68,321` edges (`37.7` syn/cell, `ff/local charge = 1.89`), `FB = 7,407` pairs (`69.9` syn/cell, `fb/local charge = 0.77`).

**Dynamical regime classification:** All 15/15 runs (5 arms × 3 seeds) are physiologically stable and classified as **`NO_THETA_RESONANCE`** (zero instability, zero self-sustained oscillation, zero positive narrowband theta bump).

| Arm | `V1 S_E / S_SST` (Hz) | `V4 M_E` (Hz) | `Delta_(th-ab)` (mean ± SEM) | `th_S/D` | `ab_S/D` | `M_sup(th)` | `M_deep(th)` | `pk_db` (dB) | `coh_th` | `coh_ab` |
|---|---|---|---|---|---|---|---|---|---|---|
| `A0_Uncoupled` | `1.77 / 3.78` | `4.38` | `+0.0571 ± 0.0189` | `0.5323` | `0.4685` | `12.01` | `30.91` | `-6.41` | `0.143` | `0.296` |
| `A1_FF_Only` | `1.77 / 3.78` | `4.73` | `+0.0571 ± 0.0189` | `0.5323` | `0.4685` | `12.01` | `30.91` | `-6.41` | `0.198` | `0.328` |
| `A2_MinDelay_Loop` | `1.59 / 5.88` | `4.70` | `-0.1477 ± 0.0232` | `0.4836` | `0.6835` | `12.37` | `34.33` | `-7.66` | `0.416` | `0.372` |
| `A3_PhysDelay_Loop` | `1.59 / 5.89` | `4.70` | `-0.0068 ± 0.0133` | `0.5744` | `0.5803` | `12.74` | `29.03` | `-7.31` | `0.434` | `0.422` |
| `A4_DispersedDelay_Control` | `1.59 / 5.86` | `4.69` | `-0.0394 ± 0.0778` | `0.5552` | `0.6205` | `10.50` | `25.46` | `-8.89` | `0.422` | `0.270` |

**Paired contrasts (`n = 3`, `df = 2`, $t_{0.975,2} = 4.30265$):**
- `A3 - A0` (phys-delay loop vs. uncoupled): `Delta_(th-ab) = -0.0639 ± 0.0320` (`[-0.2015, +0.0736]`, $d_z = -1.15$); `coh_V1SE_V4DE_theta = +0.2912 ± 0.0135` (`[+0.2332, +0.3493]`, $d_z = +12.45$).
- `A3 - A1` (phys-delay loop vs. FF-only): `coh_V1SE_V4DE_theta = +0.2358 ± 0.0103` (`[+0.1917, +0.2799]`, $d_z = +13.28$); `M_deep(th) = -1.88 ± 1.62` (`[-8.85, +5.09]`).
- `A3 - A2` (phys-delay 30 ms vs. min-delay 2 ms): `Delta_(th-ab) = +0.1409 ± 0.0322` (`[+0.0022, +0.2796]`, $d_z = +2.52$); `th_S/D = +0.0908 ± 0.0547` (`[-0.1444, +0.3261]`).
- `A3 - A4` (phys-delay 30 ms vs. bimodal `{1, 29} ms` dispersed): `Delta_(th-ab) = +0.0326 ± 0.0860` (`[-0.3374, +0.4025]`, $d_z = +0.22$); `sup_theta_peak_db = +1.58 ± 0.44 dB` (`[-0.33, +3.49 dB]`, $d_z = +2.06$).

**Scientific verdict (`BOUNDED NEGATIVE ON INVERSION; POSITIVE ON INTERAREAL COHERENCE`):** Closed-loop `V1 <-> V4` SST-mediated negative feedback strongly increases interareal `V1 S_E <-> V4 D_E` theta coherence (`0.143 -> 0.434`, `A3 - A1 = +0.236 [+0.192, +0.280]`), and bimodal `{1, 29} ms` dispersion (`A4`) selectively suppresses interareal alpha/beta coherence (`0.422 -> 0.270`, `-35.9%`) relative to theta (`0.434 -> 0.422`), confirming the analytical dispersion-attenuation prediction. However, `A3` does **not** generate an endogenous narrowband theta bump (`pk_db = -7.31 dB`) or reproduce the empirical superficial theta inversion (`Delta_(th-ab) = -0.0068` vs. `A0 +0.0571` and `PROTO +0.1018`); deep coherent amplification (`M_deep = 29.03`) continues to outpace superficial amplification (`M_sup = 12.74`) by `2.28×`.

### 6.1 Closure (`LANSA-P12`, Owner Ruling 2026-12-17)

`LANSA-P12` is **closed as a qualified negative reconstruction result with positive interareal coordination evidence**. Three phenomena are explicitly separated:
- **Interareal coordination (`POSITIVE`):** `V1 S_E <-> V4 D_E` theta coherence rises from `0.143` (`A0`) / `0.198` (`A1`) to `0.434` (`A3`), with dispersion-selective attenuation of alpha/beta (`-35.9%`) in `A4`.
- **Oscillatory resonance (`NEGATIVE`):** `15/15` runs are `NO_THETA_RESONANCE` (`pk_db = -6.41` to `-8.89 dB`).
- **Laminar spectral organization (`NEGATIVE`):** `A3` does not reproduce superficial theta-over-alpha/beta inversion (`Delta_(th-ab) = -0.0068` vs. `PROTO +0.1018`).
