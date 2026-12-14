# Pre-Execution Specification: Phase 8 Functional Mechanistic Discrimination (P0–P3)

- **Date:** 2026-12-14
- **Goals:** `G-LANSA`, `G-FIXATION-GLO` (`G-FIXATION-OGLO` and `seed 2026` strictly locked; zero omissions; `k_v = 0.0` for all non-oracle motor controllers)
- **Status:** Pre-sealed specification (committed before any Phase 8 simulation execution)
- **Multiplicity Policy:** Holm–Bonferroni FWER control ($\alpha = 0.05$) within each prespecified inferential family. Report paired $t$, exact two-sided sign-flip $p_{\mathrm{sf}}$, two-sided Wilcoxon signed-rank $p_W$, and Holm-adjusted $p_{\mathrm{Holm}}$.

---

## 1. P0 — Fractional-Cycle Causality for Negative Held-Out $d'$
- **Output:** `results/lansa_divergence/lansa_phase8_p0_p3_window_and_ephaptic_v1.json` (`part_p0_window_causality`)
- **Script:** `scripts/run_lansa_phase8_p0_p3_window_and_ephaptic.py`
- **Substrate:** Frozen `spec_h3` ($\alpha_{\mathrm{eph}} = 0.0$, $C = 0.15$, $f_t = 2.0\text{ Hz}$, $n = 30$ trials/class, strictly disjoint train keys `0..29` / test keys `30..59`).
- **Protocols (5 arms):**
  1. `W_P7_800ms_phi0`: `[200, 800] ms` ($1.2$ cycles, $\phi = 0$)
  2. `W_P7_800ms_phiPi`: `[200, 800] ms` ($1.2$ cycles, $\phi = \pi$) — causal sign-flip test
  3. `W_Int_700ms_phi0`: `[200, 700] ms` ($1.0$ cycle, $\phi = 0$) — integer-cycle DC cancellation
  4. `W_Int_1200ms_phi0`: `[200, 1200] ms` ($2.0$ cycles, $\phi = 0$) — 2-cycle replication
  5. `W_Int_1200ms_randPhi`: `[200, 1200] ms` ($2.0$ cycles, deterministic per-trial $\phi \sim U[0, 2\pi)$) — phase-invariant integer-cycle control
- **Readouts:**
  - **Primary (frozen untrained DC decoder):** $w_{\mathrm{ori}} = \cos(2\theta_{\mathrm{pref}})$ on mean firing rate, never flipped or converted to $|d'|$ post-hoc.
  - **Secondary 1 (phase-invariant $2\text{ Hz}$ quadrature F1):** $|2\,\langle r_i(t) e^{-i 2\pi f_t t}\rangle_t|$ projected onto $w_{\mathrm{ori}}$.
  - **Secondary 2 (train-fitted ridge linear readout):** $L_2$-regularized ($\lambda = 1.0$) weights fitted strictly on train trials `0..29` and evaluated on test trials `30..59`.
- **Causal Adjudication Rule:** Fractional-cycle DC bias is confirmed causal iff `W_P7_800ms_phi0` yields $d' < -0.5$, `W_P7_800ms_phiPi` flips sign to $d' > +0.5$, and integer-cycle `W_Int_700ms_phi0` / `W_Int_1200ms_phi0` eliminates the negative inversion.

---

## 2. P1 — Complete $2\times 2$ AMPA Kinetics $\times$ Conductance Factorial under Matched $12/8\text{ ms}$ Inhibition
- **Output:** `results/lansa_divergence/lansa_phase8_p1_ampa_2x2_matched12_8_v1.json`
- **Script:** `scripts/run_lansa_phase8_p1_ampa_2x2_matched12_8.py`
- **Substrate:** Strictly matched $(\tau_{\mathrm{PV}}, \tau_{\mathrm{SST}}, \tau_{\mathrm{VIP}}, \tau_{\mathrm{ext}}) = (5.0, 12.0, 8.0, 2.0)\text{ ms}$, $w_{DD,\mathrm{scale}} = 1.8$, $\alpha_{\mathrm{eph}} = 1.0$, independent spontaneous rate calibration (`_calibrate_spontaneous_rates_p6`), $n = 8$ seeds `[0..7]`, `20` rate-matched Poisson + `20` $25\text{ ms}$-jitter surrogates/seed, plus LFP `P0_r_ab`, `P2_r_ab`, `P2_r_gm40`.
- **Four Factorial Arms:**
  1. `A00_Matched12_8`: $\tau_{\mathrm{AMPA}} = 2.0\text{ ms}$, $w_{\mathrm{exc}} \times 1.0$
  2. `A01_Matched12_8`: $\tau_{\mathrm{AMPA}} = 6.0\text{ ms}$, $w_{\mathrm{exc}} \times 0.344504$ (area-preserving)
  3. `A10_Matched12_8`: $\tau_{\mathrm{AMPA}} = 2.0\text{ ms}$, $w_{\mathrm{exc}} \times 2.902723$ ($R_A$-matched conductance)
  4. `A11_Matched12_8`: $\tau_{\mathrm{AMPA}} = 6.0\text{ ms}$, $w_{\mathrm{exc}} \times 1.0$ (compound)
- **Orthogonal Contrasts:** `Conductance_Main` $= \frac{1}{2}[(A_{10}-A_{00}) + (A_{11}-A_{01})]$, `Kinetics_Main` $= \frac{1}{2}[(A_{01}-A_{00}) + (A_{11}-A_{10})]$, `Interaction` $= (A_{11}-A_{10}) - (A_{01}-A_{00})$.
- **Inferential Families (Holm $\alpha=0.05$):** (i) 5-metric spiking family (`band_specificity_crossover_poisson`, `rate_norm_D_over_S_ab`, `jitter_norm_D_over_S_ab`, `rate_norm_M_over_D_gm`, `raw_D_over_S_ab`) per orthogonal contrast; (ii) LFP family (`P0_r_ab`, `P2_r_ab`, `P2_r_gm40`).
- **Parity Check:** `A01_Matched12_8` and `A10_Matched12_8` spiking summaries must match sealed `lansa_phase7b_matched_kinetics_ampa_v1.json` to $< 10^{-12}$.

---

## 3. P2 — Spectral Organization $\to$ Functional Performance Bridge
- **Output:** `results/lansa_divergence/programme_phase8_p2_spectral_function_bridge_v1.json`
- **Script:** `scripts/run_programme_phase8_p2_spectral_function_bridge.py`
- **Endpoint A (LANSA Sensory Decoding across 5 Rate-Matched Circuits):**
  - Arms: `A00_Matched12_8`, `A01_Matched12_8`, `A10_Matched12_8`, `A11_Matched12_8`, plus `PV_Attenuated_0p5x_Matched12_8` ($0.5\times$ PV$\to$E weight, rate-recalibrated).
  - Metrics: $n = 8$ seed spectral metrics (`rate_norm_D_over_S_ab`, `rate_norm_M_over_D_gm`, `band_specificity_crossover_poisson`) paired against de-confounded `W_Int_1200ms_randPhi` $C=0.15$ orientation discrimination (`n=30` trials/class; quadrature F1 + train-fit ridge readouts). Spearman $\rho$, exact permutation $p$, and Holm $p_{\mathrm{Holm}}$.
- **Endpoint B (Fixation-GLO Downstream Sequence & Closed-Loop Motor Bridge, $n = 8$ dev seeds `[2018..2025]`):**
  - Four rate-matched V1 perturbations: `V1_Baseline`, `V1_ExcRec_2p9x`, `V1_PV_Attenuated_0p5x`, `V1_Uncoupled_RateMatched`.
  - Metrics: V1 spectral excess ($\gamma$ and $\alpha/\beta$ vs. Poisson), V1 Fano, matched `V1_E` rate; downstream `H_seq`/`H_err` global-oddball contrasts (`P1_Main_GLO`, `P3_Context_Reversal`); and closed-loop fixation (`U2s` honest spiking-pool projection vs. `U3a` shuffled and `U3c` constant-carrier controls, $k_v=0.0$, zero omissions). Paired $p_{\mathrm{sf}}$, $p_W$, and Holm $p_{\mathrm{Holm}}$ vs. `V1_Baseline`.

---

## 4. P3 — Graded Ephaptic Sweep on Frozen Reference Circuit
- **Output:** `results/lansa_divergence/lansa_phase8_p0_p3_window_and_ephaptic_v1.json` (`part_p3_graded_ephaptic_sweep`)
- **Protocol:** De-confounded `W_Int_1200ms_randPhi` ($C = 0.15$, $n = 30$ trials/class) + $n = 8$ seed `0.8`-contrast spectral metrics across $\alpha_{\mathrm{eph}} \in \{0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 18.10\}$ plus active phase-randomized surrogates at $\alpha_{\mathrm{eph}} = 1.0$ and $18.10$.
- **Estimands:** Held-out $d'$ (DC, quadrature F1, train-fit ridge), `mean_E_rate_hz`, `E_rms_mV_per_mm`, `dV_eph_rms_mV`, `raw_D_over_S_ab`, `rate_norm_D_over_S_ab`, `rate_norm_M_over_D_gm`, `band_specificity_crossover_poisson`, with Holm-adjusted contrasts vs. $\alpha_{\mathrm{eph}} = 0.0$.

---

## 5. STOP Rules
Abort before full execution if any `--smoke` check exhibits NaN/Inf, zero spikes, runaway E firing ($> 50\text{ Hz}$), or any lock/firewall violation.
