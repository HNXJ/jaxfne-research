# Pre-Sealed Specification: P1-B Mechanistic Resolution (LANSA Dipole Closure & Fixation-GLO Spiking Emergence)

- **Date:** 2026-12-14
- **Baseline:** `2d1127c` (`origin/dev`)
- **Hard Locks:** `seed 2026` strictly untouched (`assert int(seed) != 2026`); `G-FIXATION-OGLO` execution & omission tokens (`X`, `STIMULUS_OMITTED`) strictly forbidden; `k_v = 0.0` on all non-oracle motor arms; zero edits to `paper/`, `jomission/paradigm/spec.py`, `conditions.py`, or pre-existing sealed artifacts.

---

## 1. LANSA P1-B: Thick-Tufted `L_D = 0.85 mm` Joint Spiking + Physical LFP Dissection

- **Script:** `scripts/run_lansa_p1b_lfp_dipole_resolution.py`
- **Output:** `results/lansa_divergence/lansa_p1b_lfp_dipole_resolution_v1.json`
- **Physical Hypotheses (Three Kirchhoff-Conserving Factors, `max_kirchhoff_err < 1e-12`):**
  1. **Factor A — Electrode Referencing & CSD:** Evaluate `P_comp_real_chen2023` under (a) unipolar (`inf`), (b) guide-tube reference (`z_ref = -0.80 mm`), (c) pia reference (`z_ref = -0.55 mm`), and (d) 1D second-spatial-derivative CSD (`-d^2V/dz^2`).
  2. **Factor B — *In Vivo* High-Conductance / `I_h` Membrane Conductance:** Compare *in vitro* passive `rm = 20 kOhm*cm^2` against *in vivo* / HCN (`I_h`) membrane resistivity (`rm_D = 5.0 kOhm*cm^2`, `rm_S = 10.0 kOhm*cm^2`, `rm_M = 10.0 kOhm*cm^2`) on full `L_D = 0.85 mm` thick-tufted morphology.
  3. **Factor C — Laminar-Specific Circuit Separation (`U4_LaminarSeparated_Macaque` vs. `U2_LayerSpecific_Campagnola`, `n = 8` seeds `[0..7]`):**
     - `D_E -> D_E` scaled `3.0x` (`tau_PV_D = 8.0 ms`, `tau_SST = 14.0 ms`),
     - `S_E -> S_E` kept at `1.0x` (preventing spurious superficial α/β),
     - `M_E -> S_E` scaled `2.5x`, `M_E -> M_E` `1.5x` (`tau_PV_S = 4.0 ms`, `tau_PV_M = 4.0 ms`),
     - Rate-calibrated to Herrera/Siegle target firing rates without spectral optimization.
- **2×2 Factorial & Ephaptic Extension:** Evaluate `(Circuit: U2 vs U4) x (Cable rm: in_vitro 20 vs in_vivo_Ih 5/10)` across all 4 referencing modes + `M_eff = 500`. If `U4` improves joint spiking + physical LFP over `U2`, run acute (`fixed_alpha0`) vs. independently rate-calibrated (`recalibrated_per_alpha`) ephaptic sweeps (`alpha_eph in {0.0, 0.25, 0.5, 0.75, 1.0}`, `n = 5` seeds `[0..4]`) + matched phase-randomized surrogate (`alpha = 1.0`) + de-confounded `W_Int_1200ms_randPhi` F1 decoding (`n = 20` trials/class) with Holm-corrected sign-flip tests.
- **Stop Rules:** `mean_E_rate_hz <= 0` or `> 50 Hz`, non-finite values, or `max_kirchhoff_err >= 1e-12`.

---

## 2. Fixation GLO P1-B: GPU-Vectorized Spiking LIF Emergent Sequence-Context & Latency Crossover

- **Script:** `scripts/run_fixation_glo_p1b_spiking_emergent.py`
- **Output:** `results/fixation_boat/fixation_glo_p1b_spiking_emergent_v1.json`
- **Biophysical Spiking 2-Area Circuit (`dt = 1 ms` in JAX `jax.lax.scan`, `n = 8` dev seeds `[2018..2025]`):**
  - Conductance-based LIF (`V_rest = -70 mV`, `V_th = -50 mV`, `V_reset = -65 mV`, `2 ms` refractory, `tau_AMPA = 5 ms`, `tau_PV = 5 ms`, `tau_SST = 12 ms`, `tau_NMDA = 100 ms`): `V1 [80 E, 16 PV, 16 SST]` ↔ `H [80 E, 16 PV, 16 SST]`.
  - LGN drive (`45°/135°`, `0.8` contrast, `2 Hz`) + cortical STD (`U_std = 0.35`, `tau_rec = 650 ms`) + **`1,500 ms` blank ITI** between trials (natural biophysical STD recovery eliminating the `main-ctrl` `x_std` offset).
  - Unassigned `H` slow sequence basis (`24` units, `tau_slow in [0.45, 1.15] s`, localized tuning `theta_h in [0.20, 0.95]`, `sigma = 0.12`), local presynaptically-gated predictive transition plasticity `W_pred`, sparse (`~20%`) unassigned mismatch excitation into `H_E`, and sparse `80 ms` delayed spiking top-down feedback `W_fb: H_E -> V1_E`.
- **Dual-Protocol, Latency Crossover & Anti-Confound Battery (`seed 2026` locked, zero omissions):**
  1. `westerberg_xiong_500ms` & `canonical_531ms`: Habituation (`80` `xxxy`) -> Main (`80` `80% xxxy / 20% xxxx`) vs. stationary Control (`80` hab + `60` test `50% xxxx / 50% yyyy`); `(P4 - P3)_main vs. (P4 - P3)_ctrl` cluster-permutation tests (`p < 0.05`), `%` selective units, and per-unit onset latencies testing feedforward LO (`V1 < H`) vs. feedback GO (`H < V1`).
  2. De-confounded `8x8` counterbalanced reversal (`canonical_531ms`): `M2_spiking_emergent` vs. rate-matched static `M3c` vs. `FB_ablated (W_fb = 0)` on matched-history GO, `tr_SD < 10 Hz`, one-trial-back `prev_P4 == A/B`, odd→even CV, de-confounded cross-stimulus oddball CV, and `V1_late_GO` double dissociation.
  3. ED Fig. 7 LO deviance scaling (`100% / 80% / 12.5%`) & zero-leakage `T2` active fixation check (`k_v = 0.0`).
