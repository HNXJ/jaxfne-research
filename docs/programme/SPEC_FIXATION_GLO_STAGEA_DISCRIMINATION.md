# Pre-Registered Specification: Fixation-GLO Stage A Discriminating Experiments

- **Protocol ID:** `FIXATION-GLO-STAGEA-V1`
- **Baseline SHA:** `4fb2dc6035a9817bac1c4ce1cffd7517d707b41b` (`HNXJ/jaxfne-research@dev`)
- **Execution Authority:** `jaxfne==0.5.17`
- **Development Seeds (ONLY):** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` (`n = 8`, `df = 7`)
- **Hard Firewalls (Non-Negotiable):**
  - `seed_2026_executed = false` (`held_out_seed_2026_untouched = true`)
  - `zero_omissions_verified = true` (`oglo_omission_firewall_intact = true`)
  - `k_v_neural_arms = 0.0` (strictly zero velocity oracle on all non-oracle arms)
  - All prior failures (`phase6` Part B1 `strict_even_pop_cv = -0.026`, `phase7` `U2 = 0.378 < U3c = 0.734`, `C4 = 0.499` at `m=2.0`, `p2` `T2 = 0.2`) are preserved verbatim.
  - Changes to force/position noise and acquisition grace periods are treated as **distinct experimental factors**, never silently substituted.

---

## Module 1 — Carrier-Free & Information-Matched Readout Controls (`p4 = 22.0`, `8 seeds × 240 trials`)

### Question
Does plastic `M2` `D3` neural activity provide any genuine, carrier-free anticipatory motor advantage over within-epoch shuffled `M2`, static `M3c`, or a constant carrier once the online `p4_dir` sign-alignment carrier (`s_est`) is removed?

### Arms
- **Preserved Reference Arms (exact `phase7` reproduction):** `U0` (no context), `U1` (ideal observer), `U2` (`M2` + online `s_est`), `U3a` (within-epoch shuffle), `U3b` (static `M3c` + `s_est`), `U3c` (constant carrier `raw ≡ 1` + `s_est`).
- **Carrier-Free Fixed-Polarity Arms (`s_est ≡ +1`, zero online `p4_dir` feedback):** `U2_CF_FixedSign`, `U3a_CF_FixedSign`, `U3b_CF_FixedSign`, `U3c_CF_FixedSign`.
- **Carrier-Free Information-Matched Population Linear CV Arms (strictly odd-trial ridge/linear readout on `n_re`-dim `D3` vector evaluated on held-out even trials, zero online `p4_dir` leak):** `U2_CF_PopLinearCV`, `U3a_CF_PopLinearCV` (within-epoch shuffled), `U3b_CF_PopLinearCV` (static `M3c`).

### Frozen Estimands & Acceptance / Stopping Rules
- **Estimands:** `valid_rate`, `std_peak_mean`, `odd_peak_mean`, trial-wise directional accuracy `P(sgn(ctx) == p4_dir)`, single-trial ROC-AUC, and paired contrasts (`U2_CF - U3a_CF`, `U2_CF - U3b_CF`, `U2_CF - U3c_CF`) with nominal 95% $t$-CI ($\mathrm{df}=7$) and exact sign-flip $p_{\mathrm{sf}}$.
- **Pass Criterion (Genuine Carrier-Free Utilization):** `U3c_CF_FixedSign` collapses to `U0` (valid rate `< 0.05` or `|U3c_CF - U0| < 0.05`), AND `U2_CF` exceeds both `U3a_CF` and `U3b_CF` (`p_sf < 0.05`, 95% CI `> 0`) with `std_peak_mean(U2_CF) < std_peak_mean(U0)`.
- **Falsification / Routing Rule:** If `U2_CF ≈ U3a_CF ≈ U3b_CF` (`p_sf >= 0.05` or CI spans zero), conclude `M2` `D3` carries no usable carrier-free anticipatory motor signal and route Stage B to an architectural repair (variance-stabilized plasticity and/or 3-area `PFC` predictive-basis readout).

---

## Module 2 — Tonic-Biased Opponent Control, Describing Function, Phase-Margin & Distinct-Factor `2×2` `p2` Dissection

### Question
Is the closed-loop degradation of spiking ON/OFF control (`C4/C5` dropping from `0.833–1.000` at $\beta=0.50, d=0\text{ ms}$ to `0.400–0.533` at $\beta\le 0.10, m=2.0, d=40\text{ ms}$) caused by sub-threshold dead-zone + insufficient derivative gain/phase margin in `W_t2`, and how do position-vs-force noise and zero-grace-vs-settle-window separately contribute to `p2` `T2`'s `0.2` rate?

### Sub-Experiments
- **2a. Open-Loop Describing Function (`f ∈ {0.5, 1.0, 2.0, 4.0} Hz`, `A ∈ {0.10, 0.25, 0.50, 1.00, 1.50}`):**
  - Controllers: `C2_Causal_Filtered_PD` (reference), `C4_Original` (preserved), `C4_Symmetrized` (preserved), `C4_TonicGainMatched` (symmetric `W_sym` + uniform supra-rheobase tonic bias `b_tonic` eliminating the $A=0.25$ dead-zone + derivative-weight scaling `W[:, 4:8]` matching `C2`'s `2 Hz` gain and phase lag without $A=1.0$ clipping).
  - Metrics: `gain_mag`, `phase_lag_deg_vs_negfb`, `dc_bias`, dead-zone ratio `gain(A=0.25)/gain(A=1.0)`, clip fraction at `A=1.5`, and exact open-loop phase margin against $G_p(j\omega) = (-m\omega^2 + j\beta\omega)^{-1} e^{-j\omega d}$ across all 5 plant regimes.
- **2b. 5-Regime Closed-Loop Ladder (`8 seeds × 200 trials`, `k_v = 0.0`):**
  - Regimes: `(beta=0.50, m=1.0, d=0ms)`, `(0.05, 1.0, 0ms)`, `(0.00, 1.0, 0ms)`, `(0.10, 2.0, 0ms)`, `(0.15, 1.0, 40ms)`.
  - Controllers: `C2_Causal_Filtered_PD`, `C4_Original`, `C3_TonicGainMatched` (rate control), `C4_TonicGainMatched`.
- **2c. Distinct-Factor `2×2` `p2` Dissection (`8 seeds × 40 trials`, `beta=0.15`, `k_v = 0.0`):**
  - Factor 1: `noise_mode ∈ {pos_kick_orig, force_noise}`.
  - Factor 2: `grace_mode ∈ {zero_grace_orig, settle_st175}`.
  - Crossed with `controller ∈ {T2_orig, C4_TonicGainMatched}` (8 cells total; `pos_kick_orig × zero_grace_orig × T2_orig` preserves original `p2` failure verbatim).

### Frozen Acceptance / Stopping Rules
- `C4_TonicGainMatched` must achieve `gain(A=0.25) > 0` (dead-zone eliminated), `|dc_bias| < 0.05`, worst-regime valid fixation rate `≥ 0.90` across all 5 regimes (`k_v = 0.0`), and visual-mechanical leakage `|Δr| = 0.0`.

---

## Module 3 — Matched-History CV, Unflipped Held-Out Effects & Noise-Normalized Discrimination (`phase6` Part B1, `8 seeds × 240 trials`)

### Question
Is the collapse of `M2 - M3c` from `pop_mean = +1.649 Hz` (`p_sf=0.0234`) to `strict_even_pop_cv = -0.026 Hz` (`p_sf=0.9688`) caused by binary `sign()` flips under `M2`'s `12.2×` trial-to-trial variance inflation, and does `M2` actually improve or degrade noise-normalized single-trial discriminability ($d'$, ROC-AUC) relative to static `M3c`?

### Arms & Metrics
- Arms: `M2_orig` (`1.0×` `W_ie` LR), `M3c_static` (rate-matched), `M2_damp_0.5x` (`0.5×` `W_ie` LR), `M2_damp_0.25x` (`0.25×` `W_ie` LR).
- Metrics per arm & seed: `s_pop`, `trial_to_trial_var_hz2`, `mean_pairwise_cov`, original `strict_even_pop_sign_cv`, **matched-history odd-trained CV**, **unflipped held-out even-trial pop-mean** (`+1` sign), **single-trial noise-normalized $d'$**, and **single-trial ROC-AUC** on matched-history oddball vs. standard trials.
- **Stopping / Routing Rule:** Report both raw Hz and noise-normalized $d'$/AUC side-by-side. Do NOT claim plasticity advantage if noise-normalized $d'$ or ROC-AUC fails to exceed static `M3c`.

---

## Output & Registration
- Output receipt: `results/fixation_boat/fixation_glo_stageA_discrimination_v1.json` (registered in `manifests/lineage_registry.json`).
- Independent non-writer audit required before Stage B specification.
