# Pre-Registered Specification: Fixation-GLO Preconfirmatory Mechanistic Qualification

- **Protocol ID:** `FIXATION-GLO-PRECONF-V1`
- **Baseline:** `HNXJ/jaxfne-research@dev @ 08a610ed`
- **Execution Authority:** `jaxfne==0.5.17`
- **Development Seeds (ONLY):** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]` (`n = 8`, `df = 7`)
- **Preserved Holds (Non-Negotiable):**
  - `SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` remains **unmodified** (any proposed amendment requires explicit owner ruling).
  - `seed_2026_executed = false` (`held_out_seed_2026_untouched = true`)
  - `zero_omissions_verified = true` (`oglo_omission_firewall_intact = true`)
  - `k_v_neural_arms = 0.0`, `zero_u_ab_oracle_in_pfc = true`, `s_est_free_readout = true`
  - All prior negative/bounded results (`Stage A`, `Stage B` `phase_lag=34.6°`, `beta=0.00: 0.899`, `m=2.0: 0.815`) are preserved verbatim.

---

## Module Q1 — B1 Control-Law vs. Spiking Utility & Loop Transfer-Function Audit

### Audits & Controls
1. **Delay & derivative access audit:** Verify `p_obs = p_buf[0]` delayed by `delay_steps × 20 ms`, strictly causal washout filters (`af = 1.0`, `as1 = 0.2`) on delayed `p_obs` only (`k_v = 0.0`), zero future-state reads, and zero visual-mechanical leakage.
2. **Information-matched conventional lead/PD comparator (`C2_InfoMatched_LeadPD`):** Uses the **identical** `_enc_batch(p_obs)` saturating encoder, **identical** `ff`/`fs1` washout filters, **identical** `W_lt` (`prop=0.70, deriv=2.40`) linear projection, and `[-6, +6]` clip — **zero spiking LIF layer**. Paired with deterministic rate comparator `C3_RateMatched_LeadTonic` to isolate **control-law utility** vs. **spiking implementation utility**.
3. **Realized open-loop transfer function & classical stability margins:** Measure $L(j\omega) = G_{\mathrm{ctrl}}(j\omega)\,G_p(j\omega)$ across `f ∈ {0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00} Hz` at `A ∈ {0.25, 1.00}` for `C2_Original_PD`, `C2_InfoMatched_LeadPD`, `C3_RateMatched_LeadTonic`, `C4_Original`, and `C4_LeadTonic`. Report:
   - Gain crossover frequency $f_{gc}$ (Hz),
   - Phase margin $\mathrm{PM}$ (deg) at $f_{gc}$,
   - Gain margin $\mathrm{GM}$ (dB) at phase crossover $f_{pc}$,
   - Peak sensitivity $M_s = \max_\omega |1 / (1 + L(j\omega))|$,
   - Low-frequency disturbance rejection $|S(0.20\text{ Hz})| = |1 / (1 + L(j\,2\pi\cdot 0.20))|$.
4. **Closed-loop performance:** 5-regime ladder (`8 seeds × 200 trials`, `tot_steps = 381`), `0..200 ms` delay sweep (`8 seeds × 40 trials`, `beta = 0.15`), and `2×2` `p2` dissection (`8 seeds × 40 trials`, `beta = 0.15`) reporting `valid_rate`, `rms_effort`, and steady-state `rms_radius`.

---

## Module Q2 — B2 Entropy, Causality, Leakage Audit & Minimal Conditional-History + Frozen/Replay Controls

### Streams Audited (i.i.d. Bernoulli — eliminating hypergeometric depletion leakage)
1. **Deterministic Balanced Conditional (`0-bit` conditional entropy):** `ep1`: i.i.d. `50% AAAB / 50% BBBA`; `ep2`: i.i.d. `50% AAAA / 50% BBBB`; `ep3`: i.i.d. `25%` each.
2. **Stochastic Balanced Conditional GLO (`80/20`, `0.722-bit` conditional entropy):** `ep1`: i.i.d. `40% AAAB, 40% BBBA, 10% AAAA, 10% BBBB`; `ep2`: i.i.d. `40% AAAA, 40% BBBB, 10% AAAB, 10% BBBA`; `ep3`: i.i.d. `25%` each.
   - Exact empirical entropy audit comparing Stage B's shuffled 40/40 block vs i.i.d. draws: $H(p_4)$, $H(p_4 \mid p_{1..3})$, mutual information $I(p_{1..3}; p_4)$, and lag-1 autocorrelation $\rho_1(p_4)$.

### Matched Controls (`s_est`-Free, Strictly Causal Pre-`p4` Timestamps)
- `M0_Reactive_Only` (zero context),
- `M1_Constant_Carrier` (fixed DC bias),
- `M2_1DOF_LeakyTracker` (marginal `p4_dir` EMA, `α = 0.15`),
- `M2_Cond_1Step_Tracker` (minimal 2-entry conditional EMA tracking $P(p_4=B \mid p_3=A)$ and $P(p_4=B \mid p_3=B)$, `α = 0.15`),
- `M4_Static_Reduced` (`W_p` frozen at zero),
- `M5_Frozen_Ep1Weights_Reduced` (train `ep1`, freeze `W_p` during `ep2` — **must invert below 0.50 AUC on `ep2`**),
- `M5_Replay_WithinEpochShuf_Reduced` (within-epoch permuted `pred_diff` — **must collapse to `AUC ≈ 0.50`**),
- `M5a_Plastic_Reduced_0ms` and `M5a_Plastic_Reduced_80ms`.

---

## Module Q3 — Full 288-Neuron `V1→V4→PFC` Realization (`DEV_SEEDS_8`) & Reduced-to-Full Correspondence

- Run the **full 288-neuron 3-area laminar LIF+STD hierarchy** (`V1`, `V4`, `PFC`, each `24 M + 24 S + 24 D + 12 PV + 12 SST = 96`, total `288`, `dt = 2.0 ms`, `eff_ab bypass = 0.0`, spiking-`V4`-driven `z_slow` and `W_pred`, `tau_iti = 0.25 s`, `zero omissions`, `DEV_SEEDS_8` ONLY) on BOTH the `0-bit` i.i.d. conditional stream AND the `80/20` stochastic balanced conditional GLO stream.
- Arms: `M4_Static_288`, `M5_Frozen_Ep1_288`, `M5_Replay_Shuf_288`, `M5a_Plastic_288_0ms`, `M5a_Plastic_288_80ms`.
- Metrics: mean population firing rates (`V1, V4, PFC`), hierarchical oddball-vs-standard GO response (on `80/20` stochastic GLO), pre-`p4` directional ROC-AUC (`ep1`, `ep2`, combined), closed-loop motor utility (`peak_r`, `valid_r010`) with `C4_LeadTonic`, and trial-by-trial **reduced-to-full correspondence** (`Pearson r`, `AUC_full288 - AUC_reduced`).

---

## Output & Registration
- Output receipt: `results/fixation_boat/fixation_glo_preconf_qualification_v1.json` (registered in `manifests/lineage_registry.json`).
- Two independent source-level read-only critics must review actual source code, JSON receipt, and `SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` before delivering the consolidated owner decision.
