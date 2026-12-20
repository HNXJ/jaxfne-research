# Pre-Execution Specification: Fixation-GLO — Mechanistic Development Horizon II

- **Protocol ID:** `FIXATION-GLO-HORIZON2-V1`
- **Baseline:** `origin/dev @ ef35a4c1`
- **Status:** **PROSPECTIVELY SEALED PRIOR TO BLOCK B/C/D EXECUTION**
- **Development Seeds ONLY:** `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]`
- **Hard Holds Preserved:**
  - `seed 2026` strictly **LOCKED** (`RuntimeError` guard + unit test).
  - `Fixation-OGLO` and the **omission firewall** (`zero_omissions_verified = true`, `STIMULUS_OMITTED` never present).
  - `k_v = 0.0` on all neural and causal conventional motor arms; `zero_u_ab_oracle_in_pfc = true`; `s_est_free_readout = true`.
  - Original `docs/programme/SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` and all three prior receipts (`stageA`, `stageB`, `preconf`) remain **byte-identical**.
  - No edits to LANSA v6, LANSA-SCZ, AGSDR, JaxFNE (`0.5.17`), or `origin/main`.

---

## Block A — Immediate Correctness (Completed)
- Canonical module: `jomission/fixation_boat/glo_stats.py` enforcing explicit `null_value` (`0.5` for ROC-AUC/binary accuracy/marginal balance; `0.0` for signed contrasts/correlations/`d'`/autocorr), zero-variance guards (`dz = None` rather than `1e12`), and descriptive-vs-inferential separation.
- Additive recomputation receipt: `results/fixation_boat/fixation_glo_null_audit_recomp_v1.json` (`344` entries audited, `60` material null flips, `77` zero-variance sentinels fixed; original receipts untouched).

---

## Block B — Control Mechanism & Spiking-Penalty Dissection
- **Script:** `scripts/run_fixation_glo_h2_control_dissection.py`
- **Output:** `results/fixation_boat/fixation_glo_h2_control_dissection_v1.json`
- **Comparator & Intervention Arms (`DEV_SEEDS_8 × 200` trials × `6` regimes including `d = 200 ms`, `k_v = 0.0`):**
  1. `C2_InfoMatched_LeadPD`: non-spiking linear lead-PD matching spiking motor gain (Q1 reference).
  2. `C3_RateMatched_LeadTonic`: deterministic firing-rate LUT matching `C4_LeadTonic` mean f-I curve (Q1 reference).
  3. `C4_Original`: original spiking motor controller (`N_pool = 5`, `N = 100`, `tau_out = 0 ms`).
  4. `C4_LeadTonic`: Q1 spiking lead-tonic baseline (`N_pool = 5`, `N = 100`, `tau_out = 0 ms`).
  5. `C4_LT_PostSyn20ms`: causal 1st-order postsynaptic/neuromuscular exponential filter (`tau_out = 20 ms`).
  6. `C4_LT_PostSyn40ms`: causal 1st-order filter (`tau_out = 40 ms`) — tests ripple-reduction vs phase-lag tradeoff at `d = 200 ms`.
  7. `C4_LT_Pop20`: scaled motor pool (`N_pool = 20` per direction inside an `N = 200` `80% E / 20% PV` JaxFNE `0.5.17` LIF network, `tau_out = 0 ms`), cutting Poisson shot-noise std 2× with zero added phase lag.
  8. `C4_LT_Pop20_Syn15_EI`: `N_pool = 20`, `tau_out = 15 ms`, balanced PV-to-E inhibition scale tuned on open-loop gain/rate.
  9. **Covariance control (`C4_LT_Pop20_IndepNoise` vs `C4_LT_Pop20_SharedNoise`):** matched subthreshold background noise variance injected independently vs shared across each 20-neuron motor pool.
- **Estimands & Diagnostics:**
  - `valid_rate` (descriptive + paired contrasts against `C4_LeadTonic`, `C3_RateMatched_LeadTonic`, `C2_InfoMatched_LeadPD`).
  - Control-effort decomposition: `rms_effort_total`, `rms_effort_signal` (rate-matched command at `p_obs`), `rms_effort_ripple` (`u_actual - u_rate(p_obs)`), `ripple_variance_fraction`.
  - `rms_radius_ss`.
  - Spiking population diagnostics: E rate (Hz), PV rate (Hz), 20 ms pool spike-count Fano factor, within-pool pairwise covariance `cov_within`, opponent-pool covariance `cov_opponent`, and `I_inh / I_exc` balance ratio.
  - Describing-function loop transfer functions (`f_gc`, `PM`, `GM`, `M_s`, `|S(0.2 Hz)|`) at `A ∈ {0.25, 1.00}`.
- **Falsification / Reporting Rule:** If a constrained mechanism reduces `rms_effort_ripple` but lowers `PM` or `valid_rate` at `d = 200 ms`, report the ripple-vs-phase-lag tradeoff explicitly rather than tuning post-hoc.

---

## Block C — Full 288-Neuron `V1→V4→PFC` Stabilization & Invariance
- **Library:** `jomission/fixation_boat/glo_full288.py` (shared exact-exponential `exact_exp` LIF+STD physics across Blocks C and D).
- **Script:** `scripts/run_fixation_glo_h2_full288_stabilization.py`
- **Output:** `results/fixation_boat/fixation_glo_h2_full288_stabilization_v1.json`
- **Derived & Repaired Trace Dynamics:**
  - Spontaneous `V4_S` baseline subtraction (`v4_evoked = max(0, v4_ab_inst - v4_spont_base)`) + divisive normalization.
  - `60 ms` slot-onset skip when computing `r_slot` (eliminates delay-slot spillover).
  - Exact-ODE stimulus-gated bounded trace update (`dz/dt = -z/tau + alpha * drive * (1 - z)` during stimulus; pure exponential decay during delay/ITI), strictly invariant across `dt_ms ∈ {2.0, 1.0, 0.5}` and bounded in `[0, 1]`.
  - Dual timescales: `z_slow` (`tau ∈ [2.2, 3.2] s`, `alpha = 0.80 s^-1`) and `z_fast` (`tau = 0.55 s`, `alpha = 2.60 s^-1`).
  - Per-seed independent jitter RNG (`slot_len_p` shape `(T, S)`).
- **Qualification Stages & Thresholds:**
  - **C1 (Isolated local areas):** V1, V4, PFC uncoupled; `2 <= E <= 25 Hz`, `PV < 50 Hz`, `SST < 45 Hz`.
  - **C2 (Coupled static `M4_Static_288`):** `PFC_E < 30 Hz`, V4 A-vs-B selectivity `> 0.40`, `z_slow ∈ [0, 0.95]` with non-zero RBF overlap across `theta_h`.
  - **C3 (Incremental `W_p` plasticity & perturbation recovery):** `lr_scale ∈ {0.0, 0.25, 0.50, 1.00}`; `< 15%` mean-rate shift vs `lr_scale = 0.0` in all three areas; `+2.0×` 200 ms excitatory impulse keeps rates `< 60 Hz` and recovers within `10%` of unperturbed rate within `300 ms`.
  - **C4 (Timestep invariance & reduced-to-full correspondence):** `exact_exp` at `dt_ms ∈ {2.0, 1.0, 0.5}` (`|ΔAUC| < 0.05`, rate drift `< 15%`); reduced-to-full `Pearson r >= 0.70` and `|AUC_full288 - AUC_reduced| <= 0.08` on 1st-order `det` and `80/20`.

---

## Block D — Contextual Computation & Integrated Closed-Loop Control
- **Script:** `scripts/run_fixation_glo_h2_contextual_computation.py`
- **Output:** `results/fixation_boat/fixation_glo_h2_contextual_computation_v1.json`
- **Tasks (`240` trials = `80 ep1 + 80 ep2 reversed + 80 ep3 neutral`, `i.i.d.` Bernoulli, zero omissions, multi-seed/multi-epoch entropy audit across ALL 8 seeds & 3 epochs):**
  1. **D1 (`1st_order_80_20`):** Positive control (`p1=p2=p3`; `ep1`: `p4 != p3` @ 0.80, `ep2`: `p4 == p3` @ 0.80).
  2. **D2 (`2nd_order_p1p3_xor_det` & `2nd_order_p1p3_xor_80_20`):** `p1 ~ Bern(0.5)`, `p2 = p1`, `p3 ~ Bern(0.5)` indep; `ep1`: `p4 = B` iff `p1 == p3`, `ep2`: reversed. Strictly `H(p4) = H(p4|p1) = H(p4|p3) = 1.000 bit`.
  3. **D3 (`nonadj_distractor_p1p3_xor_80_20`):** `p1, p2, p3 ~ i.i.d. Bern(0.5)` (`p2` uninformative distractor); same XOR rule on `(p1, p3)` @ 0.80. Strictly `H(p4|p2,p3) = 1.000 bit`.
- **Comparators (all ROC-AUCs tested against `null_value = 0.5`; paired contrasts against `0.0`):**
  - `M0_Reactive`, `M1_ConstCarrier`, `M2_1DOF_LeakyTracker`, `M2_Cond_1Step_Tracker`, `M2_Cond_2Step_SufficientTable`, `M2_MinRNN` (8-unit leaky tanh RNN, strictly causal online delta readout), `M4_Static_288`, `M5_Frozen_Ep1_288`, `M5_OnlineReplay_288` (genuine online weight-trajectory replay inside the 288-neuron network with independent trial sequence), `M5a_Additive_288`, `M5b_Conjunctive_288_0ms`, `M5b_Conjunctive_288_80ms`.
- **Block D-Int (Integrated Closed-Loop Predictive Control):**
  - Executed ONLY after Blocks B, C, and D qualify individually.
  - Feeds strictly causal pre-`p4` prediction (`s_est`-free, `zero_u_ab_oracle_in_pfc = true`, `k_v = 0.0`) with fixed `g_pred = 0.35` into the best qualified Block B spiking controller on D1 (`1st_order_80_20`) and D2 (`2nd_order_p1p3_xor_80_20`), reporting `peak_r_mean`, `valid_rate`, and `roc_auc`.

---

## Block E — Confirmation Readiness
- Preserve `SPEC_FIXATION_GLO_CONFIRMATORY_2026.md` untouched.
- Produce revised prospective **UNEXECUTED** `SPEC_FIXATION_GLO_CONFIRMATORY_2026_V2.md` incorporating all verified findings and honest negative/partial results.
- Audit with two independent read-only critics (`H2-A`, `H2-B`).
- Do **NOT** execute `seed 2026` without explicit owner ruling.
