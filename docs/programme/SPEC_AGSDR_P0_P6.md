# SPEC_AGSDR_P0_P6 — Adaptive GSDR (AGSDR) Programme Specification

**Programme:** AGSDR (Fifth scientific programme in `jaxfne-research`)  
**Title:** *Adaptive GSDR Outperforms Static GSDR When Supervision Is Sparse or Nonstationary*  
**Status:** `AGSDR-P0` through `AGSDR-P5d` complete and verified (`P5c` closed at `946888ae`; `P5d v2` authorized at `890a455a`, executed on `SEEDS_P5D = [7201..7212]`, `title_gating_passed: false`, post-execution audit addendum recorded); `AGSDR-P5e` (V1–V5 validation repairs + Rank 1–5 curvature-cancelled/whitened/EB/orthogonal controllers) proposed and unsigned; `T1–T27` (46 theorems) verified in Lean 4.28.0.

---

## 1. AGSDR-P0 — Canonical GSDR Recovery
- **Source inspected:** `/mnt/d/repos/jaxfne/jaxfne/optim/gsdr.py` (port of `HNXJ/GSDR`, `gsdr2026` lane, `GSDRMCDPState` / `gsdr_mcdp_transform`) and `/mnt/d/repos/jaxfne/jaxfne/optim/agsdr.py` (documented compatibility stub `step_agsdr_transform` that performs plain GD `u_t - eta * grad_l` while `jaxfne.optim.core` houses the blackbox `propose_blackbox_candidates`).
- **Canonical static/walked GSDR form:** In `gsdr_mcdp_transform`:
  $$\text{combined} = \lambda_d \bigl[a\,\Delta_{\mathrm{MCDP}} + (1 - a)\,u_{\mathrm{inner}}\bigr],$$
  where $u_{\mathrm{inner}}$ is the supervised inner-optimizer update (e.g., SGD with momentum) and $\Delta_{\mathrm{MCDP}}$ is the correlation-modulated stochastic perturbation; setting $\alpha = 1 - a$, $S_t = u_{\mathrm{inner}}$, and $R_t = \Delta_{\mathrm{MCDP}}$ recovers the canonical mixing form $\Delta W_t = \eta_t [\alpha S_t + (1 - \alpha) R_t]$.
- **Exact nested-optimizer formulation (AGSDR):**
  $$G_t = \alpha_t S_t + (1 - \alpha_t) R_t, \qquad \alpha_t = \mathcal{A}(S_t, R_t, W_t, X_t, \mathcal{H}_t) \in [0, 1], \qquad W_{t+1} = \operatorname{Optimizer}(W_t, G_t).$$
  At $\alpha_t \equiv 1$ with identical optimizer state, learning-rate schedule, and initialization, `AGSDR-SGD`, `AGSDR-Adam`, and `AGSDR-AdamW` are exact nested extensions of SGD, Adam, and AdamW.

---

## 2. AGSDR-P1 — Statistical Weighting & Descent Theory
- Let $S_t \sim (\boldsymbol{\mu}_S, \boldsymbol{\Sigma}_S)$ and $R_t \sim (\boldsymbol{\mu}_R, \boldsymbol{\Sigma}_R)$ with $V_S = \operatorname{tr}(\boldsymbol{\Sigma}_S)$, $V_R = \operatorname{tr}(\boldsymbol{\Sigma}_R)$, $C_{SR} = \operatorname{tr}(\boldsymbol{\Sigma}_{SR})$.
- **Variance-optimal mixing:**
  $$\alpha^*_{\mathrm{var}} = \operatorname{clip}_{[0,1]}\!\left(\frac{V_R - C_{SR}}{V_S + V_R - 2C_{SR}}\right) \qquad (V_S + V_R - 2C_{SR} > 0).$$
- **MSE-optimal (bias–variance) mixing:** For unbiased $S_t$ ($\mathbb{E}[S_t] = g$) and biased $R_t$ ($b = \mathbb{E}[R_t] - g$):
  $$\mathrm{MSE}(\alpha) = \alpha^2 V_S + (1-\alpha)^2 (V_R + \|b\|^2) + 2\alpha(1-\alpha) C_{SR},$$
  $$\alpha^*_{\mathrm{MSE}} = \operatorname{clip}_{[0,1]}\!\left(\frac{V_R + \|b\|^2 - C_{SR}}{V_S + V_R + \|b\|^2 - 2C_{SR}}\right).$$
  Illustrative check: $V_S = 0.60$, $V_R = 0.50$, $\|b\| = 0.50$ ($\|b\|^2 = 0.25$), $C_{SR} = 0 \implies \alpha^*_{\mathrm{MSE}} = 0.75/1.35 \approx 0.556$ and $\mathrm{MSE}$ drops from $0.60$ to $0.333$ ($44.4\%$ reduction).
- **Candidate adaptive families:** `AGSDR-V` (variance), `AGSDR-MV` (mean+variance), `AGSDR-C` (cross-covariance / cosine alignment), `AGSDR-B` (estimated bias), `AGSDR-W` (weights), `AGSDR-X` (activity), `AGSDR-H` (history), `AGSDR-L` (learned controller).
- **Spatial scales:** Global $\alpha_t \to$ layer $\alpha_{l,t} \to$ neuron $\alpha_{i,t} \to$ synapse $\alpha_{ij,t}$ (start globally; escalate only on measured improvement).

---

## 3. AGSDR-P2 — Lean 4 Formalization (`formal/agsdr_lean/`)
All 31 theorems (`T1`–`T19`) proved in `AgsdrLean/AdaptiveMixing.lean` under standard Lean axioms `[propext, Classical.choice, Quot.sound]`:
- **T1:** Supervised equivalence ($\alpha=1 \implies G = S$).
- **T2:** Unsupervised ($\alpha=0 \implies R$) and static GSDR ($\alpha=c$) equivalence.
- **T3:** Combined variance and MSE quadratic identities.
- **T4:** Global optimality of $\alpha^*_{\mathrm{var}}$ on $[0, 1]$.
- **T5:** Global optimality of $\alpha^*_{\mathrm{MSE}}$ on $[0, 1]$ and closed-form uncorrelated reduction.
- **T6:** Descent preservation ($\langle g, \mu_G \rangle > 0$ sufficient condition).
- **T7:** Update norm boundedness under adaptive $\alpha_t \in [0, 1]$.
- **T8:** $L$-smooth one-step expected descent and $T$-step telescoping convergence bound.
- **T9:** Conditional superiority over $\alpha=1$ (strict MSE reduction whenever $V_S > C_{SR}$ and one-step expected progress gain).
- **T10:** AGSDR-C cosine-alignment safety gate ($\alpha = 1$ when $\langle \mu_S, \mu_R \rangle < 0$ preserves descent).
- **T11:** Dual-bias MSE identity and optimal weighting ($B_{S2} \neq 0$).
- **T12:** Layer-wise minimized MSE sum $\le$ global minimized MSE.
- **T13:** $L$-smooth descent from gradient norm squared and $O(1/T)$ average progress rate.
- **T14:** Harmful vs. knowledge-preserving gradient conflict separation (`cosine_gate_violates_retention_on_conflict`, `joint_descent_on_preserving_conflict`, `harmful_vs_preserving_conflict_separation`).
- **T15:** Information-limitation impossibility (`deterministic_rule_indistinguishable`, `gradient_only_impossibility_regret`: identical gradient observables across conflicting environments impose strict minimax regret lower bound $\min(c_A,c_B)(\alpha^*_A-\alpha^*_B)^2/4 > 0$).
- **T16:** Two-timescale stale auxiliary error bounds (`stale_mixGrad_error_bound`, `stale_mse_error_bound`: $\|(1-\alpha)\delta\| \le (1-\alpha)\Delta$ and quadratic MSE $2\mathrm{MSE} + 2(1-\alpha)^2\Delta^2$).
- **T17:** State-augmented resolution of T15 & necessary separation boundary (`augmented_state_distinguishes_zero_regret`, `state_insufficiency_reverts_to_impossibility`).
- **T18:** Adaptive $K_R(t)$ error-budget invariant (`adaptive_recompute_budget_invariant`: $(1-\alpha)\Delta \le \varepsilon \implies \|\widehat{G}_t - G_t\| \le \varepsilon$).
- **T19:** Budget-enforced quadratic MSE staleness overhead bound (`budget_enforced_mse_staleness_bound`: $2\|\mathrm{MSE}\| + 2\varepsilon^2$).

---

## 4. Programme Ordering (`AGSDR-P0`–`AGSDR-P6`)
| Stage | Objective | Status |
| --- | --- | --- |
| `AGSDR-P0` | Recover canonical GSDR definitions | Complete |
| `AGSDR-P1` | Derive statistical weighting and descent conditions | Complete |
| `AGSDR-P2` | Lean 4 formalization of T1–T27 (46 theorems across `AdaptiveMixing.lean`, `StochasticOscillatory.lean`, & `CoupledOscillatoryStability.lean`) | Complete (verified) |
| `AGSDR-P3` | Analytical & synthetic stochastic-gradient validation | Complete (verified) |
| `AGSDR-P4` | Controlled ANN learning benchmarks (Oracle vs. Practical, non-saturated, matched budgets) | Complete (`results/agsdr/agsdr_p4_ann_benchmarks_v1.json`) |
| `AGSDR-P4b` | Sequential 2-task continual learning with `AGSDR-W` (weight-drift) and `AGSDR-X` (activity) rules | Complete (`results/agsdr/agsdr_p4b_continual_v1.json`) |
| `AGSDR-P4c` | Nonstationary regimes (55% sup noise, adversarial $R_t$, 5% label availability) & 5-task CL vs. tuned static sweep ($\alpha \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$), schedules, `EWC-AdamW` ($\lambda=25$), `Replay-AdamW` (stored labels), and FLOPs/wall-clock accounting | Complete (`results/agsdr/agsdr_p4c_nonstationary_v1.json`) |
| `AGSDR-P4d` | Compute/wall-time-matched `AdamW`/`SGD`, multiscale $K$-step (`K in {1, 5, 10, 20}`), unseen 4-phase transition, and conventional ANN (`Two-Moons`, `Digits 8x8`) benchmarks | Complete (`results/agsdr/agsdr_p4d_multiscale_and_ann_v1.json`) |
| `AGSDR-P4e` | Two-timescale sparse auxiliary $(K_R, K_\alpha)$, anytime AUAC trajectories, paired 95% CIs vs. `Best-Static-GSDR`, matched-info `Pi-Model` SSL baselines, and sparse LIF SNN `AGSDR-X` verification | Complete (`results/agsdr/agsdr_p4e_two_timescale_and_trajectories_v1.json`) |
| `AGSDR-P4f` | Lean **T17–T19** (state resolution of T15, $K_R(t)$ budget invariant); adaptive $K_R(t)$ vs. matched fixed-$K$; $16\times 16$ (`256 -> 128 -> 64 -> 10`) 3-layer MLP; $2\times 2$ SNN `(K_R, K_alpha)` mechanism dissection | Complete (`results/agsdr/agsdr_p4f_adaptive_compute_and_snn_v1.json`) |
| `AGSDR-P4g` | Lean **T20–T22** ($\operatorname{tr}(H\Sigma_G)$, covariance shift, autocovariance lags); Experiment A (`A1–A8`) stochasticity & persistence dissection | Complete (`results/agsdr/agsdr_p4g_stochasticity_dissection_v1.json`) |
| `AGSDR-P5` | SNN and biologically motivated learning (LIF + surrogate BPTT + local Oja/BCM) | Complete (`results/agsdr/agsdr_p5_snn_benchmarks_v1.json`) |
| `AGSDR-P5a` | Lean **T23–T25** (cycle-averaged oscillatory identity, phase advantage); Experiment B (`B1–B7`) & LIF SNN frequency sweep | Complete (`results/agsdr/agsdr_p5a_oscillatory_controls_v1.json`) |
| `AGSDR-P5b` | Lean **T26–T27** (endogenous coherence attenuation, Lyapunov contraction, ergodic rate, phase-slip falsifier, closed-loop feedback margin); endogenous JaxFNE `0.5.17` recurrent E–I PING vs AI AdEx circuit + Optax `oscillatory_agsdr_optax_transform` (`C1–C7`, `n=8`) | Complete (`results/agsdr/agsdr_p5b_endogenous_ei_v1.json`) |
| `AGSDR-P6` | Mechanistic interpretation and manuscript (`P0–P5b` & `T1–T27` verified; `P5c–P5d` prospective) | Updated (`paper/jomission_agsdr/main.pdf`) |

---

## 5. Preregistered Acceptance & Reporting Criteria (`AGSDR-P4f`, Complete)
- **Seeds & Budgets:** Held-out ANN seeds `[7001..7005]` ($n=5$); SNN factorial seeds `[7001..7008]` ($n=8$). Zero oracle leakage (`is_oracle: false` on all practical controllers).
- **Block 1 (T15 State-Resolution Verification):** Verify paired environments matching gradient moments $(V_S, V_R, C_{SR}, \|b\|^2, \cos)$ where gradient-only `AGSDR-B/C` incurs unavoidable regret (`T15`) while state-augmented `(w_drift, act_var)` controller separates regimes toward `T17` zero regret, plus a negative falsifier where unaligned/constant state proxies fail to separate them.
- **Block 2 ($K_R(t)$ Adaptive Allocation):** `Adaptive-KR` uses zero auxiliary evaluations to decide recomputation (relying solely on $(1-\alpha_t)\hat{c}(d_W(t) + \delta_S(t)) > \varepsilon_{\mathrm{budget}}$ bounded by $[K_{\min}=1, K_{\max}=12]$). Compare against fixed `(5,5)`, matched-aux-budget fixed `(K_R_eq, K_R_eq)`, `Best-Static-GSDR`, `Best-PiModel-SSL`, and `AdamW-FLOPsMatched` across `unseen_transition_schedule`, `nonstat_unsup_bias`, and a deeper 3-layer `16x16` (`256 -> 128 -> 64 -> 10`) ANN benchmark (`mlp3_16x16_corrupt` & `mlp3_16x16_sparse`).
- **Block 3 (SNN $2\times 2$ Sparse-Adaptation Dissection):** Isolate `K_R` (`1` vs `5`) $\times$ `K_alpha` (`1` vs `5`) + `Adaptive-KR-SNN-X` against `Best-Static-GSDR`, `PiModel-SSL`, and `Supervised-AdamW` on `snn_activity_sparse`.
- **Statistical Discipline:** Report paired 95% $t$-CIs (`df=4` ANNs, `df=7` SNN) against both `Best-Static-GSDR` and `Best-SSL`; never claim statistical equivalence from non-significant differences covering zero; preserve every null/negative contrast verbatim.

## 6. Theorem Reconciliation & Extended Programme (`AGSDR-P4g` & `AGSDR-P5a`, Complete; `P5b–P5d` Prospective)
- **Lean 4 Theorem Reconciliation (`formal/agsdr_lean/`):** Preserve committed `T1--T19` (31 declarations in `AdaptiveMixing.lean`) verbatim without renumbering. Extended-programme theorems are verified in `AgsdrLean/StochasticOscillatory.lean` as **T20--T25** (10 declarations; total 41 verified Lean theorems):
  - `T20a/b` (provisional T17): `fixed_alpha_covariance_decomposition` & `adaptive_alpha_expectation_covariance_shift`.
  - `T21a/b` (provisional T18--T19): `quadratic_curvature_noise_expansion`, `positive_curvature_increases_expected_loss`, & `negative_curvature_noise_facilitates_escape` ($\operatorname{tr}(H\Sigma_G)$ sign control).
  - `T22a/b` (provisional T20): `accumulated_fluctuation_autocovariance` & `persistent_updates_amplify_displacement`.
  - `T23` (provisional T21): `oscillatory_alpha_admissible` ($\alpha(t) = \alpha_0 + A\cos(\omega t + \varphi) \in [0, 1]$).
  - `T24` (provisional T22): `cycle_averaged_oscillatory_identity` ($\overline{G} = \overline{R} + \alpha_0 d_0 + \frac{A d_1}{2}\cos(\varphi - \psi)$).
  - `T25` (provisional T23): `phase_dependent_learning_advantage` (aligned vs constant vs anti-phase).
  - Existing committed `T17a/b` and `T18--T19` already satisfy provisional `T24` (activity/state indistinguishability resolution) and `T25` (adaptive recomputation error bound); coupled stability/convergence (`T26--T27`) remain prospective for `P5c--P5d`.
- **Stage `AGSDR-P4g` (Experiment A `A1--A8`, Seeds `[7001..7005]` ANNs / `[7001..7008]` SNN):**
  - Evaluate matched-norm/matched-budget arms `A1` (`Supervised-AdamW`), `A2` (`+IsotropicNoise`), `A3` (`+CovMatchedNoise` sampling zero-mean perturbations matching $\Sigma_R$ to strip structural bias), `A4` (`+TemporallyCorrelatedNoise` AR(1) $\rho=0.80$ for ANN/SNN, $\rho=0.85$ for analytical landscapes), `A5` (`Static-GSDR-MeanR`), `A6` (`Static-GSDR-StochasticR`), `A7` (`AGSDR-B-Layer (1,1)`), and `A8` (`TwoTimescale-AGSDR (5,5)`) across four scenarios: positive-curvature valley (`H > 0`), negative-curvature saddle escape (`lambda_min < 0`), corrupted Two-Moons, and sparse 10% ANN/SNN. Report empirical $\operatorname{tr}(H\Sigma_G)$, lag autocovariance ratio $\mathrm{Var}(\sum \varepsilon_t) / \sum \mathrm{Var}(\varepsilon_t)$, and paired 95% $t$-CIs. Every scenario must allow AGSDR to lose against baselines.
- **Stage `AGSDR-P5a` (Experiment B `B1--B7`, Seeds `[7001..7005]` ANNs / `[7001..7008]` LIF SNN):**
  - Validate analytical cycle-averaging identity `T24` across relative phases $\varphi - \psi \in [0, 2\pi]$.
  - Evaluate matched-mean ($\alpha_0 = 0.50$) and matched-amplitude/variance controllers `B1` (`Constant`), `B2` (`Random-Fluctuating`), `B3` (`Periodic-Cosine`), `B4` (`Phase-Shuffled` control), `B5` (`Neural-Phase-Locked`), `B6` (`Activity-Dependent AGSDR-X`), and `B7` (`Adaptive-PhaseAmp-AGSDR`) across (i) phase-coupled nonstationary stream ($d_1 > 0$), (ii) non-oscillatory stationary control ($d_1 = 0$, negative control where phase modulation cannot improve direction), and (iii) feedforward LIF SNN across frequency bands `{DC, 4 Hz, 10 Hz, 20 Hz, 50 Hz}` without pre-assuming any optimal band.

## 7. Stage `AGSDR-P5b` — Endogenous Recurrent E–I Oscillatory Circuits & Coupled Stability (`T26–T27`, Complete)
- **Lean 4 Proofs (`AgsdrLean/CoupledOscillatoryStability.lean`, 5 theorems, 46 total):**
  - `T26a` (`endogenous_coherence_attenuates_coupling`): Endogenous PLV $r \in [0, 1]$ linearly scales the cycle-averaged phase-coupling gain between constant mixing ($r=0$) and exogenous locking ($r=1$).
  - `T26b` (`coupled_oscillatory_step_contraction`) & `T26c` (`coupled_ergodic_convergence_rate`): One-step Lyapunov contraction for $\eta < 2c_1/(LM_1)$ and $O(1/T)$ ergodic convergence rate over arbitrary bounded endogenous trajectories.
  - `T27a` (`endogenous_phase_slip_degradation`): Formal falsifier — phase slip with $\cos(\bar{\varphi}-\psi) < 0$ strictly underperforms constant $\alpha_0$.
  - `T27b` (`closed_loop_feedback_phase_margin`): Closed-loop Lipschitz phase-feedback margin $\kappa_W \eta \|G_t\| < \pi/2 - |\varphi_t - \psi|$ preserving the positive-alignment basin.
- **Empirical Verification (`results/agsdr/agsdr_p5b_endogenous_ei_v1.json`, `jaxfne==0.5.17`, `optax==0.2.9`, `n=8` seeds `[7001..7008]`):**
  - Recurrent E–I AdEx network (`N_E=80, N_I=20 PV`, `dt=0.2 ms`, `tau_AMPA=2 ms`, `tau_GABA=8 ms`, delay `1.6 ms`) via `jaxfne.emitters_adex.simulate_adex`: `REGIME_PING` (`rate_E=10.16 Hz, rate_I=20.25 Hz, dom_freq=25.1 Hz, peak/median PSD=253.7, causal PLV r=0.424 ± 0.014`) vs `REGIME_AI` (`rate_E=7.27 Hz, rate_I=35.70 Hz, peak/median PSD=2.46, causal PLV r=0.151 ± 0.005`).
  - Strictly causal phase extractor `extract_causal_ei_phase` (`atan2(x_I, x_E)` from causal EMA-filtered E/I rates; zero future leakage verified by unit test).
  - `T26a` coherence sweep (`g_ei_scale in [0.0..1.25]`): `Pearson r = 0.7430` (`max_abs_err = 0.0357`), with non-sinusoidal spiking duty cycle shifting DC $\bar{\alpha}$ downward (`0.566` vs `0.650`) while preserving positive PLV scaling.
  - `C1–C7` benchmark (`is_oracle: false` on `C1–C6`, `true` on `C7`; **conditional, architecture-dependent, nominal exploratory evidence**, not general superiority):
    - **DC mixing confound ($\mathbb{E}[G_t] = \bar{\alpha}\mathbb{E}[S_t] + (1-\bar{\alpha})\mathbb{E}[R_t] + \operatorname{Cov}(\alpha_t, S_t - R_t)$):** Non-sinusoidal spiking duty cycles shift realized $\bar{\alpha}$ from nominal `0.6500` to `0.5661` (`C4`/`C2`), `0.7339` (`C5`), and `0.7250`/`0.7713` (`C6`), confounding static mean-mixing changes with temporal phase coordination. On the only mean-matched aligned-vs-shuffled pair (`C4` vs `C2`, both $\bar{\alpha}=0.5661$), 95% CIs span zero on both tasks (LIF SNN: `+1.58 pp [-1.47, +4.64]`; Optax MLP: `+0.16 pp [-0.76, +1.07]`).
    - **Architecture-dependent reversal & statistical fragility:** On 10% sparse LIF SNN, `C6-Adaptive-Endog-AGSDR-Optax` (`0.7096 ± 0.0172`, $\bar{\alpha}=0.7250$) nominally exceeds `C2-PhaseShuffled-PING` (`0.6658 ± 0.0187`, $\bar{\alpha}=0.5661$, `+4.38 pp`, uncorrected 95% CI `[+0.27, +8.48] pp` — a `+0.159` DC shift) but does not beat `C1-Constant` (`0.7000`, `+0.96 pp [-1.58, +3.50]`). On Optax JIT MLP, `C4-PING-Endog-PhaseLocked` (`0.9898 ± 0.0029`, $\bar{\alpha}=0.5661$) marginally exceeds `C1-Constant` (`0.9859 ± 0.0033`, $\bar{\alpha}=0.6500$, `+0.39 pp`, uncorrected 95% CI `[+0.002, +0.78] pp` — a `-0.084` DC shift), whereas `C6` trails `C1` (`0.9813`, `-0.47 pp [-1.01, +0.07]`). Both nominal positive CIs barely exclude zero under uncorrected multiplicity across 6 non-oracle arms × 2 tasks ($n=8$).
    - **Endogenous generation vs. endogenous computation:** `P5b` establishes (1) recurrent oscillation generation, (2) open-loop optimizer modulation, and (3) surrogate feedback stability, **not** (4) reciprocal computational gain.
    - **Formal-to-empirical correspondence boundary:** Lean `T26–T27` hold under encoded hypotheses (symmetric zero-mean phase jitter, $L$-smoothness, bounded variance, global Lipschitz phase sensitivity $\kappa_W$), which are not verified to hold in the spiking AdEx–optimizer system (non-sinusoidal PING duty cycles violate $\mathbb{E}[\cos\theta]=0$, and `Block 3` used an analytical quadratic surrogate rather than live AdEx current feedback).
  - `T27b` closed-loop surrogate sweep (`kappa_W in [0.0..4.0]`): in-basin fraction stays `1.000` for `kappa_W <= 0.6` and drops to `0.449 ± 0.016` at `kappa_W = 4.0`.
- **Stage `AGSDR-P5c` (CLOSED AT `946888ae`, registered in `manifests/lineage_registry.json` alongside `P5b`):** `results/agsdr/agsdr_p5c_mechanistic_identification_v1.json` (`jaxfne==0.5.17`, `optax==0.2.9`, 9 arms, `n=12` seeds `[7101..7112]`). Mechanistic identification (`Family A` IUT `{M5-M2, M5-M4}`): **`INCONCLUSIVE`** on both LIF SNN and non-saturated Optax MLP (while nominal 95% CI upper bounds already exclude `+\delta_min` on both SNN contrasts and MLP `M5-M2`); reciprocal adaptation (`M6-M7` under `P1`/`P2`): no Holm–Bonferroni significant gain (`P1` MLP `+1.15 pp`, `p_holm=0.0684`; SNN `+3.39 pp`, `p_holm=0.1546`); competitive performance: `M5` is statistically worse than `M0a-Supervised-AdamW` (`-4.28 pp`, `p_holm=0.0180`) and `M0b-Static-GSDR-0.90` (`-3.00 pp`, `p_holm=0.0382`) on LIF SNN and indistinguishable on MLP; total-cost overhead `+67.7%` to `+301.2%` with AdEx simulation. Zero-sim GDSS dissection: `docs/programme/ANALYSIS_AGSDR_P5C_GDSS_RECEIPT_DISSECTION.md`.
- **Stage `AGSDR-P5d v2` (EXECUTED & AUDITED, authorized at `890a455a`):** `results/agsdr/agsdr_p5d_state_dependent_and_biophys_v1.json` (`n=12` seeds `[7201..7212]`, `jaxfne==0.5.17`, `optax==0.2.9`, `title_gating_passed: false`). Matched Track 1 SNN: `N1` (`73.83%`) beats `M6` (`+2.47 pp`, $p_{\mathrm{holm}}=0.0426$, `3.13x` acc/s) while `M0a` (`73.19%`) is TOST-equivalent and `1.35x` faster; Track 1 MLP cross-loop contrast invalidated by post-execution audit (`fc52af30`, batch/noise/aux mismatch). Track 2 (6-cell 4-comp HH E–I circuit): `N2-MatchedMean` beat `N1` on `31/36` paired runs (`12/12` `B2`, `10/12` `B1`, `9/12` `B3`), exposing temporal $\alpha_t$ jitter and clean-`B1` LFP degradation (`0.199` vs `0.095`, `p_unadj=0.0529`). Current manuscript title preserved verbatim.
- **Next prospective stage (`AGSDR-P5e v2`, PROPOSED — UNSIGNED, NOT EXECUTED):** `docs/programme/SPEC_AGSDR_P5E_WHITENED_CURVATURE_VALIDATION.md` (`p5e_executed: false`, `SEEDS_P5E = [7301..7312]`). Incorporates all V1–V5 validation repairs and tests `E1–E5` (including `E5-AGSDR-Envelope`, Ranks 1+2+3+5+6) under the **"Outperform ALL" (nested-dominance)** criterion against `AdamW-WD`, `SGD-Cos`, and nested static GSDR.
