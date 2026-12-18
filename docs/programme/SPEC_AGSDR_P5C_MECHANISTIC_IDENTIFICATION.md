# SPEC_AGSDR_P5C_MECHANISTIC_IDENTIFICATION — Prospective Mechanistic Identification Protocol (v2)

- **Status:** `CLOSED AT 946888ae — AUTHORIZED AT 493aaf76, EXECUTED ONCE ON 2026-12-18 (jaxfne==0.5.17, optax==0.2.9, mechanistic_verdict=INCONCLUSIVE on both tasks; negative & inconclusive results preserved verbatim)`
- **Date:** `2026-12-18`
- **Programme:** `AGSDR` (`HNXJ/jaxfne-research`)
- **Pinned execution authority:** `jaxfne==0.5.17` + `optax==0.2.9` (`/home/hamm/.venvs/jaxfne/bin/python`)
- **Frozen evidence preserved unchanged:** `results/agsdr/agsdr_p5b_endogenous_ei_v1.json` (`c1ccae51`), `a10820fc` interpretation revision, `results/agsdr/agsdr_p5a_oscillatory_controls_v1.json`, `results/agsdr/agsdr_p5_snn_benchmarks_v1.json`, `results/agsdr/agsdr_p4f_adaptive_compute_and_snn_v1.json`, `results/agsdr/agsdr_p4g_stochasticity_dissection_v1.json`, and `formal/agsdr_lean/` (`T1–T27`, 46 verified theorems).
- **Hard holds preserved:** `seed 2026` strictly locked, `OGLO` omission firewall, `JaxFNE` in `maintenance_only`, zero retrospective preregistration, zero arXiv/PyPI/`main` actions.
- **Execution state:** `p5c_executed: true` (single-pass execution completed on 2026-12-18; receipt `results/agsdr/agsdr_p5c_mechanistic_identification_v1.json`, `runtime_s: 174.62`).

---

## 1. Scientific Motivation, Adaptive-$\alpha$ Formal Gap & Prior Baseline Omissions

For an oscillatory mixing update $G_t = \alpha_t S_t + (1 - \alpha_t) R_t$, the expected update decomposes exactly as:
$$\mathbb{E}[G_t] = \bar{\alpha}\,\mathbb{E}[S_t] + (1 - \bar{\alpha})\,\mathbb{E}[R_t] + \operatorname{Cov}(\alpha_t, S_t - R_t).$$

`AGSDR-P5b` (`c1ccae51`, revised interpretation `a10820fc`) established endogenous PING oscillation generation in `jaxfne==0.5.17`, open-loop optimizer modulation, and quadratic-surrogate feedback stability, while leaving two methodological gaps that `AGSDR-P5c` addresses without modifying any frozen proof or prior receipt:

1. **Adaptive-$\alpha$ formal gap (preserved frozen proofs `formal/agsdr_lean/`):**
   - `T20a` (`fixed_alpha_covariance_decomposition`) proves the variance decomposition for **fixed** $\alpha$.
   - `T20b` (`adaptive_alpha_expectation_covariance_shift`) proves the **first-moment** expectation shift $\mathbb{E}[\alpha_t d_t] = \bar{\alpha}\bar{d} + \operatorname{Cov}(\alpha_t, d_t)$, explicitly warning that fixed-coefficient expectations cannot be reused unconditionally when $\alpha_t$ depends on state or instantaneous signals.
   - `T21a`, `T24`, and `T26a–T26c` treat $\alpha_t$ as independent/exogenous of instantaneous gradients or take the alignment margin $\langle g_t, \mu_{G,t}\rangle \ge c_1\|g_t\|^2 - c_2$ and second moment $\mathbb{E}\|G_t\|^2 \le M_1\|g_t\|^2 + M_2$ as assumed hypotheses rather than deriving stateful adaptive-$\alpha$ covariance and higher-order $\operatorname{Cov}(\alpha_t^2, \|S_t - R_t\|^2)$ / curvature couplings.
   - Frozen `T1–T27` Lean files are **not** modified; `P5c` tests these unproved adaptive-$\alpha$ conditions empirically (Section 6).
2. **Strongest previously established static baseline omissions (preserved prior receipts):**
   - `P5a` (`agsdr_p5a_oscillatory_controls_v1.json`) and `P5b` (`agsdr_p5b_endogenous_ei_v1.json`) compared oscillatory controllers against nominal $\alpha_0 = 0.65$ while omitting the stronger static baselines previously established in `P5`, `P4f`, and `P4g`:
     - **`Supervised-AdamW` ($\alpha_t \equiv 1.0$):** `0.7667 ± 0.0179` (`P5`), `0.7442 ± 0.0237` (`P4f`), `0.7329` (`P4g`) on 10% sparse LIF SNN.
     - **`Static-GSDR-0.90` ($\alpha_t \equiv 0.90$):** `0.7454 ± 0.0221` (`AUAC = 0.7416`, highest static GSDR in `P4f`) on 10% sparse LIF SNN.
   - `P5a` and `P5b` receipts are preserved verbatim; `P5c` closes the omission prospectively via arms `M0a` and `M0b` selected strictly from prior receipts without any `P5c` outcomes.

---

## 2. Nine Frozen Arms (`M0a, M0b, M1–M7`) & Causal Availability Audit

All 9 arms have `is_oracle: false` and share identical task splits, initial weights, optimizer hyperparameters (`optax.adamw`), step budgets, and paired seeds.

| Arm | Definition of $\alpha_t$ | Mechanism Isolated | Causal Availability Class |
| --- | --- | --- | --- |
| `M0a-Supervised-AdamW` | $\alpha_t \equiv 1.0$ (`0` aux, `0` AdEx) | Strongest prior pure-supervised static baseline (`P5`/`P4f`/`P4g`) | `ONLINE_CAUSAL` (`causally_deployable: true`) |
| `M0b-Static-GSDR-0.90` | $\alpha_t \equiv 0.90$ (`0` AdEx) | Strongest prior static mixed baseline (`P4f`) | `ONLINE_CAUSAL` (`causally_deployable: true`) |
| `M1-Constant-Nominal` | $\alpha_t \equiv \alpha_0 = 0.65$ | Original `P5b` constant baseline | `ONLINE_CAUSAL` (`causally_deployable: true`) |
| `M2-Constant-RealizedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{M5}}$ (exact per-seed realized mean of `M5`) | Pure DC mixing contribution ($\operatorname{Cov}(\alpha_t, S_t - R_t) = 0$) | `EX_POST_MECHANISTIC_CONTROL` (`causally_deployable: false`) |
| `M3-Shuffled-Endog` | Random permutation of `M5`'s $\alpha_t$ sequence | Exact marginal distribution without temporal autocorrelation or alignment | `EX_POST_MECHANISTIC_CONTROL` (`causally_deployable: false`) |
| `M4-CircularShift-Endog` | Circular time shift of `M5`'s $\alpha_t$ by frozen lag $\tau \in [T/4, 3T/4]$ | Exact marginal distribution, duty cycle & autocorrelation without instantaneous alignment | `EX_POST_MECHANISTIC_CONTROL` (`causally_deployable: false`) |
| `M5-Endog-OpenLoop` | Strictly causal PING phase $\hat{\theta}_{\mathrm{endog}}(t)$ from `jaxfne==0.5.17` `simulate_adex` driving `oscillatory_agsdr_optax_transform` (no feedback to AdEx) | Open-loop endogenous oscillatory coordination | `ONLINE_CAUSAL` (`causally_deployable: true`; `0.0` future-leakage verified) |
| `M6-Endog-ClosedLoop` | Live reciprocal coupling: optimizer step updates AdEx E–I drive/conductance online inside the coupled simulation loop within the `T27b` margin | Level 4 live reciprocal endogenous adaptation | `ONLINE_CAUSAL` (`causally_deployable: true`; `0.0` future-leakage verified) |
| `M7-ClosedLoop-Replay` | Records `M6`'s nominal $\alpha_t^{(M6,\text{nom})}$ sequence and replays it open-loop (zero live feedback) under perturbations `P1` & `P2` | Isolates live reciprocal adaptation (`M6 - M7`) from static closed-loop trajectory shift | `EX_POST_MECHANISTIC_CONTROL` (`causally_deployable: false`) |

**Causal availability audit rule:** `M2`, `M3`, `M4`, and `M7` are strictly retrospective mechanistic controls (`causally_deployable: false`) and are never reported as deployable online optimizers. Both `M5` and live-coupled `M6` phase extractors must pass an automated `0.0`-future-leakage unit test before any result is accepted.

---

## 3. Frozen Design Parameters, Perturbations & Computational Budgets

- **Inferential unit:** Independent paired training run indexed by seed $s$ (identical dataset split, initial weights, minibatch sequence, and AdEx connectivity/noise realization across all 9 arms for seed $s$).
- **Seed count & schedule:** Fixed single-pass **$n = 12$ paired seeds**, `SEEDS_P5C = [7101..7112]` (`df = 11`, two-sided $t_{0.975,11} = 2.2010$, one-sided TOST $t_{0.95,11} = 1.7959$), strictly disjoint from `P5a`/`P5b` seeds `[7001..7008]` and strictly disjoint from locked `seed 2026`.
- **Stopping rule:** Strict **single-pass execution** of all 12 seeds across all 9 arms and perturbation regimes; zero interim peeking, zero adaptive seed extension, zero mid-run hyperparameter retuning.
- **Tasks (non-saturated regimes frozen pre-execution):**
  1. **10% sparse LIF SNN** (`24 -> 48(LIF, T=12) -> 6`, `batch_size = 48`, `180` steps; `M0a` prior baseline ~`74–77%`).
  2. **Optax JIT MLP** (`16 -> 24 -> 4`, `batch_size = 24`, `180` steps), with fixed pre-execution task noise calibrated once on a throwaway smoke seed (not in `[7101..7112]`) so `M0a-Supervised-AdamW` sits in a non-saturated **`75–88%`** regime (avoiding `P5b`'s `98.6%` ceiling).
- **Independently specified perturbations (frozen pre-execution, zero tuning to `M6`):**
  - `Nominal`: Unperturbed baseline trajectory.
  - `P1` (**Phase jump**): Sudden $+\pi/2$ sensory excitability phase step at step $t = 90$.
  - `P2` (**Noise burst**): $2.5\times$ transient sensory gradient noise spike across steps $t \in [60, 120]$.
  - Both `M6` and `M7` execute under `Nominal`, `P1`, and `P2` on matched seeds `[7101..7112]`.
- **Computational budget:** Fixed `180` optimization steps/run; `1` supervised gradient evaluation/step across all 9 arms; `1` auxiliary evaluation/step for mixed arms (`0` for `M0a`); AdEx network `N_E = 80, N_I = 20 PV`, `dt = 0.2 ms`, `2.5 s` (`500 ms` burn-in, `12,500` steps), executed under `suite_lock.py --ram-gb 12 --cpus 4`.

---

## 4. Operationalized Contrasts, Multiplicity Families & Three-Outcome Decision Rule

### 4.1 Multiplicity Families (Per Task)
- **Family A — Co-Primary Mechanistic Identification (Intersection–Union Test, IUT; Holm–Bonferroni also reported):**
  - Co-primary 1 (DC-controlled): $\Delta_{\mathrm{DC}} = \text{Acc}(M5) - \text{Acc}(M2)$
  - Co-primary 2 (Temporal-alignment-controlled): $\Delta_{\mathrm{align}} = \text{Acc}(M5) - \text{Acc}(M4)$
- **Family B — Reciprocal Adaptation & Practical Utility (Holm–Bonferroni FWER $\alpha = 0.05$, $m = 5$ per task):**
  - `M6 - M7` under `P1` (phase-jump live reciprocal adaptation)
  - `M6 - M7` under `P2` (noise-burst live reciprocal adaptation)
  - `M6 - M5` under `Nominal`
  - `M5 - M0a` (vs. strongest prior pure-supervised static baseline)
  - `M5 - M0b` (vs. strongest prior static mixed baseline)

### 4.2 Frozen Meaningful-Effect ($\delta_{\mathrm{min}}$) & Equivalence ($\pm\Delta_{\mathrm{eq}}$) Margins
- **10% sparse LIF SNN:** $\delta_{\mathrm{min}} = +2.0\text{ pp}$ (`+0.020`), TOST equivalence margin $\Delta_{\mathrm{eq}} = \pm 1.5\text{ pp}$ (`[-0.015, +0.015]`).
- **Optax JIT MLP (non-saturated):** $\delta_{\mathrm{min}} = +1.5\text{ pp}$ (`+0.015`), TOST equivalence margin $\Delta_{\mathrm{eq}} = \pm 1.0\text{ pp}$ (`[-0.010, +0.010]`).

### 4.3 Strict Three-Outcome Decision Rule (Mechanistic Identification)
1. **`MECHANISTIC_SUPERIORITY`:** **BOTH** `M5 - M2` and `M5 - M4` paired 95% CIs lie strictly above `0` **AND** both point estimates satisfy $\ge +\delta_{\mathrm{min}}$.
2. **`MECHANISTIC_EQUIVALENCE_OR_FALSIFIED`:** At least one of `M5 - M2` or `M5 - M4` has its **entire paired 90% CI contained inside** $[-\Delta_{\mathrm{eq}}, +\Delta_{\mathrm{eq}}]$ (formal TOST equivalence at $\alpha = 0.05$) **OR** its paired 95% CI lies strictly below `0` (harm).
3. **`INCONCLUSIVE`:** Neither superiority nor TOST equivalence/harm holds (CI spans `0` and extends outside $\pm\Delta_{\mathrm{eq}}$). **Nonsignificance alone is explicitly classified `INCONCLUSIVE`, never mechanistic falsification.**

The same three-outcome structure (with Holm–Bonferroni-adjusted CIs) applies to `M6 - M7` under `P1`/`P2` for Level 4 reciprocal adaptation.

---

## 5. End-to-End Efficiency Accounting (Including AdEx Simulation Overhead)

Every arm reports both optimizer-only and **total end-to-end** compute cost:
- `t_opt_s`: optimizer + task forward/backward wall time.
- `t_adex_s`: `jaxfne==0.5.17` `simulate_adex` wall time (`0.0` for `M0a`, `M0b`, `M1`; amortized trace cost logged separately from per-run cost for `M5`; full live step-coupled simulation cost for `M6`).
- `t_total_s = t_opt_s + t_adex_s`, `adex_overhead_fraction = t_adex_s / t_total_s`, `overhead_vs_m0a_pct`, accuracy-per-second, and AUAC-per-second relative to `M0a-Supervised-AdamW`.

---

## 6. Empirical Audit of Lean `T26b–T27b` & Adaptive-$\alpha$ Assumptions

For `M5` and `M6`, `P5c` logs:
1. Realized mixing moments: $\bar{\alpha}$, $\operatorname{std}(\alpha_t)$, skewness, lag-1 autocorrelation, and empirical $\operatorname{Cov}(\alpha_t, S_t - R_t)$ vs. DC term $\bar{\alpha}\mathbb{E}[S_t] + (1-\bar{\alpha})\mathbb{E}[R_t]$.
2. Adaptive-$\alpha$ second-moment coupling: empirical $\operatorname{Cov}(\alpha_t^2, \|S_t - R_t\|^2)$, $\langle g_t, \mu_{G,t}\rangle$, $\mathbb{E}\|G_t\|^2$, and finite-difference local smoothness proxy $L_{\mathrm{emp}}$.
3. Live AdEx phase sensitivity (`M6`): empirical $|\varphi_{t+1} - \varphi_t| / (\eta\|G_t\|)$ measured directly on the live coupled AdEx circuit (replacing `P5b`'s quadratic surrogate), plus in-basin fraction $|\varphi_t - \psi| < \pi/2$ and causal PLV $r$.
4. Task metrics: held-out accuracy/loss, convergence speed (AUAC & steps-to-threshold), gradient evaluations, and end-to-end wall-clock cost.

---

## 7. Authorization Sign-Off & Single-Pass Execution Receipt (2026-12-18)

- **Owner authorization:** Hamm `APPROVED` at protocol revision `493aaf765909fdea213223ff06bd2d5dc122aeda` (2026-12-18).
- **Execution state:** `p5c_executed: true` (`results/agsdr/agsdr_p5c_mechanistic_identification_v1.json`, `results/agsdr/fig_agsdr_p5c_mechanistic_identification.png`, `jaxfne==0.5.17`, `optax==0.2.9`, `n=12` seeds `[7101..7112]`, `runtime_s=174.62`).
- **Pre-execution smoke (throwaway seed `9999`):** `step_vs_simulate_adex_spike_mismatches = 0` (bit-exact parity between live `M6` `adex_step` and `M5` `simulate_adex`); `0.0` future leakage verified on `CausalEIPhaseTracker`.
- **Pillar 1 — Mechanistic Identification (`Family A`, IUT `{M5 - M2, M5 - M4}`):**
  - **LIF SNN (`delta_min=+2.0 pp`, `delta_eq=±1.5 pp`):** **`INCONCLUSIVE`** — `M5 - M2 = -1.67 pp` (95% CI `[-4.16, +0.82]`, 90% CI `[-3.70, +0.37]`, `p=0.169`, `p_holm=0.286`), `M5 - M4 = -1.56 pp` (95% CI `[-3.73, +0.62]`, 90% CI `[-3.33, +0.22]`, `p=0.143`, `p_holm=0.286`). All 3 superiority tiers `False`; TOST `False`.
  - **Optax MLP (`delta_min=+1.5 pp`, `delta_eq=±1.0 pp`):** **`INCONCLUSIVE`** — `M5 - M2 = -0.57 pp` (95% CI `[-1.65, +0.50]`, 90% CI `[-1.45, +0.31]`, `p=0.266`, `p_holm=0.533`), `M5 - M4 = +0.36 pp` (95% CI `[-1.24, +1.97]`, 90% CI `[-0.94, +1.67]`, `p=0.626`, `p_holm=0.626`). All 3 superiority tiers `False`; TOST `False`.
- **Pillar 2 — Reciprocal Adaptation (`M6` vs `M7` under `P1`/`P2`, `Family B` Holm–Bonferroni `m=5`):**
  - **P1 ($+\pi/2$ phase jump):** MLP `M6 - M7 = +1.15 pp` (95% CI `[+0.29, +2.01]`, unadjusted `p=0.0137`, **`p_holm=0.0684`** — unadjusted statistical superiority only, fails Holm–Bonferroni and `< +1.5 pp`); SNN `M6 - M7 = +3.39 pp` (95% CI `[-0.03, +6.80]`, `p=0.0515`, `p_holm=0.1546`).
  - **P2 ($2.5\times$ noise burst) & Nominal (`M6 - M5`):** All CIs span zero (`p_holm >= 0.240`).
- **Pillar 3 — Competitive Performance (`M5` vs `M0a`/`M0b`, `Family B` Holm–Bonferroni `m=5`):**
  - **LIF SNN:** `M5` (`0.6928`) is **statistically significantly worse** than BOTH `M0a-Supervised-AdamW` (`0.7356`, `-4.28 pp [-6.83, -1.72]`, `p_holm=0.0180`) and `M0b-Static-GSDR-0.90` (`0.7228`, `-3.00 pp [-5.11, -0.89]`, `p_holm=0.0382`).
  - **Optax MLP:** `M5` (`0.7203`) vs `M0a` (`0.7156`, `+0.47 pp`, `p_holm=0.925`) and `M0b` (`0.7219`, `-0.16 pp`, `p_holm=0.925`) are null.
- **Pillar 4 — Total-Cost Efficiency (including `jaxfne==0.5.17` AdEx overhead):**
  - **LIF SNN:** `M0a` `0.219 s` (`3.36 acc/s`) vs `M5` `0.484 s` (`+121.4%`, `38.3%` AdEx, `1.43 acc/s`) vs `M6` `0.878 s` (`+301.2%`, `84.7%` live AdEx, `0.80 acc/s`).
  - **Optax MLP:** `M0a` `0.498 s` (`1.44 acc/s`) vs `M5` `0.836 s` (`+67.7%`, `22.2%` AdEx, `0.86 acc/s`) vs `M6` `1.022 s` (`+105.0%`, `45.4%` live AdEx, `0.70 acc/s`).
