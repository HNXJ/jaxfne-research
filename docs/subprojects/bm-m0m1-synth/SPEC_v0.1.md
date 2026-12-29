# Specification: `BM-M0M1-SYNTH` — Gauge-Fixed Matched-Budget `M0` vs. `M1` Synthetic Comparator & `G0–G5` Contract (`v0.1`)

**Status:** `PROPOSED / PRE-EXECUTION` (awaiting owner ratification of `G1–G5` thresholds before any confirmatory run)  
**Author:** `HN`  
**Date:** `2026-12-28`  
**Engine:** `jaxfne==0.5.19`, `JAX_PLATFORMS=cpu`, `JAX_DEFAULT_MATMUL_PRECISION=highest` (`float64` for Jacobian/estimator checks)  
**Firewalls:** `empirical_omission_data_accessed = False` · `use_is_stim_flag = False` · strictly public synthetic / published targets only  
**Seed Allocation:** Dev namespace `[12601..12626]` · **Reserved Confirmatory (LOCKED / UNEXECUTED):** `[12627..12634]` ($n = 8$ min; recommend $n = 10$ `[12627..12636]` so exact two-sided sign-flip floor $2/2^{10} = 0.00195 \ll 0.05$)

---

## 1. Purpose: Closing the `M0` vs. `M1` Algebraic Gauge-Collapse Gap

A binary contrast between an unrestricted recurrent adaptation model ($M_0$) and an unrestricted predictive-state model ($M_1$) is algebraically non-identifiable: any smooth predictor $z_{\mathrm{pred}}(t)$ can be absorbed into $W_{\mathrm{rec}}\phi(x)$ or $W_{\mathrm{adapt}}a(t)$ under a latent basis change, and an unspecified error sign convention allows post-hoc fitting of both excited and suppressed omission responses.

`BM-M0M1-SYNTH` replaces the binary sketch with a **structurally restricted, gauge-fixed 5-tier model hierarchy** evaluated on a canonical 4-slot sequence omission grid (`AAAB`, `BBBA`, `RRRR`; 3 intact + 9 omission conditions; `531 ms` slot / `500 ms` delay, `1031 ms` onset interval; continuous non-reset state carry with background drive $u_{\mathrm{bg}}(t) > 0$ preserved during omission slots).

---

## 2. Gauge-Fixed 5-Tier Model Hierarchy

Let $u(t) = (u_1, \dots, u_K)^\top \in \mathbb{R}_{\ge 0}^K$ denote sensory feature channels plus background drive $u_{\mathrm{bg}}(t)$ on a shared `G0`/`G1`-qualified cortical substrate:

| Tier | Model Class | Structural Restriction / Gauge Fix | Key Falsifiable Invariant |
|---|---|---|---|
| **`M0a`** | Local contractive adaptation / STD | Feature-diagonal, strictly monotone decay ($\tau_{a,j}\dot{a}_{k,j} = -a_{k,j} + \phi_a(x_k, u_k)$); canonical $\kappa_a = g_a b_a$ removing `g_a × b_a` Lie symmetry; zero cross-feature coupling. | Cannot peak at $t_{\mathrm{omit}}+\tau_{\mathrm{lat}}$ shifting linearly with SOA, nor activate $k \neq s_{t-1}$. |
| **`M0b`** | Feature-blind temporal dynamics | Augments `M0a` with latent state $z_{\mathrm{time}}(t)$ driven strictly by total energy $\bar{u}(t) = \mathbf{1}^\top u(t)$ (permutation-invariant over features $S_K$). Sub-bases: `M0b-osc` (damped oscillator), `M0b-time` (Erlang/Weber elapsed-time chain), `M0b-count` (edge-triggered counter). | Strictly zero expected-identity selectivity ($A$ vs $B$) at matched total drive; pre-slot state identical on intact vs omitted slots. |
| **`M_rew`** | Reward-anticipation / value ramp | Discounted hazard $V(t) = \gamma^{T_{\mathrm{rew}}-t} R$ locked to trial-end reward delivery rather than sensory slot timing. | Shifts with variable post-$p_4$ reward hold; flattens under hold jitter. |
| **`M1a`** | Explicit temporal hazard / precision-weighted surprise | Explicit temporal expectation $\hat{\bar{u}}(t) \ge 0$ with **split nonnegative errors** $e^+(t) = [\bar{u} - \hat{\bar{u}}]_+$, $e^-(t) = \Pi(t)[\hat{\bar{u}} - \bar{u}]_+$, where precision $\Pi(t)$ tracks sequence predictability. | $e^-(t)$ suppressed on intact slots, released on omission, and scaled by $\Pi(t)$ at matched rhythmicity. |
| **`M1b`** | Feature-specific sensory-template predictor | Vector transition predictor $\hat{u}(t) = g_{\mathrm{feat}}(z_{\mathrm{pred}}(t)) \in \mathbb{R}_{\ge 0}^K$ driving feature-indexed split errors $e_k^+(t), e_k^-(t)$. | On heterogeneous omission (`AAA_` vs `BBB_`), decodes **unshown expected identity** ($B$ after `AAA`, $A$ after `BBB`), opposite in sign to echo ($A$). |

---

## 3. Matched-Complexity & Tri-Modal Observation Contract

1. **Four-way complexity & optimization parity:**
   - Raw parameter count parity ($|\theta(M_1)| = |\theta(M_0)|$) **and** Hessian/Fisher effective DOF parity $\mathrm{df}_{\mathrm{eff}}(\lambda) = \operatorname{tr}(H(H+\lambda I)^{-1})$ after quotienting exact `float64 jacfwd` nullspaces.
   - Mandatory **`1-DOF` / `2-DOF` competence floor**: every multi-area candidate is scored side-by-side against a `1-DOF` leaky tracker, `1-DOF` elapsed-time ramp, `1-DOF` reward ramp, and `2-DOF` damped oscillator.
   - Matched multistart evaluation budget, CV folds, and pinned compute precision (`highest`).
2. **Physically closed tri-modal observation operator (Gate `G2`):**
   - **Spikes:** `1 ms` population PSTHs via strictly linear signed contrasts (`LinearUnbiased`, avoiding quadratic noise-floor bias).
   - **Kirchhoff-closed & bipolar/CSD LFP:** assert $\max|\sum_c I_{m,c}| \le 10^{-14}$ in `float64`, report bipolar $\Delta\phi_k$ and 1D CSD, and audit every spectral/amplitude contrast with `LANSA T8B` constant-gain decomposition and endogenous cross-cell covariance $\rho$.
   - **Bias-corrected joint spike–field information:** PID decomposition ($U_{\text{spike}}, U_{\text{field}}, \mathrm{Red}, \mathrm{Syn}$) under circular block-shift nulls preserving $\tau_{\mathrm{corr}}$.

---

## 4. Mandatory Negative & Ablation Controls

- **`C0_Memoryless`:** static feedforward baseline (must fail `G3`/`G4`).
- **`C1_NoPlasticity_M1`:** `M1a`/`M1b` with frozen $z_{\mathrm{pred}}$ at matched conductance (must collapse to `M0a` or worse).
- **`C2_ShuffledBlock`:** marginal-pulse-preserving sequence-label permutation (must collapse structured-minus-random contrast to zero).
- **`C3_PostP4_Null`:** evaluate any apparent reversed-feature omission trace in the post-sequence window after $p_4$ where no stimulus is due (guards against mistaking slow opponent rebound for predictive pre-activation).
- **Kick-ladder & post-compile synapse checks:** verify perturbations clear `float32` ULP and assert realized non-zero synapse counts post-compilation (no silent `gcd` drops).

---

## 5. Proposed `G1–G5` Thresholds & Statistical Contract (For Owner Ratification)

- **Multiplicity & unit of inference:** Independent disjoint confirmatory seed ($n = 10$ recommended, two-sided exact sign-flip floor $2/2^{10} = 0.00195$), Holm-Bonferroni across declared primary contrasts, paired 95% $t$-CI, pre-run `MDE_80`, and **90% TOST equivalence** on $[-\delta, +\delta]$.
- **Decision rule for `G4`:** $\Delta\mathcal{L} = \mathcal{L}(M_0) - \mathcal{L}(M_1)$ evaluated on held-out conditions (including post-omission modulation `Q±`, SOA sweep `{750, 1031, 1400} ms`, and `AA__` double omission).
  - *Option A (Recommended):* $\delta = \max(\text{SESOI}, \mathrm{MDE}_{80})$ with `SESOI = 0.15` normalized held-out NLL units (or `0.25 Hz` PSTH RMSE) + 90% TOST equivalence declaring `M0_SUFFICIENT` when the 90% CI lies strictly inside $[-\delta, +\delta]$.
  - *Option B (Conservative):* $\delta = 0.30$ normalized NLL units, reporting `INCONCLUSIVE` whenever the 95% CI spans zero or crosses $\delta$.
- **Stop rule:** Single-shot execution on locked confirmatory seeds once authorized. Preserve all `M0_SUFFICIENT`, `INCONCLUSIVE`, or `M1_FAILURE` outcomes verbatim with zero retuning.
