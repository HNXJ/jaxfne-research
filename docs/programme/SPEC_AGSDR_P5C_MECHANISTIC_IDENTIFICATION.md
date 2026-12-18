# SPEC_AGSDR_P5C_MECHANISTIC_IDENTIFICATION — Prospective Mechanistic Identification Protocol

- **Status:** `PROPOSED — UNSIGNED, AWAITING OWNER AUTHORIZATION (NOT EXECUTED)`
- **Date:** `2026-12-18`
- **Programme:** `AGSDR` (`HNXJ/jaxfne-research`)
- **Pinned execution authority:** `jaxfne==0.5.17` + `optax==0.2.9` (`/home/hamm/.venvs/jaxfne/bin/python`)
- **Baseline preserved unchanged:** `results/agsdr/agsdr_p5b_endogenous_ei_v1.json` (`c1ccae51`), `formal/agsdr_lean/` (`T1–T27`, 46 theorems).
- **Hard holds preserved:** `seed 2026` locked, `OGLO` omission firewall, `JaxFNE` in `maintenance_only`, zero retrospective preregistration, zero arXiv/PyPI/main actions.

---

## 1. Scientific Question & Motivation

For an oscillatory mixing update $G_t = \alpha_t S_t + (1 - \alpha_t) R_t$, the expected update decomposes exactly as:
$$\mathbb{E}[G_t] = \bar{\alpha}\,\mathbb{E}[S_t] + (1 - \bar{\alpha})\,\mathbb{E}[R_t] + \operatorname{Cov}(\alpha_t, S_t - R_t).$$

`AGSDR-P5b` (`c1ccae51`) established endogenous PING oscillation generation in `jaxfne==0.5.17`, open-loop optimizer modulation, and quadratic-surrogate feedback stability, but left two mechanistic questions confounded:
1. **Static DC mixing vs. temporal coordination:** Non-sinusoidal spiking duty cycles shifted realized $\bar{\alpha}$ from `0.650` to `0.566` (`C4`/`C2`) and `0.725`/`0.771` (`C6`). On the only mean-matched aligned-vs-shuffled pair (`C4` vs `C2`), 95% CIs spanned zero on both tasks.
2. **Open-loop modulation vs. live reciprocal computation:** `P5b` did not test whether live bidirectional coupling between optimizer updates and the recurrent AdEx E–I circuit yields computational gains over open-loop modulation.

`AGSDR-P5c` isolates these mechanisms with zero additional theorem counts and zero hyperparameter retuning across arms.

---

## 2. Six Matched Conditions (`M1–M6`)

All arms share identical task splits, initial weights, optimizer hyperparameters (`optax.adamw`), step budgets, and paired seeds (`SEEDS_P5C = [7001..7008]`, `n = 8`, or owner-specified seed schedule). Every arm has `is_oracle: false`.

| Condition | Definition of $\alpha_t$ | Mechanism Isolated |
| --- | --- | --- |
| `M1-Constant-Nominal` | $\alpha_t \equiv \alpha_0 = 0.65$ | Original constant baseline |
| `M2-Constant-RealizedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{M5}}$ (exact per-seed realized mean of `M5`) | Pure DC mixing contribution ($\operatorname{Cov}(\alpha_t, S_t - R_t) = 0$) |
| `M3-Shuffled-Endog` | Random permutation of `M5`'s $\alpha_t$ sequence | Exact marginal distribution ($\bar{\alpha}, \mathrm{std}(\alpha)$, skew) without temporal autocorrelation or alignment |
| `M4-CircularShift-Endog` | Circular time shift of `M5`'s $\alpha_t$ by half-period / random non-zero lag $\tau \in [T/4, 3T/4]$ | Exact marginal distribution, duty cycle, and temporal autocorrelation without instantaneous phase alignment |
| `M5-Endog-OpenLoop` | Strictly causal PING phase $\hat{\theta}_{\mathrm{endog}}(t)$ from `jaxfne==0.5.17` `simulate_adex` driving `oscillatory_agsdr_optax_transform` (no feedback to AdEx) | Open-loop endogenous oscillatory coordination |
| `M6-Endog-ClosedLoop` | Live reciprocal coupling: optimizer step updates AdEx E–I drive/conductance online inside the coupled simulation loop within the `T27b` margin | Level 4 reciprocal endogenous computation |

---

## 3. Prospective Primary Estimands, Multiplicity & Falsifiers

- **Primary Estimand 1 (Open-Loop Temporal Coordination):**
  $$\Delta_{\mathrm{mech}} = \text{Acc}(M5) - \max\!\bigl(\text{Acc}(M2),\ \text{Acc}(M4)\bigr)$$
  evaluated separately on the 10% sparse LIF SNN and the Optax JIT MLP (paired across seeds, `df = n - 1`).
- **Primary Estimand 2 (Level 4 Reciprocal Computation):**
  $$\Delta_{\mathrm{recip}} = \text{Acc}(M6) - \text{Acc}(M5).$$
- **Multiplicity Control:** Report both unadjusted paired 95% $t$-CIs and **Holm–Bonferroni** familywise-adjusted $p$-values across the planned contrast family (`{M5 vs M2, M5 vs M4, M5 vs M3, M6 vs M5}` per task). Never claim superiority from unadjusted CIs that fail Holm–Bonferroni or from non-significant contrasts.
- **Explicit Falsifiers (pre-registered before execution):**
  1. **DC-mixing falsifier:** If `M2-Constant-RealizedMean` matches or exceeds `M5` (i.e., `M5 - M2` Holm-adjusted CI covers zero or is negative), static DC mixing explains the effect and oscillatory coordination is **not** necessary.
  2. **Temporal-alignment falsifier:** If `M4-CircularShift-Endog` matches or exceeds `M5`, marginal/autocorrelated $\alpha_t$ fluctuations—not instantaneous phase alignment—explain the effect.
  3. **Reciprocal-computation falsifier:** If `M6 - M5` fails to exceed zero after Holm–Bonferroni correction (or degrades phase alignment), Level 4 reciprocal computation is **not** established.

---

## 4. Empirical Audit of Lean `T26b–T27b` Assumptions

Alongside task metrics, `P5c` logs direct empirical diagnostics testing whether the AdEx–optimizer system satisfies the hypotheses encoded in Lean `T26b–T27b`:
1. **Update decomposition:** Empirical $\bar{\alpha}$, $\operatorname{std}(\alpha_t)$, skewness, lag-1 autocorrelation, and realized $\operatorname{Cov}(\alpha_t, S_t - R_t)$ vs. DC term $\bar{\alpha}\mathbb{E}[S_t] + (1-\bar{\alpha})\mathbb{E}[R_t]$.
2. **Smoothness & descent alignment (`T26b`):** Empirical $\langle g_t, \mu_{G,t} \rangle$, $\mathbb{E}\|G_t\|^2$, and local finite-difference smoothness proxy $L_{\mathrm{emp}}$.
3. **Live AdEx phase sensitivity (`T27b`):** Empirical $|\varphi_{t+1} - \varphi_t| / (\eta \|G_t\|)$ measured directly on the live coupled AdEx E–I circuit in `M6` (replacing `P5b`'s quadratic surrogate), plus in-basin fraction $|\varphi_t - \psi| < \pi/2$ and realized PLV $r$.
4. **Full resource & convergence accounting:** Final held-out accuracy/loss, convergence speed (AUAC and steps to threshold), gradient evaluations, and wall-clock/compute cost.

---

## 5. Authorization Sign-Off

- **Owner authorization required before execution:** Hamm (`[ ] APPROVED` / `[ ] REVISE` / `[ ] DEFER`).
- **Execution state:** `p5c_executed: false`.
