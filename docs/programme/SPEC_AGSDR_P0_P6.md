# SPEC_AGSDR_P0_P6 — Adaptive GSDR (AGSDR) Programme Specification

**Programme:** AGSDR (Fifth scientific programme in `jaxfne-research`)  
**Title:** *Adaptive GSDR: Conditional Advantages, Computational Trade-Offs, and Information Limitations of Dynamic Gradient Mixing*  
**Status:** `72/100` (`AGSDR-P0` through `AGSDR-P6` verified with T1–T16 in Lean 4.28.0).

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
All 27 theorems (`T1`–`T16`) proved in `AgsdrLean/AdaptiveMixing.lean` under standard Lean axioms `[propext, Classical.choice, Quot.sound]`:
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

---

## 4. Programme Ordering (`AGSDR-P0`–`AGSDR-P6`)
| Stage | Objective | Status |
| --- | --- | --- |
| `AGSDR-P0` | Recover canonical GSDR definitions | Complete |
| `AGSDR-P1` | Derive statistical weighting and descent conditions | Complete |
| `AGSDR-P2` | Lean 4 formalization of T1–T16 (27 theorems) | Complete (verified) |
| `AGSDR-P3` | Analytical & synthetic stochastic-gradient validation | Complete (verified) |
| `AGSDR-P4` | Controlled ANN learning benchmarks (Oracle vs. Practical, non-saturated, matched budgets) | Complete (`results/agsdr/agsdr_p4_ann_benchmarks_v1.json`) |
| `AGSDR-P4b` | Sequential 2-task continual learning with `AGSDR-W` (weight-drift) and `AGSDR-X` (activity) rules | Complete (`results/agsdr/agsdr_p4b_continual_v1.json`) |
| `AGSDR-P4c` | Nonstationary regimes (55% sup noise, adversarial $R_t$, 5% label availability) & 5-task CL vs. tuned static sweep ($\alpha \in \{0.10, 0.25, 0.50, 0.75, 0.90\}$), schedules, `EWC-AdamW` ($\lambda=25$), `Replay-AdamW` (stored labels), and FLOPs/wall-clock accounting | Complete (`results/agsdr/agsdr_p4c_nonstationary_v1.json`) |
| `AGSDR-P4d` | Compute/wall-time-matched `AdamW`/`SGD`, multiscale $K$-step (`K in {1, 5, 10, 20}`), unseen 4-phase transition, and conventional ANN (`Two-Moons`, `Digits 8x8`) benchmarks | Complete (`results/agsdr/agsdr_p4d_multiscale_and_ann_v1.json`) |
| `AGSDR-P4e` | Two-timescale sparse auxiliary $(K_R, K_\alpha)$, anytime AUAC trajectories, paired 95% CIs vs. `Best-Static-GSDR`, matched-info `Pi-Model` SSL baselines, and sparse LIF SNN `AGSDR-X` verification | Complete (`results/agsdr/agsdr_p4e_two_timescale_and_trajectories_v1.json`) |
| `AGSDR-P5` | SNN and biologically motivated learning (LIF + surrogate BPTT + local Oja/BCM) | Complete (`results/agsdr/agsdr_p5_snn_benchmarks_v1.json`) |
| `AGSDR-P6` | Mechanistic interpretation and manuscript | Complete (`paper/jomission_agsdr/main.pdf`) |
