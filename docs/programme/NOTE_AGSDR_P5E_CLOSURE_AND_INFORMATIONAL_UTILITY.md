# AGSDR-P5e Closure, Informational Utility of Auxiliary Signals, and Distinct Mechanism Proposal

- **Status:** `CLOSED` (`2026-12-20`, `HNXJ/jaxfne-research`)
- **Frozen Receipt:** `results/agsdr/agsdr_p5e_beat_all_validation_v1.json` (SHA-256 `4e9b06968a7858d8a80b4efb27f13b2319897ac6b3d96bf7bb06141b1d381654`, `n=12`, `SEEDS_P5E = [7301..7312]`, `jaxfne==0.5.17`, `title_gating.passed = false`)
- **Disposition:** Concluded without retuning or another Beat-All sweep. All negative and inconclusive results are preserved verbatim.

---

## 1. Informational Utility of Linearly Mixed Auxiliary Signals ($G_t = \alpha_t S_t + (1 - \alpha_t) R_t$)

Let the supervised gradient be $S_t = g^* + \xi_S$ ($\mathbb{E}[\xi_S] = 0$, $\mathrm{Cov}(\xi_S) = \Sigma_S$) and the auxiliary signal be $R_t = g^* + b_R + \xi_R$ ($\mathrm{Cov}(\xi_R) = \Sigma_R$, $\mathrm{Cov}(\xi_S, \xi_R) = C_{SR}$), evaluated under a positive-definite preconditioner metric $M$ (e.g., diagonal AdamW $M = \mathrm{diag}(v_t)^{-1/2}$). Define the per-step risk
$$
\mathcal{R}_M(\alpha) = \alpha^2 V_S + (1-\alpha)^2 (V_R + B_R^2) + 2\alpha(1-\alpha) C,
$$
where $V_S = \mathrm{tr}(M\Sigma_S)$, $V_R = \mathrm{tr}(M\Sigma_R)$, $B_R^2 = \|b_R\|_M^2$, and $C = \mathrm{tr}(M C_{SR})$.

### Condition 1 — Advantage Over Wall-Clock-Matched Pure Supervised Optimization (`M0a-WallMatched`)
If evaluating $R_t$ every $K_R$ steps multiplies per-step wall-clock cost by $c_{\mathrm{cost}} = (T_S + T_R / K_R) / T_S > 1$, then pure supervised optimization executes $c_{\mathrm{cost}}$ steps per mixed step. In the variance-dominated regime, static convex mixing at $\alpha^*$ strictly beats wall-clock-matched pure $S_t$ only if
$$
\frac{\mathcal{R}_M(\alpha^*)}{\mathcal{R}_M(1)} < \frac{1}{c_{\mathrm{cost}}}
\iff
\frac{(V_S - C)^2}{V_S (V_S + V_R + B_R^2 - 2C)} > 1 - \frac{1}{c_{\mathrm{cost}}}.
$$
- **Exact diagnosis of `P5e` clean `B1` failure:** At $K_R = 1$, $c_{\mathrm{cost}} = 2.0$ (`240` vs `120` steps), so the right-hand side requires $> 50\%$ MSE reduction. On clean full-observation `B1`, $V_S \approx 0$ while $B_R^2 > 0$ (the zero-centered prior pulls against off-center $\theta^* \sim \mathcal{U}([+0.15, +0.95]^6)$), making the inequality **algebraically impossible to satisfy**. Consequently, `0/5` candidates (`E1–E5`) cleared the unmasked $10\%$ `B1` non-inferiority gate against `M0a-WallMatched-AdamW-WD` (`0.3837` vs `0.5011–0.6092`).

### Condition 2 — Dynamic Advantage Over Matched-Mean Constant Mixing (`N2-MatchedMean`)
Let $\alpha_t^* = \arg\min_{\alpha\in[0,1]} \mathcal{R}_{M,t}(\alpha)$ and $D_t = V_{S,t} + V_{R,t} + B_{R,t}^2 - 2C_t > 0$. By exact quadratic expansion around $\alpha_t^*$, an online estimator $\hat\alpha_t$ with time-mean $\bar\alpha = \mathbb{E}_t[\hat\alpha_t]$ strictly beats its matched-mean constant control `N2` ($\alpha \equiv \bar\alpha$) **if and only if**
$$
\mathbb{E}_t[\mathcal{R}_{M,t}(\hat\alpha_t)] - \mathbb{E}_t[\mathcal{R}_{M,t}(\bar\alpha)]
= \mathbb{E}_t\!\left[D_t (\hat\alpha_t - \alpha_t^*)^2\right] - \mathbb{E}_t\!\left[D_t (\bar\alpha - \alpha_t^*)^2\right] < 0.
$$
- **Exact diagnosis of `N2 > E2` across all four Track 2 regimes (`B1–B3b`):** In `agsdr_p5e_beat_all_validation_v1.json`, `N2-MatchedMean` beat `E2-Whitened-AdamAGSDR` on `B1` (`0.5257` vs `0.5428`), `B2` (`0.8109` vs `1.0233`), `B3a` (`0.8853` vs `1.0805`), and `B3b` (`0.7481` vs `1.0234`). Single-trajectory EMA variance estimation introduces estimation error $\mathbb{E}_t[(\hat\alpha_t - \alpha_t^*)^2]$ exceeding the true temporal variance $\mathrm{Var}_t(\alpha_t^*)$, while the physiological-box auxiliary probe (`act_e in [0.04, 0.18]`, `v_mean in [-72, -45] mV`) has **zero Fisher information** about $\theta^*$ inside the feasible interior — leaving only the biased prior term $0.05\,\|\theta - \theta_0\|^2$.

---

## 2. Genuinely Distinct Mechanism Proposal (Pre-Experiment Design Only)

Linear convex gradient mixing $G_t = \alpha_t S_t + (1-\alpha_t) R_t$ is structurally handicapped whenever $R_t$ is biased ($B_R^2 > 0$) or costs $O(T_S)$ per step. Before requesting any future experiment, we propose a **strictly distinct mechanism**:

### Active-Set Physiological Barrier + Sparse Curvature Preconditioning (`ASPB-SCP`)
1. **Zero-Interior-Bias Active-Set Barrier (replaces linear gradient mixing):** Formulate label-free physiological bounds $h_k(\theta) \le 0$ (firing-rate band, subthreshold voltage stability, monotonicity) as an **exact active-set proximal/barrier projection** rather than an additive penalty:
   $$
   \Delta \theta_t^{\mathrm{barrier}} = -\eta_t \sum_k \lambda_k \max(0, h_k(\theta_t)) \nabla h_k(\theta_t).
   $$
   Inside the physiological interior ($h_k(\theta_t) \le 0$ for all $k$), $\Delta \theta_t^{\mathrm{barrier}} \equiv 0$ identically — guaranteeing **exact zero bias** on clean stationary tasks (`B1`) and zero pull toward arbitrary prior centers.
2. **Event-Triggered Sparse Curvature Preconditioning ($K_R \gg 1$):** Instead of mixing $R_t$ into the update *direction*, use the label-free probe exclusively on a sparse schedule ($K_R \ge 10$, $c_{\mathrm{cost}} \le 1.10$) to update a low-rank Gauss–Newton / Fisher preconditioner $M_t^{-1}$ on the data-unobserved subspace (e.g., passive/axial vs ionic stiffness), preserving the exact stationary fixed point $\nabla L_{\mathrm{sup}}(\theta^*) = 0$.

### Mandatory Falsification Criteria Before Any Future Execution
- **F1 (Clean stationary non-inferiority):** Under matched wall-clock budget and identical LR/WD schedule, `ASPB-SCP` must pass unmasked $5\%$ non-inferiority on `B1` (`theta_err_l2` and `heldout_lfp_rmse`) with $\Delta \theta^{\mathrm{barrier}} \equiv 0$ once inside the feasible set.
- **F2 (Out-of-band recovery):** Starting from an unphysiological burst/silent initialization ($h_k(\theta_0) > 0$), `ASPB-SCP` must outperform both `AdamW-WD` and best static GSDR under matched wall-clock time.
- **F3 (No-retuning pre-registration):** Any future execution requires an unsigned protocol spec + owner SHA authorization; no experiment is requested here.
