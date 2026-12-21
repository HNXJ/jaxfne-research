# Jacobian-Fusion Gauss–Newton with Rockafellar AL (`Block C`, Downstream Research)

- **Trigger:** Block B F0 (`results/agsdr/agsdr_f0_adex_gradient_audit_v1.json`) established on a real recurrent E–I AdEx network (`jaxfne==0.5.17`) that:
  1. Surrogate gradients (`S-STE(beta=0.5)`) are **anti-aligned** (`cos = -0.177` overall, `-0.331` late) and cause `AdamW` to diverge `26×–70×` (`0.072 -> 1.92–5.06`).
  2. Residual Jacobians are severely ill-conditioned (`median κ(J_ref) = 235.9`, `κ(J_ad) = 771.9`).
  3. On RTX A4000, a `vmap`'d batch of `2d × 4 seeds = 48` antithetic forward AdEx simulations (`133.3 ms`) is **faster** than a single `jax.grad` backward pass (`151.6 ms`).
- **Scope:** Strictly downstream in `jaxfne-research` (`jomission/jacobian_fusion_gn.py`). No upstream `jaxfne` promotion without independent qualification.

## 1. Stochastic Objective & Smooth Constraints
Given residual vector $\rho(\theta; \xi) \in \mathbb{R}^m$ under simulation noise realization $\xi$, weight matrix $W \succ 0$, and smooth inequality constraints $h_k(\theta) \le 0$:
$$
L_\sigma(\theta) = \frac{1}{2}\,\mathbb{E}_{\xi,\varepsilon}\!\left[\|\rho(\theta + \sigma\varepsilon; \xi)\|_W^2\right] + \sum_{k=1}^r \frac{\max(0, \mu_k + \lambda_k h_k(\theta))^2 - \mu_k^2}{2\lambda_k}.
$$
The Rockafellar augmented-Lagrangian term is $C^1$-smooth across active boundaries $h_k(\theta^*) = 0$ (eliminating the $O(\mathrm{lr})$ chattering of $\mu_k \max(0, h_k)$) and identically zero with zero gradient at strictly feasible interior points with $\mu_k = 0$.

## 2. Antithetic CRN Finite-Difference Estimand
On an orthonormal subspace $U \in \mathbb{R}^{d \times k}$ (full basis $U = I_d$ when $d$ is small), draw $M$ shared simulation noise seeds $\{\xi_m\}_{m=1}^M$. For each seed $m$ and column $i \in \{1, \dots, k\}$,
$$
J_{\mathrm{zo}}^{(m)}[:, i] = \frac{\rho(\theta + \sigma U e_i; \xi_m) - \rho(\theta - \sigma U e_i; \xi_m)}{2\sigma}.
$$
Define the CRN sample mean and diagonal/elementwise sampling variance:
$$
\bar{J}_{\mathrm{zo}} = \frac{1}{M} \sum_{m=1}^M J_{\mathrm{zo}}^{(m)}, \qquad
\Sigma_\eta = \frac{1}{M(M-1)} \sum_{m=1}^M \big(J_{\mathrm{zo}}^{(m)} - \bar{J}_{\mathrm{zo}}\big)^2.
$$

## 3. Error Covariance & Shrinkage Fusion Gain
Let $J_{\mathrm{ad}}$ be the surrogate prior Jacobian (`jax.jacfwd`). Define the residual discrepancy $\Delta = \bar{J}_{\mathrm{zo}} - J_{\mathrm{ad}} U$. Its expected squared magnitude satisfies $\mathbb{E}[\Delta^2] = E^2 + \Sigma_\eta$, so the empirical-Bayes surrogate-bias variance estimate is
$$
\hat{s}_e^2 = \max\!\big(0,\; \Delta^2 - \Sigma_\eta\big) \quad\text{(per residual row or pooled scalar, EMA-smoothed)}.
$$
The minimum-MSE shrinkage (Kalman) fusion gain is
$$
K = \frac{\hat{s}_e^2}{\hat{s}_e^2 + \Sigma_\eta + \varepsilon_0} \in [0, 1], \qquad
\hat{J} = J_{\mathrm{ad}} U + K \odot (\bar{J}_{\mathrm{zo}} - J_{\mathrm{ad}} U).
$$
**Exact analytical limits:**
- **Exact AD (`J_ad = J_true`, noise-free):** $\Delta \to 0 \implies K \to 0 \implies \hat{J} = J_{\mathrm{ad}} U$ (recovers Surrogate Gauss–Newton).
- **Anti-aligned / biased AD (`s_e^2 ≫ Σ_η`):** $K \to 1 \implies \hat{J} = \bar{J}_{\mathrm{zo}}$ (recovers Derivative-Free Gauss–Newton automatically).
- **Rotation equivariance:** For any orthogonal rotation $Q$ of $\theta$, $Q^\top \hat{J}^\top W \hat{J} Q$ transforms covariantly, unlike diagonal preconditioning.

## 4. Levenberg–Marquardt Trust Region & Dual Update
Solve the damped normal equations in the subspace:
$$
\delta = -U \big(\hat{J}^\top W \hat{J} + \mu_{\mathrm{lm}} \max(\mathrm{mean}(\mathrm{diag}(H)), 10^{-4}) I_k + \mathrm{AL\ curvature}\big)^{-1} \big(\hat{J}^\top W \bar{\rho}_0 + g_{\mathrm{AL}}\big),
$$
clamped to trust-region radius $\|\delta\|_2 \le \Delta_{\max}$. Evaluate the gain ratio
$$
\rho_{\mathrm{tr}} = \frac{L(\theta; \xi) - L(\theta + \delta; \xi)}{q(0) - q(\delta)}
$$
on the **same CRN seeds** $\xi$. Accept $\theta \leftarrow \theta + \delta$ and shrink $\mu_{\mathrm{lm}}$ if $\rho_{\mathrm{tr}} > 0.1$; otherwise reject and increase $\mu_{\mathrm{lm}}$ (and shrink $\Delta_{\max}$). Final reported losses are always evaluated on **disjoint independent evaluation seeds**.
