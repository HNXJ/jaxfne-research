# ASPB-SCP: Theoretical Derivation, Curvature-Aware Utility Conditions, and Synthetic Qualification

- **Lineage:** `ASPB-SCP` (Active-Set Physiological Barrier + Sparse Curvature Preconditioning) — strictly distinct successor to `AGSDR-P5e` (`CLOSED`, see `docs/programme/NOTE_AGSDR_P5E_CLOSURE_AND_INFORMATIONAL_UTILITY.md`).
- **Date:** `2026-12-20`
- **Status:** Analytical & synthetic qualification only (synthetic seeds `[9001..9012]`); held biophysical seeds untouched pending unsigned `docs/programme/SPEC_ASPB_SCP_P1_CONFIRMATORY.md`.

---

## 1. Permanent Closure of Linear Gradient Mixing (`P5e`)

`AGSDR-P5e` (`results/agsdr/agsdr_p5e_beat_all_validation_v1.json`, `title_gating.passed = false`) established two structural obstructions to linear convex gradient mixing $G_t = \alpha_t S_t + (1 - \alpha_t) R_t$:

1. **Prior-bias obstruction on clean stationary tasks (`B1`):** Whenever $V_S \approx 0$ and the auxiliary probe carries non-zero bias $B_R^2 > 0$ (e.g., pulling toward an arbitrary center $\theta_0 \ne \theta^*$), any $\alpha < 1$ degrades asymptotic accuracy, and at $K_R = 1$ ($c_{\mathrm{cost}} = 2.0$), beating wall-clock-matched `AdamW-WD` is algebraically impossible.
2. **Estimation-variance obstruction (`N2 > E2`):** Online single-trajectory variance estimation error $\mathbb{E}_t[(\hat\alpha_t - \alpha_t^*)^2]$ exceeds $\mathrm{Var}_t(\alpha_t^*)$, allowing matched-mean constant mixing `N2` to beat adaptive `E2`.

`ASPB-SCP` abandons linear gradient mixing entirely. Instead, it separates **feasibility enforcement** (via an active-set barrier with zero interior bias) from **geometry conditioning** (via sparse positive-definite curvature preconditioning).

---

## 2. Formal Propositions

Let $L_{\mathrm{sup}}(\theta)$ be a differentiable supervised objective on $\theta \in \mathbb{R}^d$, and let $h(\theta) = (h_1(\theta), \dots, h_m(\theta))^\top \in \mathbb{R}^m$ be smooth label-free physiological inequality constraints defining the feasible interior
$$
\mathcal{F} = \{\theta \in \mathbb{R}^d : h_k(\theta) \le 0 \;\; \forall k \in \{1, \dots, m\}\}.
$$
Define the squared-hinge active-set barrier potential
$$
\Phi(\theta; \mu) = \frac{1}{2} \sum_{k=1}^m \lambda_k \left[\max(0, h_k(\theta))\right]^2 + \sum_{k=1}^m \mu_k \max(0, h_k(\theta)),
\qquad \lambda_k > 0,\; \mu_k \ge 0.
$$

### Proposition B1 (Exact Interior Zero-Bias)
For every $\theta \in \mathcal{F}$ and $\mu = 0$, $\Phi(\theta; 0) = 0$ and $\nabla_\theta \Phi(\theta; 0) \equiv 0$ identically. Consequently:
1. Every interior stationary point $\theta^* \in \mathrm{int}(\mathcal{F})$ with $\nabla L_{\mathrm{sup}}(\theta^*) = 0$ is an exact stationary point of $L_{\mathrm{sup}} + \Phi(\cdot; 0)$ with **zero asymptotic bias** ($B_R^2 = 0$).
2. Under optional augmented-Lagrangian dual updates $\mu_k \leftarrow \max(0, \mu_k + \rho h_k(\theta))$ ($\rho > 0$), infeasible boundary excursions ($h_k > 0$) accumulate dual restoring force until $h_k \le 0$, after which $\mu_k$ decays back to $0$ strictly inside $\mathrm{int}(\mathcal{F})$.

### Proposition B2 (Fixed-Point Preservation & Curvature-Aware Utility Condition)
On a sparse schedule $t \bmod K_R = 0$ ($K_R \ge 10$), let $d_{\mathrm{phys}, t} = \mathrm{diag}(J_h(\theta_t)^\top W_h J_h(\theta_t)) \ge 0$ be the diagonal Gauss–Newton curvature of the label-free physiological map, smoothed by EMA to $\bar d_t > 0$ with damping $\delta > 0$. Define the diagonal preconditioner
$$
P_t = (1 - \gamma) I + \gamma\,\mathrm{clip}\!\left(\frac{\bar d_t}{\mathrm{mean}(\bar d_t)},\; c_{\min},\; c_{\max}\right),
\qquad \gamma \in [0, 1],\; 0 < c_{\min} \le c_{\max}.
$$
Then:
1. **Strict positive definiteness & fixed-point invariance:** $P_t \succeq [(1 - \gamma) + \gamma c_{\min}] I \succ 0$, so $P_t^{-1} \nabla L_{\mathrm{sup}}(\theta) = 0 \iff \nabla L_{\mathrm{sup}}(\theta) = 0$.
2. **Curvature-aware wall-clock utility condition:** Near a local quadratic with Hessian $H_S \succ 0$ and condition number $\kappa_0 = \kappa(H_S)$, let $\kappa_{\mathrm{eff}} = \kappa(P^{-1/2} H_S P^{-1/2})$ and let $c_{\mathrm{cost}} = 1 + T_{\mathrm{probe}} / (K_R T_S)$ be the per-step wall-clock cost multiplier. Under matched wall-clock time (gradient descent rate $1 - 1/\kappa$), `SCP` strictly outperforms isotropic scaling iff
$$
\frac{\kappa_{\mathrm{eff}}}{\kappa_0} < \frac{1}{c_{\mathrm{cost}}}
\qquad
\text{(and for accelerated/momentum methods: } \sqrt{\frac{\kappa_{\mathrm{eff}}}{\kappa_0}} < \frac{1}{c_{\mathrm{cost}}}\text{)}.
$$
3. **Explicit negative regime (falsifiable scope boundary):** Whenever $H_S$ is isotropic ($\kappa_0 = 1$) or misaligned with $d_{\mathrm{phys}}$ ($\kappa_{\mathrm{eff}} \ge \kappa_0 / c_{\mathrm{cost}}$), `SCP` **cannot** outperform wall-clock-matched `AdamW-WD`. This negative regime is explicitly tested in Synthetic Control `S4`.

### Proposition B3 (Computational Cost Bound)
If evaluating the label-free physiological probe and its diagonal Jacobian takes time $T_{\mathrm{probe}}$ and is executed once every $K_R$ steps, the amortized per-step wall-clock multiplier is
$$
c_{\mathrm{cost}}(K_R) = 1 + \frac{T_{\mathrm{probe}}}{K_R T_S}.
$$
For $T_{\mathrm{probe}} \le T_S$ and $K_R \ge 10$, $c_{\mathrm{cost}}(K_R) \le 1.10$ ($\le 10\%$ overhead, compared to $c_{\mathrm{cost}} = 2.0$ in `P5e` at $K_R = 1$).

---

## 3. Synthetic Qualification Controls (`S1–S5`, Throwaway Seeds `[9001..9012]`)

Executed by `scripts/run_aspb_scp_synthetic_qualification.py` -> `results/agsdr/aspb_scp_synthetic_qualification_v1.json`:

| Control | Scientific Question | Expected Outcome |
| --- | --- | --- |
| **S1** Clean Interior Stationary (`F1`) | Does `ASPB-SCP` preserve exact zero interior bias and `<5%` non-inferiority vs `AdamW-WD`? | `barrier_norm == 0.0` in $\mathcal{F}$; `ASPB-SCP` matches `AdamW-WD` while `Static-GSDR` suffers prior bias. |
| **S2** Out-of-Band Nonlinear Manifold (`F2`) | Starting outside a curved physiological constraint $h(\theta) > 0$ (where box projection fails), does `ASPB-SCP` restore feasibility and beat `AdamW-WD`, `Projected-AdamW`, and `Static-GSDR`? | `ASPB-SCP` / `ASPB-Only` / `AugLag-AdamW` achieve `100%` feasibility and lower parameter error than `AdamW-WD`, `Projected-AdamW`, and `Static-GSDR`. |
| **S3** Ill-Conditioned Aligned Stiffness | When $\kappa(H_S) = 10^3$ aligns with probe curvature $J_h$ at $K_R = 10$, does `SCP` beat `AdamW-WD` and `ASPB-Only` under matched wall-clock? | `ASPB-SCP` and `SCP-Only` strictly outperform `AdamW-WD` and `ASPB-Only`. |
| **S4** Misaligned / Isotropic Curvature (Negative Control) | When $H_S$ is isotropic or anti-aligned with $J_h$, does `SCP` fail to beat `AdamW-WD` as predicted by Proposition B2? | `SCP` does NOT outperform `AdamW-WD`, confirming honest scope boundaries. |
| **S5** Measured JIT Wall-Clock Bound | Does measured JIT step time satisfy $c_{\mathrm{cost}}(K_R=10) \le 1.10$? | Measured $c_{\mathrm{cost}}(10) \le 1.10$ across `K_R in {1, 5, 10, 20}`. |

---

## 4. Observed Synthetic Qualification Results (`results/agsdr/aspb_scp_synthetic_qualification_v1.json`)

Executed on `2026-12-20` (`n = 12` synthetic seeds `[9001..9012]`, `p5e_seeds_untouched = true`, `held_biophys_seeds_untouched = true`, `62.89 s`):

| Control | `ASPB-SCP` | `AdamW-WD` | `Projected-AdamW` | `AugLag-AdamW` | `Static-GSDR` | `ASPB-Only` | Honest Scientific Finding |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **S1** Clean Interior (`theta_err`) | `0.0124` (`zero_bias=True`) | `0.0140` | `0.0140` | `0.0140` | `0.1966` | `0.0140` | **PASS:** Bit-exact `0.0` interior barrier norm; matches `AdamW-WD` while `Static-GSDR` suffers `15.9x` prior bias. |
| **S2** Out-of-Band Nonlinear (`theta_err`, feas) | `0.1982` (`100%`) | `3.5835` (`0%`) | `3.1313` (`0%`) | `0.0892` (`100%`) | `0.0487` (`100%`) | `0.1827` (`100%`) | **MIXED:** `ASPB-SCP` beats `AdamW-WD` and `Projected-AdamW` (`100%` vs `0%` feasibility), but is **outperformed** by `AugLag-AdamW` (`0.0892`), `Static-GSDR` (`0.0487`, `ASPB-SCP - Static-GSDR = +0.1496`, 95% CI `[+0.1260, +0.1731]`, whose zero-centered prior happened to pull toward the near-origin target), and slightly by `ASPB-Only` (`0.1827`, `200` vs `182` wall-matched steps). |
| **S3** Ill-Conditioned Aligned (`quad_loss`) | `1.15e-5` | `5.69e-6` | `5.69e-6` | `5.69e-6` | — | `5.69e-6` | **NULL / REDUNDANT:** `AdamW-WD` and `ASPB-Only` match/slightly beat `ASPB-SCP` (`diff = +5.80e-6`, 95% CI `[-6.94e-7, +1.23e-5]`) because `AdamW` already performs diagonal adaptive scaling on diagonal quadratics. |
| **S4** Misaligned Negative Control (`quad_loss`) | `8.74e-6` | `4.78e-6` | `4.78e-6` | `4.78e-6` | — | `4.78e-6` | **CONFIRMED NEGATIVE:** `SCP` does not beat `AdamW-WD` (`diff = +3.96e-6`, 95% CI `[-1.24e-7, +8.05e-6]`), matching Proposition B2. |
| **S5** Measured JIT Overhead (`K_R = 10`) | `c_cost = 0.730` | `1.000` | — | — | — | — | **PASS:** Well within the `<= 1.10` overhead ceiling (`theoretical_bound = 1.10`). |

**Key takeaway for confirmatory `SPEC_ASPB_SCP_P1_CONFIRMATORY.md`:** On diagonal-scaled `AdamW`, diagonal `SCP` is redundant (S3), whereas the active-set barrier (`ASPB` / `AugLag-AdamW`) provides the genuine non-redundant feasibility/recovery advantage over unconstrained `AdamW-WD` and coordinate box projection `Projected-AdamW` on nonlinear physiological manifolds (S2) while preserving exact zero interior bias on off-center targets (S1).

