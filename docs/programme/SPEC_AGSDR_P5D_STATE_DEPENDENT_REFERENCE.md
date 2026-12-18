# SPEC_AGSDR_P5D_STATE_DEPENDENT_REFERENCE — Minimal State-Dependent Nonoscillatory Reference Protocol

- **Status:** `PROPOSED — UNSIGNED, AWAITING OWNER AUTHORIZATION (NOT EXECUTED)`
- **Date:** `2026-12-18`
- **Programme:** `AGSDR` (`HNXJ/jaxfne-research`)
- **Motivation:** Zero-simulation GDSS dissection of closed `AGSDR-P5c` (`946888ae`, `docs/programme/ANALYSIS_AGSDR_P5C_GDSS_RECEIPT_DISSECTION.md`) showed that static DC $\bar{\alpha}$ dominates accuracy on both tasks, endogenous oscillatory covariance is negative (`-1.67 pp` SNN, `-0.57 pp` MLP), `M5` incurs statistically significant harm vs. `M0a`/`M0b` on SNN, and AdEx simulation adds `+67.7%` to `+301.2%` wall-time overhead.
- **Hard holds preserved:** Frozen Lean `T1–T27`, `P5b` (`c1ccae5`), `P5c` (`946888ae`), `seed 2026`, `OGLO` firewall, `JaxFNE` `maintenance_only`, and all publication holds remain untouched.
- **Execution state:** `p5d_executed: false` (do NOT execute without owner authorization).

---

## 1. First-Principles Derivation of Minimal State-Dependent Mixing Reference

Grounded directly in frozen Lean theorems `T3`, `T5`, `T10`, `T14`, and `T20b` (without modifying `formal/agsdr_lean/`), let $S_t$ be the stochastic supervised gradient with conditional variance $V_S(z_t)$ and $R_t$ be the auxiliary gradient with variance $V_R(z_t)$, bias $b_t = \mathbb{E}[R_t \mid z_t] - \mathbb{E}[S_t \mid z_t]$, and cross-covariance $C_{SR}(z_t)$ given observable optimization state $z_t$.

Minimizing the instantaneous conditional MSE $\mathrm{MSE}(\alpha \mid z_t) = \alpha^2 V_S(z_t) + (1-\alpha)^2 (V_R(z_t) + \|b_t\|^2) + 2\alpha(1-\alpha) C_{SR}(z_t)$ over $\alpha \in [0, 1]$ yields the minimal nonoscillatory state-dependent reference:
$$\alpha^*_{\mathrm{state}}(t) = \operatorname{clip}_{[0, 1]}\!\left(\frac{\hat{V}_R(t) + \|\hat{b}_t\|^2 - \hat{C}_{SR}(t)}{\hat{V}_S(t) + \hat{V}_R(t) + \|\hat{b}_t\|^2 - 2\hat{C}_{SR}(t)}\right),$$
paired with:
1. **Smooth alignment safety gate (`T10`/`T14`):** When EMA cosine alignment $\widehat{\cos}_t = \langle \hat{\mu}_S, \hat{\mu}_R \rangle / (\|\hat{\mu}_S\|\|\hat{\mu}_R\|) < 0$, smoothly pull $\alpha_t \to 1$ to prevent opposing auxiliary bias from degrading descent.
2. **Fast variance/drift reset (nonoscillatory `P1`/`P2` tracker):** Track a short-window EMA variance ratio $\hat{V}_S^{\mathrm{fast}}(t) / \hat{V}_S^{\mathrm{slow}}(t)$ so sudden sensory noise bursts (`P2`) or regime shifts (`P1`) adjust $\alpha_t$ in $O(1)$ scalar arithmetic with **zero** AdEx spiking simulation overhead.

### Analytical Predictions on Both `P5c` Regimes
- **10% sparse LIF SNN (biased local Oja/BCM $R_t$):** Large $\|\hat{b}_t\|^2$ relative to $\hat{V}_S(t)$ drives $\alpha^*_{\mathrm{state}}(t) \to 0.90\text{–}1.00$, tracking the optimal DC regime (`M0b`/`M0a`) instead of dragging $\bar{\alpha}$ down to `0.72` as `M5` did.
- **Noisy Optax JIT MLP (time-varying sensory noise $\hat{V}_S(t)$):** High instantaneous $\hat{V}_S(t)$ during noisy steps lowers $\alpha^*_{\mathrm{state}}(t)$ toward low-variance $R_t$, achieving **negative** $\operatorname{Cov}(\alpha_t, \text{noise}_t)$ and lower $\mathbb{E}\|G_t\|^2$ at `< 5%` wall-time overhead vs. `M0a`.

---

## 2. Proposed Matched Nonoscillatory Comparison (`AGSDR-P5d`, Unsigned)

Before designing any further oscillatory architecture, compare the derived nonoscillatory reference head-to-head against static baselines and closed `P5c` oscillatory arms under identical tasks, perturbations (`Nominal`, `P1`, `P2`), and end-to-end wall-time accounting:

| Arm | Definition | Causal Class | AdEx Overhead |
| --- | --- | --- | --- |
| `M0a-Supervised-AdamW` | $\alpha_t \equiv 1.0$ | `ONLINE_CAUSAL` | `0.0 s` |
| `M0b-Static-GSDR-0.90` | $\alpha_t \equiv 0.90$ | `ONLINE_CAUSAL` | `0.0 s` |
| `M1-Constant-Nominal` | $\alpha_t \equiv 0.65$ | `ONLINE_CAUSAL` | `0.0 s` |
| `N1-StateDependent-MSE-Safe` | $\alpha^*_{\mathrm{state}}(t)$ + cosine safety + fast variance tracker | `ONLINE_CAUSAL` | `0.0 s` |
| `N2-StateDependent-MatchedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{N1}}$ (exact DC-isolation control) | `EX_POST_MECHANISTIC_CONTROL` | `0.0 s` |
| `M5-Endog-OpenLoop` | Reference oscillatory open-loop (`P5c` spec) | `ONLINE_CAUSAL` | Full AdEx |
| `M6-Endog-ClosedLoop` | Reference oscillatory closed-loop (`P5c` spec) | `ONLINE_CAUSAL` | Live AdEx |

- **Gating rule for future oscillatory research:** No new oscillatory architecture may be proposed or executed unless an oscillatory controller demonstrates Holm–Bonferroni-adjusted superiority over **both** `max(M0a, M0b)` **and** `N1-StateDependent-MSE-Safe` on accuracy or accuracy-per-second.
- **Seeds & stopping rule (if authorized):** Single-pass $n = 12$ fresh seeds (`SEEDS_P5D = [7201..7212]`, disjoint from `[7001..7008]`, `[7101..7112]`, and locked `seed 2026`), Holm–Bonferroni FWER $\alpha = 0.05$, TOST equivalence margins matching `P5c` (`SNN: ±1.5 pp`, `MLP: ±1.0 pp`).

---

## 3. Authorization Sign-Off

- **Owner authorization required before execution:** Hamm (`[ ] APPROVED` / `[ ] REVISE` / `[ ] DEFER`).
- **Execution state:** `p5d_executed: false`.
