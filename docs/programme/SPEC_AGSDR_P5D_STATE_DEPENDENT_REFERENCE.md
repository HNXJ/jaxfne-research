# SPEC_AGSDR_P5D_STATE_DEPENDENT_REFERENCE — State-Dependent Nonoscillatory Reference & Complex Biophysical Circuit Optimization Protocol (`v2`)

- **Status:** `EXECUTED & VERIFIED (v2)` (authorized at exact protocol SHA `890a455af2b784654b859094a5c70c466c071a07`)
- **Date:** `2026-12-18`
- **Programme:** `AGSDR` (`HNXJ/jaxfne-research`)
- **Pinned execution environment:** `jaxfne==0.5.17`, `optax==0.2.9` (`/home/hamm/.venvs/jaxfne/bin/python`)
- **Motivation:**
  1. Zero-simulation GDSS dissection of closed `AGSDR-P5c` (`946888ae`, `docs/programme/ANALYSIS_AGSDR_P5C_GDSS_RECEIPT_DISSECTION.md`) showed that static DC $\bar{\alpha}$ dominates accuracy on both `P5c` tasks, endogenous oscillatory covariance is negative (`-1.67 pp` SNN, `-0.57 pp` MLP), `M5` incurs statistically significant harm vs. `M0a`/`M0b` on SNN (`-4.28 pp` / `-3.00 pp`), and AdEx simulation adds `+67.7%` to `+301.2%` wall-time overhead.
  2. Before adopting any manuscript title claiming that AGSDR outperforms static GSDR or standard optimizers in **complex biophysical neural circuits**, that hypothesis must be tested prospectively on a genuinely stiff, conductance-based, multicompartment biophysical circuit in pinned `jaxfne==0.5.17` under matched wall-clock budgets and frozen statistical controls.
- **Hard holds preserved:** Frozen Lean `T1–T27` (46 theorems in `formal/agsdr_lean/`), `P5b` (`c1ccae5`), `P5c` (`946888ae`), `seed 2026`, `OGLO` firewall, `JaxFNE` `maintenance_only`, and all publication/release/title holds remain untouched.
- **Execution state:** `p5d_executed: true` (single-pass executed on `SEEDS_P5D = [7201..7212]`; receipt: `results/agsdr/agsdr_p5d_state_dependent_and_biophys_v1.json`; figure: `results/agsdr/fig_agsdr_p5d_state_dependent_and_biophys.png`).

---

## 1. First-Principles Derivation of Minimal State-Dependent Mixing Reference

Grounded directly in frozen Lean theorems `T3`, `T5`, `T10`, `T12`, `T14`, and `T20b` (without modifying `formal/agsdr_lean/`), let $S_t$ be the stochastic supervised/data-fit gradient with conditional variance $V_S(z_t)$ and $R_t$ be the auxiliary gradient with variance $V_R(z_t)$, bias $b_t = \mathbb{E}[R_t \mid z_t] - \mathbb{E}[S_t \mid z_t]$, and cross-covariance $C_{SR}(z_t)$ given observable optimization state $z_t$.

Minimizing the instantaneous conditional MSE
$$\mathrm{MSE}(\alpha \mid z_t) = \alpha^2 V_S(z_t) + (1-\alpha)^2\bigl(V_R(z_t) + \|b_t\|^2\bigr) + 2\alpha(1-\alpha) C_{SR}(z_t)$$
over $\alpha \in [0, 1]$ yields the minimal nonoscillatory state-dependent reference (`N1-StateDependent-MSE-Safe`):
$$\alpha^*_{\mathrm{state}}(t) = \operatorname{clip}_{[0, 1]}\!\left(\frac{\hat{V}_R(t) + \|\hat{b}_t\|^2 - \hat{C}_{SR}(t)}{\hat{V}_S(t) + \hat{V}_R(t) + \|\hat{b}_t\|^2 - 2\hat{C}_{SR}(t)}\right),$$
paired with:
1. **Smooth alignment safety gate (`T10`/`T14`):** When EMA cosine alignment $\widehat{\cos}_t = \langle \hat{\mu}_S, \hat{\mu}_R \rangle / (\|\hat{\mu}_S\|\|\hat{\mu}_R\|) < 0$, smoothly pull $\alpha_t \to 1$ to prevent opposing auxiliary bias from degrading descent.
2. **Fast variance/drift reset (nonoscillatory `P1`/`P2` & `B3` tracker):** Track a short-window EMA variance ratio $\hat{V}_S^{\mathrm{fast}}(t) / \hat{V}_S^{\mathrm{slow}}(t)$ so sudden sensory noise bursts (`P2`), regime shifts (`P1`), or biophysical parameter/drive shifts (`B3`) adjust $\alpha_t$ in $O(1)$ scalar arithmetic with **zero** AdEx spiking simulation overhead.
3. **Per-channel-group layer extension (`N3-AGSDR-B-Layer`, `T12`):** In conductance-based biophysical circuits, fast ionic conductances ($g_{\mathrm{Na}}, g_{\mathrm{K}}$), passive/axial conductances ($g_{\mathrm{L}}, g_{\mathrm{axial}}$), and synaptic conductances ($g_{\mathrm{AMPA}}, g_{\mathrm{GABA}}$) exhibit multi-order-of-magnitude gradient stiffness and distinct bias/variance ratios. By frozen `T12`, computing $\alpha^*_{\mathrm{state}, g}(t)$ independently per parameter group $g \in \{\text{ionic}, \text{passive/axial}, \text{synaptic}\}$ satisfies $\sum_g \mathrm{MSE}_g(\alpha^*_g) \le \mathrm{MSE}_{\mathrm{global}}(\alpha^*_{\mathrm{global}})$.

---

## 2. Track 1 — Matched Nonoscillatory Reference vs. Closed `P5c` Oscillatory Arms

Before designing any further oscillatory architecture, compare the derived nonoscillatory reference head-to-head against static baselines and closed `P5c` oscillatory arms under identical tasks (**10% sparse LIF SNN** and **non-saturated Optax JIT MLP**), perturbations (`Nominal`, `P1`, `P2`), and end-to-end wall-time accounting:

| Arm | Definition | Causal Class | AdEx Overhead |
| --- | --- | --- | --- |
| `M0a-Supervised-AdamW` | $\alpha_t \equiv 1.0$ | `ONLINE_CAUSAL` | `0.0 s` |
| `M0b-Static-GSDR-0.90` | $\alpha_t \equiv 0.90$ | `ONLINE_CAUSAL` | `0.0 s` |
| `M1-Constant-Nominal` | $\alpha_t \equiv 0.65$ | `ONLINE_CAUSAL` | `0.0 s` |
| `N1-StateDependent-MSE-Safe` | $\alpha^*_{\mathrm{state}}(t)$ + cosine safety + fast variance tracker | `ONLINE_CAUSAL` | `0.0 s` |
| `N2-StateDependent-MatchedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{N1}}$ (exact DC-isolation control) | `EX_POST_MECHANISTIC_CONTROL` | `0.0 s` |
| `M5-Endog-OpenLoop` | Reference oscillatory open-loop (`P5c` spec) | `ONLINE_CAUSAL` | Full AdEx |
| `M6-Endog-ClosedLoop` | Reference oscillatory closed-loop (`P5c` spec) | `ONLINE_CAUSAL` | Live AdEx |

- **Analytical predictions on Track 1:**
  - On 10% sparse LIF SNN (biased local Oja/BCM $R_t$), large $\|\hat{b}_t\|^2 / \hat{V}_S(t)$ drives $\alpha^*_{\mathrm{state}}(t) \to 0.90\text{–}1.00$, tracking `M0b`/`M0a` without `M5`'s DC drag to `0.72`.
  - On noisy Optax JIT MLP, high instantaneous $\hat{V}_S(t)$ lowers $\alpha^*_{\mathrm{state}}(t)$ toward low-variance $R_t$ at `< 5%` wall-time overhead vs. `M0a`.
- **Gating rule for future oscillatory research:** No new oscillatory architecture may be proposed or executed unless an oscillatory controller demonstrates Holm–Bonferroni-adjusted superiority over **both** $\max(\text{M0a}, \text{M0b})$ **and** `N1-StateDependent-MSE-Safe` on accuracy or accuracy-per-second.

---

## 3. Track 2 — Complex Conductance-Based Biophysical Circuit Optimization (`jaxfne==0.5.17`)

### 3.1 Biophysical Forward Model (Pinned `jaxfne==0.5.17`)
Using verified, smooth, exact JAX-differentiable primitives in `jaxfne.emitters_hh` (`HHParams`, `make_hh_params`, `hh_step`, `graded_activation`, `graded_syn_step`, `graded_syn_current`, `HHMorphology`, `reference_4comp_morphology`, `simulate_hh`, `simulate_hh_batch`), construct a multi-cell conductance-based **Hodgkin–Huxley E–I circuit with 4-compartment pyramidal morphology** (soma, basal dendrite, proximal apical, distal apical) coupled via graded AMPA/GABA synapses and an exact Kirchhoff-conserving extracellular dipole/LFP observation operator.

- **Inverse/system-identification target:** Recover the log-conductance parameter vector
  $$\theta = \bigl(\log g_{\mathrm{Na}},\, \log g_{\mathrm{K}},\, \log g_{\mathrm{L}},\, \log g_{\mathrm{AMPA}},\, \log g_{\mathrm{GABA}},\, \log g_{\mathrm{axial}}\bigr) \in \mathbb{R}^6$$
  from extracellular LFP and/or somatic voltage observations using `jax.value_and_grad` through `simulate_hh` and `jomission.agsdr_optax.agsdr_optax_transform` (`Optax` JIT-compiled).
- **Smooth label-free biophysical auxiliary signal $R_t$:** Gradient of a physiological homeostasis and biophysical prior objective (firing-rate homeostasis band, membrane-potential physiological range, and E/I conductance-balance regularization) requiring **zero** ground-truth $\theta^*$ or held-out labels.
- **Zero-discontinuity gradient guarantee:** Because `jaxfne.emitters_hh` uses smooth Hodgkin–Huxley gating kinetics and smooth graded synaptic activation (`graded_activation`), all gradients are exact reverse-mode JAX derivatives with genuine biophysical stiffness across ion-channel and synaptic timescales.

### 3.2 Three Frozen Biophysical Regimes
| Regime | Description | Scientific Role |
| --- | --- | --- |
| `B1-Clean-FullObs` | Clean somatic + LFP observations, stationary drive, well-conditioned supervised gradient $S_t$ | **Safety / non-harm control:** AGSDR must not materially degrade convergence relative to `AdamW` when $S_t$ is already clean. |
| `B2-Noisy-PartialLFP` | Extracellular LFP-only observation with realistic measurement noise and short observation windows (high $\hat{V}_S(t)$, degenerate/ill-conditioned $S_t$) | **Primary biophysical test:** Tests whether adaptive mixing (`N1`, `N3`) outperforms wall-matched `AdamW`, `SGD`, and static `GSDR`. |
| `B3-Nonstat-BiophysShift` | Mid-optimization extracellular noise burst and background drive shift (nonstationary $V_S(t)$ and landscape curvature) | **Nonstationary biophysical test:** Tests online adaptation of $\alpha_t$ and per-group $\alpha_{g,t}$ without retuning. |

### 3.3 Track 2 Arms (8 Arms, Matched Budgets)
| Arm | Definition | Causal Class |
| --- | --- | --- |
| `M0a-Supervised-AdamW` | $\alpha_t \equiv 1.0$, step-matched to AGSDR | `ONLINE_CAUSAL` |
| `M0a-WallMatched-AdamW` | $\alpha_t \equiv 1.0$, wall-clock-matched to `N1`/`N3` | `ONLINE_CAUSAL` |
| `M0c-WallMatched-SGD` | $\alpha_t \equiv 1.0$, momentum SGD, wall-clock-matched | `ONLINE_CAUSAL` |
| `M0b-Static-GSDR-0.90` | $\alpha_t \equiv 0.90$ | `ONLINE_CAUSAL` |
| `M1-Static-GSDR-0.50` | $\alpha_t \equiv 0.50$ | `ONLINE_CAUSAL` |
| `N1-StateDependent-MSE-Safe` | Global $\alpha^*_{\mathrm{state}}(t)$ + cosine safety + fast variance tracker | `ONLINE_CAUSAL` |
| `N2-StateDependent-MatchedMean` | $\alpha_t \equiv \bar{\alpha}_{\mathrm{N1}}$ (exact DC-isolation control) | `EX_POST_MECHANISTIC_CONTROL` |
| `N3-AGSDR-B-Layer` | Per-channel-group $\alpha^*_{\mathrm{state}, g}(t)$ (`ionic`, `passive/axial`, `synaptic`; `T12`) | `ONLINE_CAUSAL` |

### 3.4 Track 2 Primary Metrics
1. **Parameter recovery error:** $\|\hat{\theta} - \theta^*\|_2$ in log-conductance space (lower is better).
2. **Held-out waveform RMSE:** Extracellular LFP / somatic voltage RMSE on unseen test stimulation protocols (lower is better).
3. **Anytime convergence (AUAC):** Area under the negative-log-error curve across optimization steps.
4. **End-to-end wall-clock efficiency:** Total wall time `t_total_s` (including auxiliary $R_t$ evaluation) and relative error reduction per second.

---

## 4. Frozen Statistical Plan, Resource Budget & Stopping Rules

- **Seeds & inferential unit:** Single-pass $n = 12$ fresh paired seeds `SEEDS_P5D = [7201, 7202, ..., 7212]` (`df = 11`), strictly disjoint from `P5b` (`[7001..7008]`), `P5c` (`[7101..7112]`), and locked `seed 2026`. Seed is the sole inferential unit; all contrasts are paired within seed.
- **Resource discipline:** Execute through `~/.claude/bin/suite_lock.py --ram-gb 12 --cpus 4` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- **Multiplicity control:** Per-track Holm–Bonferroni FWER $\alpha = 0.05$ across primary confirmatory contrasts.
- **Three-tier superiority & strict three-outcome classification:**
  - Every primary contrast reports (1) `statistical_superiority` ($p_{\mathrm{holm}} < 0.05$), (2) `estimated_meaningful_improvement` (point estimate exceeds $\delta_{\min}$), and (3) `confidence_bounded_meaningful_superiority` (95% CI lower bound exceeds $\delta_{\min}$).
  - **Equivalence / meaningful-effect margins:**
    - *Track 1:* SNN $\Delta_{\mathrm{eq}} = \pm 1.5\text{ pp}$, $\delta_{\min} = 2.0\text{ pp}$; MLP $\Delta_{\mathrm{eq}} = \pm 1.0\text{ pp}$, $\delta_{\min} = 1.5\text{ pp}$.
    - *Track 2:* Relative parameter-error / held-out-RMSE equivalence margin $\Delta_{\mathrm{eq}} = \pm 5\%$; meaningful improvement threshold $\delta_{\min} = 10\%$ relative reduction.
  - **Strict three-outcome rule:** `SUPERIOR` (Holm–Bonferroni $p < 0.05$ in favorable direction) / `EQUIVALENT_OR_HARMFUL` (90% TOST CI strictly within $[-\Delta_{\mathrm{eq}}, +\Delta_{\mathrm{eq}}]$ or significant harm) / `INCONCLUSIVE` (neither). Nonsignificance is **never** equated with equivalence.
- **Stopping rule:** Run **once** on `SEEDS_P5D = [7201..7212]`. No post-outcome retuning, additional seeds, or comparator substitution. Preserve all positive, negative, and inconclusive outcomes verbatim.

---

## 5. Explicit Manuscript Title Gating Rule

The current manuscript title (*Adaptive GSDR Outperforms Static GSDR When Supervision Is Sparse or Nonstationary*, `paper/jomission_agsdr/main.tex`) remains in effect unless and until `AGSDR-P5d` Track 2 is authorized, executed, and independently audited with:
1. `N1-StateDependent-MSE-Safe` or `N3-AGSDR-B-Layer` achieving Holm–Bonferroni-adjusted `SUPERIOR` performance over **all four** of `M0a-WallMatched-AdamW`, `M0c-WallMatched-SGD`, `M0b-Static-GSDR-0.90`, and `M1-Static-GSDR-0.50` on `B2-Noisy-PartialLFP` and/or `B3-Nonstat-BiophysShift` (on parameter recovery error and held-out LFP RMSE), **and**
2. **No** statistically significant harm relative to `M0a-WallMatched-AdamW` on the `B1-Clean-FullObs` safety control.

If Track 2 fails to satisfy (1) and (2), the negative/mixed biophysical result is reported honestly in the manuscript and the title is **not** changed to claim biophysical superiority.

---

## 6. Authorization Sign-Off & Execution Outcome

- **Owner authorization:** `[x] APPROVED` by Hamm for exact protocol SHA `890a455af2b784654b859094a5c70c466c071a07` (`2026-12-18`).
- **Execution state:** `p5d_executed: true` (`wall_time_s = 4150.1 s`, `jaxfne==0.5.17`, `optax==0.2.9`).
- **Preflight (throwaway seed `9999`):** `max_abs_monopole = 4.55e-13 < 1e-11`, `simulate_hh_parity = 0.00e+00 mV`, `group_stiffness_ratio = 27.45x`, all 6 HH data/aux gradients finite and nonzero.
- **Track 1 outcome (`Nominal`, $n=12$):**
  - *Optax JIT MLP:* `N1-StateDependent-MSE-Safe` (`82.40%`, $\bar{\alpha}=0.362$, `0.429 s`) is Holm–Bonferroni **`SUPERIOR`** to `M0a` (`+12.34 pp`, $p_{\mathrm{holm}}=1.5\times 10^{-5}$), `M0b` (`+12.03 pp`, $p_{\mathrm{holm}}=1.6\times 10^{-5}$), `M5` (`+12.45 pp`, $p_{\mathrm{holm}}=3.9\times 10^{-5}$), and `M6` (`+10.99 pp`, $p_{\mathrm{holm}}=2.7\times 10^{-5}$) at zero AdEx overhead, matching `N2` (`82.40%`).
  - *10% sparse LIF SNN:* `N1-StateDependent-MSE-Safe` (`73.83%`, $\bar{\alpha}=0.985$, `0.270 s`) is Holm–Bonferroni **`SUPERIOR`** to `M6` (`+2.47 pp`, $p_{\mathrm{holm}}=0.0426$) at `3.13x` higher accuracy-per-second, and avoids `M5`'s DC drag (`70.33%`).
- **Track 2 outcome (complex 4-comp HH biophysics, $n=12$):**
  - `N1-StateDependent-MSE-Safe` achieves Holm–Bonferroni **`SUPERIOR`** parameter recovery over `M0c-WallMatched-SGD` on `B3-Nonstat-BiophysShift` (`+56.5%` relative error reduction, $p_{\mathrm{holm}}=0.0082$), with `b1_no_harm = true` on `B1-Clean-FullObs`, and a `+27.4%` point estimate over `M0a-WallMatched-AdamW` on `B3` (`p_holm=0.464`, `INCONCLUSIVE`).
  - However, `N1` does not beat static `M0b-Static-GSDR-0.90` or `M1-Static-GSDR-0.50` on `B2` or `B3` after Holm–Bonferroni (on `B1`/`B2`, deterministic trajectory curvature inflates $\hat{V}_S$ in `N1`, lowering $\bar{\alpha}$ to `0.26`–`0.29`, whereas `M1-Static-GSDR-0.50` and `N2` achieve the lowest recovery errors), and 2-parameter per-group `N3-AGSDR-B-Layer` underperforms global `N1` (`theta_err = 1.100, 1.250, 1.299` across `B1–B3`).
- **Title Gating Verdict:** **`FAILED` (`title_gating_passed: false`)** — current manuscript title (*Adaptive GSDR Outperforms Static GSDR When Supervision Is Sparse or Nonstationary*) is preserved verbatim.

---

## 7. Post-Execution Audit Addendum (Helium High `fc52af30`, Frozen Receipt Preserved)

An independent post-execution review (`fc52af30`) of `results/agsdr/agsdr_p5d_state_dependent_and_biophys_v1.json` (preserved byte-for-byte untouched) identified three validation defects that govern interpretation and motivate `AGSDR-P5e` (`docs/programme/SPEC_AGSDR_P5E_WHITENED_CURVATURE_VALIDATION.md`):

1. **Track 1 MLP cross-loop mismatch (invalidates `+10.99`–`+12.45 pp` cross-loop contrast):** `N1`/`N2` ran a local MLP loop (`batch=64`, input noise, unperturbed supervised `g_r = grad_fn(params, xb, yb)`) whereas `M0a/M0b/M1/M5/M6` delegated to `p5c._run_mlp_arm` (`batch=24`, additive gradient noise, `0.35*g_s_clean + 0.04*params`). Only `N1` vs `N2` on MLP (`82.40%` vs `82.40%`) and all Track 1 SNN comparisons are matched. On Track 1 SNN, `N1` (`73.83%`, `2.734 acc/s`) beats `M6` (`+2.47 pp`, `3.13x` acc/s) while `M0a` (`73.19%`, `3.697 acc/s`) is TOST-equivalent and `1.35x` faster in acc/s.
2. **Track 2 `N2 > N1` on `31/36` paired runs (`12/12` `B2`, `10/12` `B1`, `9/12` `B3`):** `N2-StateDependent-MatchedMean` (`0.574` `B1`, `0.656` `B2`, `0.615` `B3`) consistently outperformed `N1` (`0.748`, `0.853`, `0.862`), showing that temporal $\alpha_t$ jitter destabilized AdamW (`B1` `v_rmse`: `2.96 -> 8.18 mV`).
3. **Track 2 safety-gate masking & prior confound:** On clean `B1`, `N1` degraded `heldout_lfp_rmse` by `-109.9%` (`0.199` vs `0.095`, `p_unadj=0.0529`), which was masked to `p_holm=1.0` by 48-contrast Holm–Bonferroni; additionally, zero-centered `th_star ~ U(-0.55, 0.55)` gave `prior_pen` implicit L2 shrinkage toward `0` while `M0a*` ran with `weight_decay=0.0`. All three defects are directly repaired in unsigned `AGSDR-P5e`.
