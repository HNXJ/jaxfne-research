# LANSA-P13 Tri-Orientation OCMA Mechanistic Analysis & Discriminating Hypothesis

**Status:** `PROPOSED — AWAITING OWNER REVIEW (ZERO NEW SPIKING SIMULATIONS EXECUTED)`  
**Date:** `2026-12-17`  
**Analytical Receipt:** `results/lansa_divergence/lansa_p13_ocma_triad_v1.json`, `results/lansa_divergence/fig_lansa_p13_ocma_triad.png` (verified by `tests/test_lansa_p13_ocma_triad.py`)

---

## 1. `(+1, -1)` Pure Mathematics — Necessary Conditions for Superficial Theta Inversion

Write extracellular band power in layer $L \in \{S, D\}$ and band $b \in \{\theta, \alpha\beta\}$ as $P_L(b) = P_L^{\mathrm{self}}(b)\, M_L(b)$, where $M_L(b) = 1 + P_L^{\mathrm{cross}}(b)/P_L^{\mathrm{self}}(b) = (1 - f_{\mathrm{cross}, L}(b))^{-1} > 0$ is the collective coherent amplification factor and $R_0(b) = P_S^{\mathrm{self}}(b)/P_D^{\mathrm{self}}(b)$ is the independent-source ratio.

- **Theorem P13-M1 (Exact Additive Factorization):**
  $$\Delta_{\theta-\alpha\beta} = \underbrace{\log_{10}\!\left(\frac{R_0(\theta)}{R_0(\alpha\beta)}\right)}_{\Delta_0 \text{ (self/architectural)}} + \underbrace{\log_{10}\!\left(\frac{M_S(\theta)}{M_S(\alpha\beta)}\right)}_{\Delta_{\mathrm{coh}, S}} + \underbrace{\left(-\log_{10}\!\left(\frac{M_D(\theta)}{M_D(\alpha\beta)}\right)\right)}_{-\Delta_{\mathrm{coh}, D}}$$
  Verified to machine precision (`max_abs_closure_err = 1.39e-16`) across all 15 `LANSA-P12` per-seed realizations.
- **Corollary P13-M2 (Band-Uniform Amplification Invariance):** Scaling $M_S(b)$ or $M_D(b)$ by any band-independent scalar factor leaves $\Delta_{\theta-\alpha\beta}$ identically unchanged.
- **Corollary P13-M3 (Necessary Cross-Ratio Condition):** Achieving $\Delta_{\theta-\alpha\beta} \ge \Delta_{\mathrm{PROTO}} = +0.1018$ requires the collective cross-ratio $\Gamma = \frac{M_S(\theta)\, M_D(\alpha\beta)}{M_S(\alpha\beta)\, M_D(\theta)} \ge \Gamma^\star = 10^{\Delta_{\mathrm{PROTO}} - \Delta_0}$ (`1.163` in `A0`, `1.190` in `A3`).

---

## 2. `(+1, +1)` Theoretical Physics — Why Deep Collective Amplification Dominates

Linearized 12-population LANSA column eigenmode and variance ablations (`kappa_rho = 0.60`, zero spiking simulations):

| Linearized Column Ablation | `Var(D_E)/Var(S_E)` at `6 Hz` | `Var(D_E)/Var(S_E)` at `20 Hz` | `u1` Deep/Sup Energy (`6 Hz`) |
|---|---|---|---|
| `T0_Baseline_Asym` (`D_E=5.08`, `S_E=1.77 Hz`, `tau_PV,D=8 ms`) | `2.923` | `2.792` | `0.735` |
| `T1_FastDeepPV_4ms` (`tau_PV,D: 8 -> 4 ms`) | `2.920` | `2.794` | `0.715` |
| `T2_MatchedChi_D_eq_S` (`chi_D = chi_S`) | `0.994` | `0.969` | `0.690` |
| `T3_Both_FastPV_MatchedChi` | `0.993` | `0.969` | `0.674` |

- **Primary cause of `M_deep / M_sup ≈ 2.3–2.6×`:** Operating-point firing-rate / linear-response susceptibility asymmetry (`D_E = 5.08 Hz` vs. `S_E = 1.77 Hz`, `2.87×`) plus deep dendritic dipole extent (`L_D = 0.85 mm` vs. `L_S = 0.35 mm`) — **not** slower deep PV kinetics (`tau_PV,D = 8 ms` changes `Var(D_E)/Var(S_E)` by `< 0.2%`).
- **Feedback filter alpha/beta leakage in `A3`:** `A3`'s `50/50 AMPA(2 ms) + NMDA(50 ms)` feedback filter yields only `+1.98 dB` theta-over-alpha/beta power selectivity (`0.428` at `6 Hz` vs. `0.271` at `20 Hz`), transmitting `V4 D_E`'s strong alpha/beta collective power into `V1 S_SST`. By contrast, `100% NMDA (100 ms)` (`B2`) yields `+10.19 dB` selectivity (`+8.21 dB` advantage over `A3`).

---

## 3. `(0, +1)` Empirical Physics — Evaluation Against Existing `P11` & `P12` Receipts

Exact Theorem P13-M1 decomposition across `LANSA-P12` (`n = 3` seeds, `max_abs_closure_err = 1.39e-16`):

| Arm | `Delta_0` (self) | `Delta_coh,S` (sup $\theta/\alpha\beta$) | `-Delta_coh,D` (deep $\alpha\beta/\theta$) | `Delta_coh` (net) | Cross-Ratio $\Gamma$ (req. $\Gamma^\star$) | `Delta_obs` |
|---|---|---|---|---|---|---|
| `A0_Uncoupled` | `+0.0361` | `-0.0783` | `+0.0994` | `+0.0211` | `1.050` (`1.163`) | `+0.0571` |
| `A1_FF_Only` | `+0.0361` | `-0.0783` | `+0.0994` | `+0.0211` | `1.050` (`1.163`) | `+0.0571` |
| `A2_MinDelay_Loop` | `+0.0266` | `-0.1873` | `+0.0129` | `-0.1743` | `0.671` (`1.189`) | `-0.1477` |
| `A3_PhysDelay_Loop` | `+0.0264` | `-0.1752` | `+0.1421` | `-0.0332` | `0.930` (`1.190`) | `-0.0068` |
| `A4_DispersedDelay_Control` | `+0.0188` | `-0.2157` | `+0.1576` | `-0.0581` | `0.896` (`1.211`) | `-0.0394` |

**Decisive empirical finding:** Deep collective coherence in `A0` (`+0.0994`) and `A3` (`+0.1421`) **already** favors alpha/beta over theta strongly enough to drive superficial theta inversion — **the bottleneck is superficial alpha/beta bias (`Delta_coh,S = -0.0783` in `A0`, worsening to `-0.1752` in `A3`)**, which cancels the deep gain.

---

## 4. Proposed Smallest Discriminating Intervention (HOLD — Awaiting Owner Review)

- **Competing explanations:**
  - **E1 (Interareal AMPA alpha/beta leakage + `V1 S_SST` rate shift):** `A3`'s 50% fast AMPA feedback component + uncompensated `S_SST` rate jump (`3.78 -> 5.89 Hz`) injected `V4 D_E` alpha/beta into `V1 S_SST`, pushing `Delta_coh,S` from `-0.078` to `-0.175`.
  - **E2 (Intrinsic local-column superficial alpha/beta bias):** Even without interareal alpha/beta leakage, the local `S` E–PV circuit (`A0: Delta_coh,S = -0.078`) inherently favors alpha/beta over theta, requiring either intrinsic superficial slow resonance (e.g., $I_h$ / apical-tuft resonance) or sharper deep alpha/beta bandpass narrowing.
- **Minimal 1-new-arm discriminating test (`n = 3` seeds on `jaxfne 0.5.17`, reusing `A0` and `A3`, zero prescribed theta input, firewalls preserved):**
  - **`B2_PureSlowNMDA100_FB_RateMatched`:** Identical to `A3_PhysDelay_Loop` (`D_rt = 30 ms`), except `V4 D_E -> V1 S_SST` uses **100% charge-conserving slow NMDA (`tau = 100 ms`, `+8.21 dB` selective alpha/beta suppression)** AND `V1 S_SST` baseline drive is matched to `A0` (`3.78 Hz`).
- **Falsifier:**
  - Supports **E1** if `B2 - A3` raises `Delta_coh,S` by `> +0.08` (95% CI `> 0`), keeps `-Delta_coh,D >= +0.10`, and shifts `Delta_(th-ab)` above `+0.08` toward `PROTO (+0.102)`.
  - Falsifies **E1** (supporting **E2**) if `B2` still yields `Delta_coh,S <= -0.05` and `Delta_(th-ab) < +0.07`.

**HOLD:** No spiking simulation started; awaiting Hamm's review and authorization.
