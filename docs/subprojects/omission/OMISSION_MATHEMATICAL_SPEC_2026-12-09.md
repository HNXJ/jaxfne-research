# Jomission-Omission (Paper III) — Mathematical Specification & Minimal Recurrent Substrate

**Date:** 2026-12-09
**Status:** `PROSPECTIVE_SPECIFICATION` (zero spiking/omission simulations executed; `empirical_omission_data_accessed = false`).
**Firewall:** Strictly preserves the `AGENTS.md` omission firewall. Zero empirical NWB omission outcomes are accessed, referenced, or used to tune substrate parameters.
**Amended 2026-12-25:** `D-OM-1..3` were ruled by HN on 2026-12-24. Settings, their conflicts with this text, and the run plan: [`OMISSION_SETTINGS_AMENDMENT_2026-12-25.md`](OMISSION_SETTINGS_AMENDMENT_2026-12-25.md). The text below is as written on 2026-12-09 and 2026-12-10.
**Reserved Owner Decisions:** `D-OM-1` (training sequence probabilities & violation rate), `D-OM-2` (sensory cue convention), `D-OM-3` (slot timing grid).

---

## 1. Two-Dimensional Boat Plant & Orthogonal External Perturbations

Let $\mathbf{x}(t) = [x(t), y(t)]^\top \in [-10, 10]^2$ and $\dot{\mathbf{x}}(t) = \mathbf{v}(t) \in \mathbb{R}^2$ evolve under the damped second-order boat plant:
$$
M \ddot{\mathbf{x}}(t) + D \dot{\mathbf{x}}(t) = \mathbf{u}(t) + \mathbf{w}(t),
\qquad M = I_2,\quad D = \beta I_2\ (\beta = 0.5\text{ s}^{-1}),
$$
where $\mathbf{u}(t) \in [-6, 6]^2$ is the motor command and $\mathbf{w}(t) \in \mathbb{R}^2$ is an external force perturbation composed of $J$ pulses:
$$
\mathbf{w}(t) = \sum_{j=1}^{J} a_j\, h(t - t_j)\, \mathbf{v}_{s_j},
\qquad s_j \in \{A, B\},
$$
with orthogonal unit external-force vectors at $45^\circ$ and $135^\circ$:
$$
\mathbf{v}_A = \frac{1}{\sqrt{2}} \begin{bmatrix} 1 \\ 1 \end{bmatrix},
\qquad
\mathbf{v}_B = \frac{1}{\sqrt{2}} \begin{bmatrix} -1 \\ 1 \end{bmatrix},
\qquad
\mathbf{v}_A^\top \mathbf{v}_B = 0,
$$
and nonnegative pulse envelope $h(\tau)$ supported on $[0, T_p]$ with $\int_0^{T_p} h(\tau)\,d\tau = 1$ (e.g., half-sine or rectangular pulse) and inter-pulse onset interval $T_{\mathrm{ISI}} = t_{j+1} - t_j = T_p + T_D$.

*(Convention note: $\mathbf{v}_A, \mathbf{v}_B$ denote the **external force** directions acting on the boat; opposing compensation therefore applies $-\mathbf{v}_A$ or $-\mathbf{v}_B$.)*

---

## 2. Candidate Four-Pulse Protocols: Training Expectations vs. Test Violations

Every trial begins with a baseline fixation period `Fx` ($[0, t_1)$) followed by four perturbation slots $j \in \{1,2,3,4\}$ (`P1 | D1 | P2 | D2 | P3 | D3 | P4 | D4`).

### 2.1 Training Expectation Distributions (Candidate Protocols)
1. **Periodic `AAAA` (and symmetric `BBBB`):** All 4 slots deliver identical force direction ($a_1=a_2=a_3=a_4=a_0$, $s_{1:4}=AAAA$), establishing both temporal periodicity and directional expectation.
2. **Alternating/Terminating `AAAB` (and symmetric `BBBA`):** Slots 1–3 deliver direction $A$, slot 4 delivers orthogonal direction $B$, establishing sequential prediction of a terminal orthogonal transition.
3. **Matched-History Random Baseline `R_4`:** Random $s_j \in \{A, B\}$ with matched marginal pulse frequency and matched recent physical stimulation ($s_{1:3}$ matched to $AAA$), removing sequence predictability while matching adaptation and residual plant/neural state.

### 2.2 Test Violation Probes (Evaluated with Plasticity Frozen vs. Active)
1. **Terminal Omission (`AAAO`):** Expected 4th pulse is omitted ($a_4 = 0$ during intact slot $[t_4, t_4 + T_p]$).
2. **Internal Omission (`AAOA`, `AOAA`):** An earlier expected pulse is omitted while subsequent pulses remain intact (separating expectation decay from post-omission reset).
3. **Directional Substitution (`AAAB` probe under `AAAA` training, or `AAAA` probe under `AAAB` training):** Tests directional specificity of prediction error $\mathbf{w}(t) - \widehat{\mathbf{w}}(t)$.
4. **Temporal Jitter (`t_4 + \delta t`):** Tests whether expectation is locked to elapsed interval $T_{\mathrm{ISI}}$ rather than pure cumulative pulse count.
5. **Matched-History Random Omission (`R_3 O`):** Same physical prefix $s_{1:3}=AAA$ drawn from unpredictable `R_4` context followed by $a_4=0$, isolating learned prediction from sensory/motor adaptation.

---

## 3. Primary Behavioral & Neural Estimands

For an omitted or violated 4th slot $[t_4, t_4 + T_w]$ (with $T_w \ge T_p$), define the **omission motor impulse** along channels $A$ and $B$:
$$
E_A^{\mathrm{omit}} = -\mathbf{v}_A^\top \int_{t_4}^{t_4+T_w} \mathbf{u}(t)\,dt,
\qquad
E_B^{\mathrm{omit}} = -\mathbf{v}_B^\top \int_{t_4}^{t_4+T_w} \mathbf{u}(t)\,dt,
$$
and the **matched-history predictive contrast**:
$$
\Delta E_A^{\mathrm{omit}} = E_A^{\mathrm{omit}}(\text{pred } \mathtt{AAAO}) - E_A^{\mathrm{omit}}(\text{rand } \mathtt{R_3O}).
$$
Positive $E_A^{\mathrm{omit}} > 0$ with $E_B^{\mathrm{omit}} \approx 0$ and $\Delta E_A^{\mathrm{omit}} > 0$ demonstrates direction-specific anticipatory compensation opposing the expected $A$ perturbation despite its absence.

Neural population candidates are kept strictly distinct and must not be conflated:
1. Expected disturbance $\widehat{\mathbf{w}}(t)$
2. Disturbance prediction error $\mathbf{w}(t) - \widehat{\mathbf{w}}(t)$
3. Feedforward motor command $\mathbf{u}_{\mathrm{ff}}(t)$
4. Behavioral error $\mathbf{x}(t) - \mathbf{x}^*(t)$
5. Eligibility / reward modulation $e(t), R(t)$

---

## 4. Analytical Theorems

### Theorem 1 (Expectation-Conditioned Memoryless Null & Parameter-vs-State Memory)
Let $\mathbf{u}(t) = \Phi_W(\mathbf{x}(t), \dot{\mathbf{x}}(t))$ be any instantaneous (memoryless) state-feedback controller with $\Phi_W(\mathbf{0}, \mathbf{0}) = \mathbf{0}$, operating without external cues carrying sequence phase.
1. **Equilibrium invariance:** From fixation equilibrium $(\mathbf{x}(t_4), \dot{\mathbf{x}}(t_4)) = (\mathbf{0}, \mathbf{0})$ on an omitted slot ($a_4 = 0$), $\mathbf{x}(t) = \dot{\mathbf{x}}(t) = \mathbf{0}$ for all $t \in [t_4, t_4 + T_w]$, so $E_A^{\mathrm{omit}} = E_B^{\mathrm{omit}} = 0$ even if weights differ ($W_A \neq W_B$).
2. **Shared-weight matched-state null:** When the **same** frozen controller $\Phi_W$ ($W_A = W_B = W$) is evaluated across two expectations $H_A$ and $H_B$ under matched physical initial states $(\mathbf{x}(t_4), \dot{\mathbf{x}}(t_4))$, matched recent history $s_{1:3}$, and identical noise distribution, uniqueness of solutions yields
$$
\Delta \mathbf{I}_{\mathrm{omit}} = \mathbb{E}[\mathbf{I} \mid H_A, O] - \mathbb{E}[\mathbf{I} \mid H_B, O] = \mathbf{0}.
$$
3. **Parameter-memory caveat:** If separate training produces distinct frozen weights $W_A \neq W_B$, then off equilibrium ($(\mathbf{x}(t_4), \dot{\mathbf{x}}(t_4)) \neq (\mathbf{0}, \mathbf{0})$) even memoryless controllers can yield $\Delta \mathbf{I}_{\mathrm{omit}} \neq \mathbf{0}$ via **parameter memory** rather than dynamical state memory. Hence experimental tests of dynamical/learned prediction must use **one shared-weight circuit** during frozen evaluation. $\square$

### Theorem 2 (Normative Predictive Control, Invariant Subspace, & Kernel Sign Condition)
Consider the combined feedback–feedforward controller $\mathbf{u}^*(t) = -K_p \mathbf{x}(t) - K_d \dot{\mathbf{x}}(t) - \widehat{\mathbf{w}}(t)$ with Hurwitz feedback $(K_p, K_d)$ ($K_p, K_d \succ 0$). Suppose $\mathrm{span}\{\mathbf{v}_A\}$ is a **common invariant subspace** of $(M, D, K_p, K_d)$ with eigenvalues $(m_A, \beta_A, k_{p,A}, k_{d,A})$ and $d_A = \beta_A + k_{d,A}$ (e.g., isotropic or $\{\mathbf{v}_A, \mathbf{v}_B\}$-aligned gains).
1. **Exact cancellation:** If $\widehat{\mathbf{w}}(t) = \mathbf{w}(t)$ on an expected pulse, $(\mathbf{x},\dot{\mathbf{x}}) = (\mathbf{0},\mathbf{0})$ is preserved identically.
2. **Orthogonal invariance & scalar kernel:** On an `AAAO` omission ($\widehat{\mathbf{w}}(t) = a_0 h(t - t_4)\mathbf{v}_A$, $\mathbf{w}(t) = \mathbf{0}$), invariance decouples $x_B(t) \equiv 0$ ($E_B^{\mathrm{omit}} = 0$) and reduces $x_A(t) = \mathbf{v}_A^\top \mathbf{x}(t)$ to
$$
m_A \ddot{x}_A + d_A \dot{x}_A + k_A x_A = -a_0 h(t - t_4), \qquad k_A = k_{p,A}.
$$
3. **Displacement sign via causal impulse-response kernel $g_A(t)$:** Since $x_A(t_4 + \tau) = -a_0 \int_0^\tau g_A(\tau - s) h(s)\,ds$:
   - **Overdamped / critically damped ($d_A^2 \ge 4 m_A k_A$):** $g_A(\tau) \ge 0$ for all $\tau \ge 0$, guaranteeing $x_A(t) < 0$ for all $t > t_4$.
   - **Underdamped ($d_A^2 < 4 m_A k_A$):** $g_A(\tau) = \frac{1}{m_A \omega_d} e^{-\gamma \tau} \sin(\omega_d \tau) > 0$ on $(0, \pi/\omega_d)$ where $\omega_d = \frac{\sqrt{4m_A k_A - d_A^2}}{2m_A}$, guaranteeing $x_A(t) < 0$ on the valid observation window $(t_4, t_4 + \min(T_p, \pi/\omega_d)]$; for $t > t_4 + \pi/\omega_d$, underdamped overshoot can cross $x_A(t) > 0$.

### 4.6 Architectural Memory Taxonomy (Single Shared-Weight Requirement)
To avoid conflating parameter memory with dynamical or learned context prediction, Paper III requires **one shared-weight circuit** during frozen evaluation, legitimate context history (no oracle context label), and matched physical states:

| Memory mechanism | Definition | Scientific interpretation |
|---|---|---|
| Separate context-specific weights | $W_A \neq W_B$ trained/evaluated separately | **Parameter memory** (excluded as sole explanation) |
| Shared weights, different recurrent states | Fixed $W_{\mathrm{shared}}$, context carried by $\mathbf{z}(t)$ | **Dynamical memory** (substrate sufficiency) |
| Shared weights, context inferred through experience | Fixed $W_{\mathrm{shared}}$ infers $H_A$ vs. $H_B$ from trial history | **Learned context-dependent prediction** (Paper III target) |

### Theorem 3 (Constructive Recurrent Temporal Substrate Combining LANSA & Fixation)
To generate $\widehat{\mathbf{w}}(t)$ across an inter-pulse delay $T_D$ without an external clock, a recurrent temporal state $\mathbf{z}(t) \in \mathbb{R}^{d_{\mathrm{mem}}}$ must carry pulse identity ($A$ vs. $B$) and elapsed phase across $T_{\mathrm{ISI}}$:
1. **Constructive sufficiency (distinct from proven minimality):** A 4-dimensional damped-oscillatory phase bank ($d_{\mathrm{mem}} = 4$, two orthogonal channels with $\tau_{\mathrm{mem}} \gtrsim T_{\mathrm{ISI}}$) is **constructively sufficient** to span orthogonal directional expectations across $T_{\mathrm{ISI}}$, whereas a 0-dimensional memoryless controller fails Theorem~1. Because a lower-dimensional nonlinear oscillator could also encode four sequence phases, $d_{\mathrm{mem}} = 4$ is not claimed as a proven mathematical lower bound.
2. **LANSA–Fixation architectural mapping:**
   - **LANSA laminar recurrent substrate:** Middle/deep ($M/D$) slow dynamics ($\dot{\mathbf{z}} = F_{\mathrm{LANSA}}(\mathbf{z}, s; \theta)$) carry the sequence-phase and identity manifold $\mathbf{z}(t)$, while superficial ($S$) fast dynamics support mismatch comparison $\mathbf{w}(t) - \widehat{\mathbf{w}}(t)$.
   - **Fixation adaptive motor readout:** Plastic opponent readout weights $W_{\mathrm{pred}}$ map $\psi(\mathbf{z})$ to $\mathbf{u}_{\mathrm{pred}}(t) = W_{\mathrm{pred}} \psi(\mathbf{z}(t))$ in parallel with the Fixation feedback loop ($\mathbf{u} = \mathbf{u}_{\mathrm{fixation}} + \mathbf{u}_{\mathrm{pred}}$).

### 4.4 Two-Context `AAAA` ($H_A$) vs. `AAAB` ($H_B$) Protocol & Compensation Matrix $M_{ij}$
*(Candidate protocol pending owner decisions `D-OM-1..3`.)* Train two contexts with identical physical prefixes $s_{1:3} = AAA$ and distinct 4th-event expectations: $H_A$ (`AAAA`, $45^\circ$ expected force) and $H_B$ (`AAAB`, $135^\circ$ expected force). On physically identical `AAAO` omission probes, define the $2 \times 2$ direction-specific compensation matrix:
$$
M_{ij} = -\mathbf{v}_j^\top \mathbb{E}\left[\int_{t_4}^{t_4+T_w} \mathbf{u}(t)\,dt \,\middle|\, H_i, O\right], \qquad i \in \{H_A, H_B\},\ j \in \{A, B\}.
$$
An idealized predictive controller yields a diagonal matrix $M \approx \mathrm{diag}(m_A, m_B)$ (southwest $-\mathbf{v}_A$ impulse under $H_A$, southeast $-\mathbf{v}_B$ impulse under $H_B$), separating directional expectation from nonspecific motor activation.

### 4.5 Coupling Canonical LANSA Laminar Dynamics to Fixation Control
Because canonical LANSA fast synaptic/membrane recurrence ($\tau_E = 2\text{ ms}$, $\tau_I = 8\text{ ms}$, $\tau_m \le 20\text{ ms}$) decays on tens of milliseconds ($\tau_{\max,\mathrm{fast}} \ll T_{\mathrm{ISI}} = 0.60\text{ s}$), fast LANSA dynamics alone cannot bridge inter-pulse delays. Augmenting the canonical 9-population (`S, M, D` $\times$ `E, PV, SOM`) LANSA operator with biophysical AdEx adaptation ($\tau_w = 0.35\text{ s}$) and slow deep-to-superficial feedback ($\tau_{\mathrm{fb}} = 0.60\text{ s}$) yields both slot-4 decodability and diagonal $M_{ij}$. Causal ablations (zeroing slow adaptation/feedback, silencing layer $D$, cutting interlaminar coupling, or time-shuffling slot-4 states with $W_{\mathrm{pred}}$ fixed) distinguish **functional causal use** from mere decodability.

---

## 5. Reserved Owner Decisions (Unresolved by Design)

| ID | Decision | Options | Status |
|---|---|---|---|
| `D-OM-1` | Training sequence distribution & violation probability | `AAAA` vs. `AAAB` mixture, violation rate $p_{\mathrm{omit}} \in \{0.10, 0.15, 0.20\}$ | Ruled 2026-12-24: 15%; `AAAA` and `AAAB` in equal shares, separate blocks |
| `D-OM-2` | Sensory cue convention | Mechanical force perturbation only vs. predictive/coincident visual/auditory cue | Ruled 2026-12-24: sensory cue together with the force |
| `D-OM-3` | Temporal slot grid | Canonical `531 ms` macaque slot vs. scaled boat dynamical timescale | Ruled 2026-12-24: 531 ms on, 500 ms off |
