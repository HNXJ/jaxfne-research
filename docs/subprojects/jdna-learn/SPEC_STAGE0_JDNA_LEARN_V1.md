# `jdna-learn` — Stage 0 Specification: "Decompress and Fit"

- **Version:** `v1.0` (Stage 0 pre-registration; pure specification, no simulation receipts yet)
- **Date:** `2026-12-26`
- **Repository:** `HNXJ/jaxfne-research` (Series `S8`)
- **Execution Authority:** `jaxfne==0.5.19` (`jaxfne.hdp_rule`, `jaxfne.hdp_rules_pcl`, `jaxfne.hdp_rules_pkpd`, `jaxfne.experimental_hpc.fractal_jdna`)
- **Seed Banks:** `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]` (development only); `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` (owner-locked, unused)
- **Empirical Firewall:** `empirical_omission_data_accessed = False`

---

## 1. Core Thesis ("Decompress and Fit") & Fundamental Boundaries

`jdna-learn` defines a general, model-agnostic augmentation node $N$ attached to **some or all parameters and/or activation streams** of an arbitrary existing model $M$ (regressor, classifier, MLP, Transformer/LLM, spiking circuit, or control policy):

1. **Broad applicability (some or all parameters/layers):** $N$ attaches to a subset of layers (e.g., two-tap mode) or to all layers/parameter blocks of $M$ through one unified, zero-initialized coupling interface.
2. **Maximal neurobiological plausibility:** canonical 6-layer (`L = 6`) E–PV–SST–VIP Predictive Routing microcircuitry, conductance-based spiking (`AdEx`/`LIF` in `jaxfne`), ionic/receptor homeostasis, neuromodulatory gating, and natural $\gamma$/$\alpha\text{–}\beta$ dynamics.
3. **Self-supervised and adaptive:** zero backpropagation through $M$. All adaptation runs locally via prediction error, oscillatory phase coincidence, surprise-gated neuromodulation, and homeostatic balance.
4. **Multi-timescale decompression + Hebbian learning ("Decompress and Fit"):** a compact biological genome (`< 2 KB`) decompresses on the fly into the cortical scaffold, and coupled Hebbian/HDP plasticity continuously fits and stabilizes the circuit across timescales.

### Stateful Closed-Loop Operator

$$(Y_t,\, \Delta\Theta_t,\, s_{t+1}) = N(X_t,\, \Theta_M,\, s_t,\, u_t)$$

where $X_t$ is the observed tap stream from $M$, $\Theta_M$ are targeted parameters of $M$ (subset or all blocks), $s_t = (H_t, z_t, v_t, \dots)$ is internal multi-timescale cortical state, $u_t$ is optional delayed scalar neuromodulatory feedback (surprise/reward/loss; $u_t = 0$ in strictly unsupervised mode), and $N$ acts through either or both of:

- **Parameter-space modulation:**
  $$\Theta'_l(t) = \Theta_l^{\text{base}} \odot \big(1 + \alpha_l G_{\text{ctx},l}(t)\big) \qquad \text{or} \qquad \Theta'_l(t) = \Theta_l^{\text{base}} + \alpha_l \Delta\Theta_{\text{ctx},l}(t)$$
- **Activation-stream coupling (manifold-preserving):**
  $$h'_l(t) = h_l(t) \odot \big(1 + \alpha_l g_{\text{ctx},l}(t)\big) \qquad \text{or} \qquad h'_l(t) = h_l(t) + \alpha_l \Delta h_{\text{ctx},l}(t)$$

### Fundamental Information-Theoretic Boundaries

1. **Data Processing Inequality / No Free Lunch (DPI):** No static, task-blind map $N(X)$ can strictly improve a Bayes-optimal model $M$ on a stationary i.i.d. task, because $I(N(X); \text{target}) \le I(X; \text{target})$. Provable, model-agnostic advantage requires **statefulness** ($s_t$) and/or **online feedback** ($u_t$) targeting structural blind spots of frozen $M$: finite context horizon, nonstationary drift/rule switching, surprise-gated compute allocation, and noise/burst stabilization.
2. **Shannon Genome-Compression Boundary:** A `< 2 KB` JDNA genome **cannot** compress arbitrary memorized facts (such as the pretrained weights of an LLM). It compresses **inductive bias, canonical microcircuit architecture, hierarchy gradients, and local plasticity rules**. Fine functional wiring and task adaptation emerge from **activity-dependent decompression** (spontaneous waves + online HDP fitting). Decompression is lossy in raw synapse-edge space and invariant in statistical/functional ensemble space.

---

## 2. Biological Compression Candidates & 4-Factor `JDNA(A, L, N)` Codec

### Biological Compression Candidates Across Scales

| # | Biological Mechanism | Mathematical Operator | Genome Scaling | Primary Strength | Limitation Alone |
| --- | --- | --- | --- | --- | --- |
| 1 | Genetic affinity / cell-adhesion molecules | $P(W_{ij}) = \sigma(x_{c_i}^\top O\, x_{c_j})$ | $O(k^2 + Ck)$ | Canonical E/PV/SST/VIP & L1–L6 cell-type specificity | Permutation-invariant within type; no geometry |
| 2 | Morphogen gradients & EDR | $P(i \to j) \propto e^{-\lambda \|r_i - r_j\|}$ | $O(1)$ / area | Locality, topography, small-world distance decay | Misses sharp non-local highways |
| 3 | Hierarchical fractal tiling (`fractal_jdna`) | $W = \sum_{\ell=0}^D \rho_\ell (A^{(\ell)} \otimes B^{(\ell)})$ | $O(Dm^2)$ | Multi-scale JPEG2000-like wavelet wiring in $O(1)$ RAM in $N$ | Clones areas unless hierarchy breaks symmetry |
| 4 | Macroscopic cortical gradients | $G(a_i, a_j)$ over hierarchy rank $a \in [0,1]$ | $O(1)$ / axis | Fast sensory (Area 1) $\to$ slow associative (Area $A$) | Modulates macro parameters only |
| 5 | Connectome harmonics (Laplace–Beltrami) | $W(r,r') \approx \sum_{k=1}^K c_k \psi_k(r)\psi_k(r')$ | $O(K)$ | Smooth global DCT/JPEG-like eigenmodes | Low-pass truncation blurs sharp pathways |
| 6 | Developmental growth programs (GRN/L-system) | $S_{t+1} = f_\theta(S_t)$ or implicit $w_{ij}=f_\theta(\cdot)$ | $O(|\theta|)$ | Branching symmetry breaking & self-repair | Chaotic sensitivity ("developmental cliffs") |
| 7 | Max-entropy stochastic ensembles | Hash/PRNG sparse draw given motif stats | $O(\#\text{stats})$ | Zero-RAM wiring + decorrelated variability | Cannot encode specific learned mappings alone |
| 8 | Activity-dependent decompression | $W^* = \mathcal{F}_{P_{\text{HDP}}}^{T_{\text{dev}}}(W_0;\,\xi_{\text{wave}})$ | $O(1)$ rule params | Self-calibrating E/I balance & seamless online fit | Needs simulation steps (amortizable) |

### 4-Factor Static Scaffold for `JDNA(A, L, N)`

Parameterized by area count $A$, canonical layer count $L$ (default $L = 6$), and total neuron count $N$ (examples: `1-6-180`, `3-6-540`, `3-6-18k`, target `10-6-1B`). External input enters **Area 1**; readout exits **Area $A$** (if $A = 1$, input and output share Area 1).

$$W_{ij}^{\text{base}} = \underbrace{s_{c_j}\,\sigma\!\big(x_{c_i}^\top O\, x_{c_j}\big)}_{\text{Dale sign + motif (\#1)}} \cdot \underbrace{K_D(r_i, r_j;\, \rho)}_{\text{Fractal/EDR wavelet (\#2,\#3)}} \cdot \underbrace{G(a_i, a_j)}_{\text{Sensory}\to\text{assoc. gradient (\#4)}} \cdot \underbrace{M_{ij}^{\text{hash}}}_{\text{Sparse hash mask (\#7)}}$$

where $s_{c_j} \in \{+1, -1\}$ enforces Dale's law by presynaptic cell class (`E` vs `PV`/`SST`/`VIP`) and $\sigma(\cdot) \ge 0$ guarantees nonnegative magnitude before sign application.

Predictive Routing (PR) polarity baked into $O$ and $G$:
- **Feedforward (FF):** L2/3 E $\to$ L4/L2/3 E (error-carrying $\gamma$ pathway) plus long-range **E $\to$ PV feedforward inhibition** (`first_level=1, rho=1.0` candidate to prevent interareal synchrony blowup).
- **Feedback (FB):** L5/6 E $\to$ L1/L2/3 SST/VIP (top-down $\alpha/\beta$ predictive cancellation of predictable Area 1 / superficial input).
- **Genome size:** $\sim 0.5\text{–}2\text{ KB}$, invariant to $N$.

### Memory-Wall Scaling (`O(E)` vs `O(N)`)

Storing plastic state per edge ($O(E)$) fails at large $N$ (e.g., `3-6-18k` at 5% density already yields $\sim 1.6 \times 10^7$ edges). `jdna-learn` factorizes state into:

1. **Zero-RAM structural backbone:** $W_{ij}^{\text{base}}$ recomputed on the fly from the genome ($O(1)$ RAM).
2. **Per-neuron ionic, receptor & neuromodulatory state:** $H_i \in \mathbb{R}^{d_H}$ ($O(N)$ RAM).
3. **Sparse / low-rank active eligibility:** $O(N \cdot r)$ with $r \ll N$ (only active pathways/factors carry plastic traces; note that `jaxfne.hdp_rules_pcl` (`pcl_stdp`) currently declares `aux_layout="per_edge"` with shape `(n_edges, 3)`, so it is used only in small diagnostic micro-nodes such as `1-6-180` and `3-6-540`, and Stage 1 requires an `O(N \cdot r)` factorized eligibility variant for `3-6-18k` and beyond).

---

## 3. Unified 4-Timescale Hebbian/HDP Learner ("Fit" Stage)

Implemented on `jaxfne==0.5.19`'s registrable operator (`jaxfne/hdp_rule.py`):

$$(H, X, B, \Theta) \xrightarrow{P} (dH, d\Theta)$$

using vector per-neuron `H` (`h_shape`), multi-coordinate `aux_coords`, relative-quantity grammar `QuantityKind` (`B -> R -> E`, `T`), causal STDP (`jaxfne.hdp_rules_pcl`), and reversible multiplicative modulation (`jaxfne.hdp_rules_pkpd`).

### Coupled Multi-Timescale Cascade ODE

Every plasticity level $k \in \{1, 2, 3, 4\}$ obeys the same local gated coupled-cascade template:

$$\tau_k \frac{dz_k}{dt} = -(z_k - z_{k,\text{eq}}) + G_k(H, \text{NM}, \text{band})\,\Phi_k(\text{pre}, \text{post}) + \kappa_{k,k-1}(z_{k-1} - z_k) + \kappa_{k,k+1}(z_{k+1} - z_k)$$

with boundary conditions $\kappa_{1,0} = \kappa_{4,5} = 0$ and nonnegative diffusive couplings $\kappa_{k,k\pm 1} \ge 0$ for dissipativity.

| Level | Timescale $\tau_k$ | Biophysical Mechanism | Local Trigger / Gate $G_k$ | Computational Role | `jaxfne` Surface |
| --- | --- | --- | --- | --- | --- |
| 1 | $50\text{ ms–}2\text{ s}$ | STP / STD vesicle depletion & facilitation | Presynaptic spike rate | Fast habituation to predictable input; transient memory | Fast `aux` coordinate |
| 2 | $0.1\text{–}10\text{ s}$ | Causal STDP eligibility (`pcl_stdp`) | Natural $\gamma$ phase-window alignment ($\sim 16\text{–}25\text{ ms} \approx \tau_{\text{STDP}}$), $\alpha/\beta$ inhibition, ACh/NE/DA surprise | Unsupervised Hebbian binding & error-gated attention | `pcl_stdp` (micro-nodes) + `pkpd_modulation` / NM gate |
| 3 | $10\text{–}100\text{ s}$ | Ionic & receptor homeostasis ($H_i$, `drive_bias`) | Deviation of local $\bar{r}_i$ / $\text{Ca}_i$ from setpoint $r_i^*$ | E/I stability, gain control, anti-blowup/anti-silence | Vector `H` + `drive_bias` |
| 4 | $\ge \text{minutes}$ | Benna–Fusi consolidation cascade | Repeatedly tagged eligibility cascading to slow states | Long-horizon retention ($\propto \sqrt{N_{\text{syn}}}$ vs $\log N_{\text{syn}}$) | Multi-coord `aux` cascade |

No rule may hand-code `lr = lr_0 * gamma_power`. Oscillatory selectivity must arise naturally from spike-timing alignment inside the $\tau_{\text{STDP}}$ window and laminar inhibitory gating.

---

## 4. Coupling to Some or All Parameters/Layers of a Frozen Model `F`

`jdna-learn` functions as an **unsupervised Hebbian neurotransmitter attention** co-processor attached to a frozen host model $F$ (with $L_F$ layers):

- **Subset (Two-Tap) Mode:** tap early hidden state $h_{\ell_1}$ into **Area 1** and couple **Area $A$** back to late hidden state $h_{\ell_2}$ via zero-init multiplicative precision gating $h'_{\ell_2} = h_{\ell_2} \odot (1 + \alpha g_{\text{ctx}})$ or gain-clamped additive residual $h'_{\ell_2} = h_{\ell_2} + \alpha \Delta h_{\text{ctx}}$, and/or modulate targeted weight blocks $\Theta'_l(t) = \Theta_l^{\text{base}} \odot (1 + \alpha_l G_{\text{ctx},l}(t))$.
- **All-Parameter Mode:** tie one shared `< 2 KB` JDNA genome (or distributed bank of micro-nodes sharing that genome) across all layers $l \in \{1,\dots,L_F\}$ with per-layer zero-init gain budgets $\alpha_l$ so parameter/activation updates remain bounded and coordinate-aligned with zero backprop through $F$.
- **Mathematical Duality with Error-Correcting Fast Weights:** Standard linear attention is an online Hebbian outer product $W_t = \lambda W_{t-1} + \eta v_t k_t^\top$. Adding Predictive Routing (top-down L5/6 cancellation of predictable input) turns it into a **predictive-coding delta rule**:
  $$W_t = \lambda_t(\text{NM}, \alpha\beta)\,\Big[W_{t-1} + \tilde{\eta}_t(\text{NM}, \gamma)\,\big(v_t - W_{t-1} k_t\big) k_t^\top\Big]$$
  (or equivalently $W_t = \lambda_t W_{t-1} + \eta_t (v_t - \lambda_t W_{t-1} k_t) k_t^\top$ when decay precedes the delta residual). Upgrading scalar $\lambda_t$ to the 4-timescale $H$-stabilized cascade yields an $O(1)$-memory-per-token, self-stabilizing adaptive memory cortex.

---

## 5. Three Non-Vacuous Theorems to Prove (Stage 1 Target)

1. **Theorem 1 — Zero-Harm & Multi-Layer Small-Gain ISS Stability:**
   At $\alpha_l = 0$ for all $l$, $(M, N)$ is identically equal to $M$ (zero baseline degradation). For a **parallel-feedback** interconnection of $L_M$-Lipschitz tapped blocks/layers into a shared cortical state, if $\Phi_{\text{ctx}}$ has bounded incremental gain $L_{\Phi,l}$ enforced by PV divisive inhibition and bounded ionic $H_i$, then the small-gain condition
   $$\sum_{l} |\alpha_l|\, L_{M,l}\, L_{\Phi,l}\, \|E_{\text{in},l}\|\, \|D_{\text{out},l}\| < 1$$
   implies closed-loop input-to-state stability (ISS). For arbitrary **series-coupled** multi-layer chains with cross-layer feedback, Stage 1 will replace the sum condition with the spectral-radius small-gain criterion $\rho(\Gamma) < 1$ on the interconnection gain matrix $\Gamma$, and in multiplicative mode tie the clamping envelope $1 + \alpha_l g_l(t) \in [1 - \varepsilon, 1 + \varepsilon]$ ($0 < \varepsilon < 1$) directly to that gain bound.
2. **Theorem 2 — Dynamical & Continual-Adaptation Separation:**
   For any frozen memoryless or finite-window ($W < \infty$) model $M$, on nonstationary drift / beyond-window context-switching tasks ($T \gg W$), $M$ incurs an irreducible risk/regret floor $\mathcal{R}(M) \ge c > 0$, whereas $(M, N)$ with multi-timescale state and local HDP achieves strictly lower tracking risk without modifying any base parameter of $M$ via backpropagation.
3. **Theorem 3 — Non-Circular Cortical Specificity:**
   Explicit regime conditions under which (a) natural $\gamma$ phase-window STDP selectivity outperforms asynchronous firing at matched mean rate, (b) top-down predictive silencing produces event-driven plasticity sparsity scaling with surprise rather than sequence length, and (c) multi-timescale cascade + ionic homeostasis prevents weight divergence/forgetting that breaks single-timescale fast weights under abrupt distribution shift.

---

## 6. Pre-Registered Falsification Protocol & Matched-Budget Comparator Ladder

### Proving Grounds
- **Primary (`M2`):** small frozen JAX Transformer $F$ ($4\text{–}6$ layers, $d = 128$, context window $W = 32$) evaluated on beyond-window ($T \gg W$) continual rule switching, rule-revisit forgetting, and oddball/distractor stress tests (comparing **two-tap subset** vs **all-layer** modulation).
- **Secondary generality checks (post-`M2`):** drifting frozen MLP (`M1`), frozen `jaxfne` spiking circuit (`M3`), and delayed noisy control plant (`M4`).

### Same-Tap, State-/Budget-Matched Comparator Ladder

Matched resource contract pinned for Stage 1: match **dynamic state dimension** (`state_dim`) across `B2`, `B3`, and `N_ctx` (and report both parameter count and FLOPs/token alongside every result table so no arm wins via hidden capacity).

| Arm | Definition | Role / What It Falsifies |
| --- | --- | --- |
| `B0` | Bare frozen `F` | Baseline floor |
| `B1` | Frozen `F` + static low-rank residual / parameter adapter | Tests whether online adaptation is needed |
| `B2` | Frozen `F` + continuous single-timescale DeltaNet / Hebbian fast weights | Tests whether multi-timescale / cortical structure beats standard fast weights |
| `B3` | Frozen `F` + rate-only multi-timescale Predictive Routing cortex (no spikes/oscillations) | Isolates spikes + oscillations from multi-timescale PR equations |
| `N_ctx` | Frozen `F` + full spiking + oscillatory ($\gamma$/$\alpha\text{–}\beta$) `JDNA(A, L, N)` HDP cortex (`1-6-180` $\to$ `3-6-540` $\to$ `3-6-18k`) | Candidate full node |
| `N_ctx_no_osc` | `N_ctx` with phase-scrambled oscillations (matched mean rate) | Non-circular causal falsifier for oscillatory contribution |
| Motif ablations | `-PV`, `-SST`, `-VIP`, `-STD`, `-H_homeostasis`, `-cascade` | Component necessity |

### Reporting & Stop Rules
- **Separate evaluation axes:** (1) beyond-window accuracy, (2) rule-revisit retention, (3) surprise-normalized spike/update sparsity, (4) stability under abrupt shift / scale invariance across `1-6-180`, `3-6-540`, `3-6-18k`.
- **No gate relaxation:** if `B2` or `B3` ties or beats `N_ctx` on stationary accuracy, report that boundary verbatim; `N_ctx` earns specificity claims only on axes where it beats matched controls without circular gating.
- **Scale-invariance decompression check:** the exact same `< 2 KB` genome must decompress across `1-6-180`, `3-6-540`, and `3-6-18k` via Stage 8 spontaneous-wave + HDP self-calibration without per-size manual retuning.
- **Governance:** development strictly on `JDNA_LEARN_DEV_SEEDS_8 = [12018..12025]`; `JDNA_LEARN_CONF_SEEDS_8 = [12027..12034]` reserved/owner-locked; `empirical_omission_data_accessed = False`.
