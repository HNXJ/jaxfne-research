# `LansaLean`: Formal Mathematical Sufficiency for LANSA

Standalone Lean 4 (`v4.28.0`) + Mathlib (`v4.28.0`) formalization of the mathematical identities, nonoscillatory crossover sufficiency, and structural robustness results underlying LANSA.

## Epistemic Boundary (Three Verification Layers)

1. **Layer 1 — Formal mathematics (this package):** Machine-checked algebraic, topological, and spectral implications under explicit premises.
2. **Layer 2 — Electromagnetic & biophysical realization:** Rall cable equations, Kirchhoff current conservation (`apical_cable_plausibility.py`), finite line-source volume conduction (`scripts/run_lansa_p8_scientific_closure.py`), and 1D point-source Campbell analysis (`scripts/run_lansa_p9_campbell_anatomy.py`).
3. **Layer 3 — Empirical neuroscience:** Macaque laminar LFP (`lansa_lfp_Y.json`) and Chen et al. (2023) cytoarchitecture (`macaque_population_tensor.json`).

**Lean proves the mathematical implications of Layer 1 only; it does not prove that biological cortex satisfies the premises or that the two-population low-pass model is a complete description of the 5,000-neuron AdEx simulation.**

## Reproducibility

```bash
cd formal/lansa_lean
lake exe cache get
lake build
lake env lean LansaLean/AxiomCheck.lean
```

## Theorem Inventory

### 1. Spectral Positivity (T1 — `quadraticForm_nonneg_of_posSemidef`)
- **Symbolic:** $\mathbf{S} \succeq 0 \implies \operatorname{Re}(\mathbf{k}^\dagger \mathbf{S} \mathbf{k}) \ge 0 \;\land\; \operatorname{Im}(\mathbf{k}^\dagger \mathbf{S} \mathbf{k}) = 0$.
- **Worded:** Extracellular power projected from any positive-semidefinite current cross-spectral matrix is real and nonnegative.
- **Assumptions & units:** $\mathbf{S} \in \mathbb{C}^{n\times n}$ Hermitian PSD ($\mathrm{pA}^2/\mathrm{Hz}$), $\mathbf{k} \in \mathbb{C}^n$ ($\mathrm{mV}/\mathrm{pA}$).
- **Proof:** Follows from `Matrix.PosSemidef.dotProduct_mulVec_nonneg` and `Complex.nonneg_iff`.
- **Biological boundary:** Guarantees physical nonnegativity of exact projections; does not prevent negative artifacts if a truncated/non-PSD surrogate covariance is used.

### 2. Covariance Layer Partition (T2 — `covariance_layer_partition`)
- **Symbolic:** $\mathbf{k}^\dagger \mathbf{S} \mathbf{k} = P_{\mathrm{self}} + P_{\mathrm{within}} + P_{\mathrm{between}}$.
- **Worded:** Total extracellular LFP power equals single-cell auto-power plus within-layer cross-power plus between-layer cross-power.
- **Assumptions & units:** Arbitrary finite source index `Fin n` and layer map `Fin n → Fin L`.
- **Proof:** Pointwise indicator split over $(i=j)$, $(i\neq j \land \ell_i=\ell_j)$, and $(\ell_i \neq \ell_j)$, summed by `Finset.sum_add_distrib`.
- **Biological boundary:** Algebraically exact for scalar source entries `Fin n → ℂ` (e.g., cell-level LFP contributions $S_{ij}^{\mathrm{cell}} = \mathbf{k}_i^\dagger \mathbf{S}_{ij} \mathbf{k}_j$ with $k_{\mathrm{eff}}=\mathbf{1}$); cross terms are signed and can cancel destructively, so $P_{\mathrm{self}}$ alone is not a causal separation if recurrent dynamics alter single-cell spectra.

### 3. Modal Projection Identity & Observability (T3 — `modal_projection_identity`, `modal_nullspace_invisibility`, `modal_observability_dominance_of_null`, `modal_observability_dominance_exists`)
- **Symbolic:** $\mathbf{S} = \sum_m \lambda_m \mathbf{u}_m \mathbf{u}_m^\dagger \implies \mathbf{k}^\dagger \mathbf{S} \mathbf{k} = \sum_m \lambda_m \|\mathbf{k}^\dagger \mathbf{u}_m\|^2$; $\mathbf{k}^\dagger \mathbf{u}_m = 0 \implies \lambda_m \|\mathbf{k}^\dagger \mathbf{u}_m\|^2 = 0$.
- **Worded:** Extracellular LFP power equals the sum over intracellular current modes of mode strength times geometric observability; modes orthogonal to the observation vector are extracellularly invisible.
- **Assumptions & units:** Finite mode decomposition ($\lambda_m \in \mathbb{R}$, $\mathbf{u}_m, \mathbf{k} \in \mathbb{C}^n$).
- **Proof:** Multilinearity of sums and `Complex.mul_conj` (`‖z‖^2 = z * conj z`).
- **Biological boundary:** Separates dynamical strength $\lambda_m$ from electrode/dipole geometry $|\mathbf{k}^\dagger \mathbf{u}_m|^2$; does not determine which modes a spiking network excites.

### 4. Independent-Source Additivity (T4 — `independent_source_additivity`)
- **Symbolic:** $(\forall i \neq j,\, S_{ij}=0) \implies \mathbf{k}^\dagger \mathbf{S} \mathbf{k} = \sum_i S_{ii} \|k_i\|^2$.
- **Worded:** When cross-cell current covariances vanish, total extracellular power reduces to the incoherent sum of individual source powers weighted by squared observation gain.
- **Assumptions & units:** Uncorrelated current channels ($S_{ij}=0$ for $i\neq j$).
- **Proof:** Row-wise collapse of off-diagonal zero terms.
- **Biological boundary:** Idealized $\rho=0$ Campbell limit; real recurrent networks exhibit nonzero cross-cell covariance.

### 5. Uniform Density-Scaling Invariance & Coherent Scaling (T5, T5b — `normalized_density_scaling_invariance`, `uniform_correlation_scaling`)
- **Symbolic:** $P_{\max}(c\boldsymbol{\nu}) = c\,P_{\max}(\boldsymbol{\nu})$ and $P_\phi(z; c\boldsymbol{\nu}) / P_{\max}(c\boldsymbol{\nu}) = P_\phi(z; \boldsymbol{\nu}) / P_{\max}(\boldsymbol{\nu})$ for $c > 0$; for $N$ equal-power unit-gain sources with correlation $\rho$, $P = N P_0 (1 + (N-1)\rho)$.
- **Worded:** Uniformly scaling source density or firing rate leaves the column-normalized spectrolaminar map unchanged; uniform pairwise correlation amplifies collective power by $1 + (N-1)\rho$.
- **Assumptions & units:** $c > 0$ dimensionless; $P_0 \in \mathbb{C}$; $\rho$ dimensionless.
- **Proof:** Linearity of finite sums and cancellation of $c \neq 0$; explicit summation of diagonal vs. off-diagonal entries.
- **Biological boundary:** Shows uniform global scaling of density or firing rate cannot alter column-normalized depth–frequency maps under fixed kernels; depth-heterogeneous density, morphology, or kinetic differences are required.

### 6. Nonoscillatory Two-Population Spectral Crossover (T6 — `nonoscillatory_spectral_crossover`, `nonoscillatory_spectral_crossover_formula`, `spectralRatio_strictMonoOn`)
- **Symbolic:** For $P_l(\omega) = A_l/(1+\omega^2\tau_l^2)$ with $0 < A_S < A_D$, $0 < \tau_S < \tau_D$, and $A_D \tau_S^2 < A_S \tau_D^2$, $\mathcal{R}(\omega)=P_S(\omega)/P_D(\omega)$ is strictly increasing on $[0,\infty)$, and there exists a unique $\omega_* = \sqrt{(A_D-A_S)/(A_S\tau_D^2 - A_D\tau_S^2)} > 0$ where $P_D > P_S$ on $[0,\omega_*)$ and $P_S > P_D$ on $(\omega_*,\infty)$.
- **Worded:** Two nonoscillatory low-pass populations with larger deep amplitude/time constant and smaller superficial amplitude/time constant necessarily reverse dominance at a unique positive crossover frequency.
- **Assumptions & units:** $A_S, A_D > 0$ (DC power, $\mathrm{mV}^2/\mathrm{Hz}$), $\tau_S, \tau_D > 0$ ($\mathrm{s}$), $\omega \ge 0$ ($\mathrm{rad}/\mathrm{s}$).
- **Proof:** `field_simp`/`nlinarith` monotonicity of $(1+\omega^2\tau_D^2)/(1+\omega^2\tau_S^2)$ and `Real.sqrt` witness.
- **Biological boundary:** Idealized two-population first-order low-pass model; real cortical LFP combines multi-compartment cables, 12 populations, and recurrent covariance.

### 7. Openness, Structural Robustness & Band-Specific Sufficiency (T7 — `admissibleSLRegion_nonempty`, `admissibleSLRegion_isOpen`, `admissibleSLRegion_robust`, `bandSLRegion_nonempty`, `bandSLRegion_isOpen`, `bandSpecific_spectral_crossover`)
- **Symbolic:** $\Omega_{\mathrm{SL}} \subset \mathbb{R}^4$ and $\Omega_{\mathrm{SL}}(\omega_{\alpha\beta},\omega_\gamma) \subset \Omega_{\mathrm{SL}}$ are nonempty and open; every $\Theta$ in $\Omega_{\mathrm{SL}}(\omega_{\alpha\beta},\omega_\gamma)$ satisfies $P_D > P_S$ on $[0,\omega_{\alpha\beta}]$, $P_S > P_D$ on $[\omega_\gamma,\infty)$, and $\omega_* \in (\omega_{\alpha\beta},\omega_\gamma)$.
- **Worded:** Strict spectral crossover and band-specific $\alpha/\beta$-vs.-$\gamma$ polarity persist across open neighborhoods of parameters without fine-tuning.
- **Assumptions & units:** $0 < \omega_{\alpha\beta} < \omega_\gamma$ ($\mathrm{rad}/\mathrm{s}$), $\Theta = (A_S, A_D, \tau_S, \tau_D) \in \mathbb{R}^4$.
- **Proof:** Continuous preimages of `isOpen_lt` (`Metric.isOpen_iff`) and explicit rational witness construction for `bandSLRegion_nonempty`.
- **Biological boundary:** Establishes mathematical robustness under continuous parameter variation; biological occupancy of $\Omega_{\mathrm{SL}}(\omega_{\alpha\beta},\omega_\gamma)$ is tested empirically in `lansa_campbell_anatomy_robustness_v1.json`.

### 8. Sample-Covariance Dimensionality Bound (T8 — `participationRatio_bounds`, `sampleCov_rank_le_min`, `sampleCov_dimensionality_bound`)
- **Symbolic:** $1 \le \mathrm{PR}(\boldsymbol{\lambda}) \le \#\{i : \lambda_i \ne 0\} \le \operatorname{rank}(\mathbf{Q}\mathbf{Q}^\dagger) \le \min(N, R)$ for $\mathbf{Q} \in \mathbb{C}^{N\times R}$ and nonnegative nonzero eigenvalues $\boldsymbol{\lambda}$.
- **Worded:** Estimated effective dimensionality $\le$ estimated covariance rank $\le$ available spectral realizations.
- **Assumptions & units:** $N, R \in \mathbb{N}$; $\lambda_i \ge 0$ with $\sum_i \lambda_i > 0$ ($\mathrm{pA}^2/\mathrm{Hz}$); $\#\{i:\lambda_i \ne 0\} \le \operatorname{rank}(\mathbf{Q}\mathbf{Q}^\dagger)$.
- **Proof:** Cauchy–Schwarz on active eigenvalue support (`sq_sum_le_card_mul_sum_sq`) combined with `Matrix.rank_mul_le_left`, `Submodule.finrank_le`, and `LinearMap.finrank_range_le`.
- **Biological boundary:** Proves that a $12$-realization multitaper estimator caps $\widehat{\mathrm{PR}} \le 12$ regardless of network size $N_E = 4{,}490$; mode condensation ($\widehat{\mathrm{PR}} \ll 12$) remains informative, whereas near-ceiling values ($\approx 10\text{--}11$) reflect estimator rank saturation rather than full-circuit dimensionality.

### 9. Dipolar Phase-Crossover Interference & Contrast Amplification (T9–T12 — `opposite_dipole_constructive_iff_antiphase`, `opposite_dipole_destructive_iff_inphase`, `same_dipole_constructive_iff_inphase`, `dipolar_band_contrast_amplification`)
- **Symbolic:** For $k_1 k_2 < 0$ and $r > 0$, $P_{\mathrm{cross}} = 2 k_1 k_2 r \cos\phi > 0 \iff \cos\phi < 0$ (and $< 0 \iff \cos\phi > 0$); opposite-dipole anti-phase ($\theta$) paired with in-phase ($\alpha/\beta$) strictly amplifies the $\theta/\alpha\beta$ band power ratio relative to uncoupled auto-power.
- **Worded:** Opposite extracellular current dipoles interfere constructively when anti-phase and destructively when in-phase, amplifying low-to-mid band contrast whenever cross-channel phase flips across frequency.

### 10. Hermitian Operator Two-Channel Expansion & Cauchy–Schwarz Bound (T13–T14 — `operator_two_channel_hermitian_expansion`, `operator_cross_interference_cauchy_schwarz`)
- **Symbolic:** $\sum_r \|\varphi_1(r) + \varphi_2(r)\|^2 = \sum_r \|\varphi_1(r)\|^2 + \sum_r \|\varphi_2(r)\|^2 + 2\operatorname{Re}\sum_r \varphi_1(r)\varphi_2(r)^*$ and $(\operatorname{Re}\sum_r \varphi_1(r)\varphi_2(r)^*)^2 \le (\sum_r \|\varphi_1(r)\|^2)(\sum_r \|\varphi_2(r)\|^2)$.
- **Worded:** Exact multitaper two-channel LFP interference generalizes the scalar dipole law to arbitrary complex observation operators and obeys the Cauchy–Schwarz cross-power bound.
