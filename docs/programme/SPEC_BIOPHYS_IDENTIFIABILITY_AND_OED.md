# SPEC — Biophysical Identifiability and Optimal Experimental Design (`SCI-BIOPHYS-IDENT-OED-1`)

**Date:** 2026-12-21  
**Status:** ACTIVE (Authorized Planned Major Action — Blocks 1–3)  
**Repository:** `HNXJ/jaxfne-research` (`dev` baseline `0f3bf070`, following `a5dfe143`)  
**Engine Provenance:** `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372` (read-only)  
**Predecessor:** `docs/programme/NOTE_ADEX_BIOPHYS_IDENTIFIABILITY.md` (`results/biophysics/adex_biophys_identifiability_v1.json`)

---

## 1. Objective & Scope

Establish a mathematical biophysics programme determining:
1. Which biophysical parameters and competing mechanisms are identifiable from experimentally realizable neural observations (single-compartment intracellular, extracellular/rate-only, stochastic, heterogeneous, and circuit-level).
2. Which physically admissible perturbation protocols maximize parameter-identifying and mechanism-discriminating information per unit experimental cost.

**Strict Empirical Firewalls & Holds:**
- No protected empirical datasets or result-derived model-selection constraints enter this programme.
- Held scientific seeds (`2026`, `7201..7212`, `7301..7312`, `8301..8312`) remain untouched. Fresh dev seeds are strictly confined to `9301..9699`.
- `docs/programme/SPEC_ASPB_SCP_P1_CONFIRMATORY.md` (SHA-256 `6ff4c7a11de7b71414063b06e3d378b273f1b272104d41b7f25282e8123f7b50`), `origin/main` in both repos, `temp/release-v0518@ad260d72`, Fixation-GLO active files, and negative optimizer findings (`AGSDR`, `JF-GN` downstream-only) are preserved intact.

---

## 2. Mathematical Formulation

For log-parameter vector $\eta = \log \theta$ with observable vector $\rho(\eta)$ and measurement covariance $\Sigma_\rho$:
$$J(\eta) = \frac{\partial \mathbb{E}[\rho(\eta)]}{\partial \eta}, \qquad \mathcal{I}(\eta) = J^\top \Sigma_\rho^{-1} J.$$

**Optimal Experimental Design Criteria (over admissible 3-trial, 600 ms designs):**
- **D-optimality:** $\frac{1}{p}\log\det \mathcal{I}$ (minimizes confidence-ellipsoid volume).
- **E-optimality:** $\lambda_{\min}(\mathcal{I})$ (maximizes worst-direction information).
- **A-optimality:** $\operatorname{tr}(\mathcal{I}^{-1})$ (minimizes mean relative parameter variance).
- **T-optimality (model discrimination, AdEx vs EIF):** $\|\rho_{\text{AdEx}} - \rho_{\text{EIF}}(\hat{\theta}_{\text{EIF}})\|_{\Sigma^{-1}}^2$.
- **Cost efficiency:** D-information per unit stimulus energy $\log\det \mathcal{I} / \sum_s \int I_s(t)^2\,dt$.

**Physical Admissibility Constraints (single-neuron library):**
- Current amplitude: $|I(t)| \le 400\text{ pA}$
- Membrane voltage floor: $V_{\min} \ge -90\text{ mV}$
- Mean firing rate ceiling: $\bar{r} \le 80\text{ Hz}$
- Precision: `JAX_ENABLE_X64=1` on CPU; exact `integrator="exp"` and `substep_events=True`.

**Event-Aware Objectives (accommodating differing spike counts & crossings):**
- Smoothly clipped membrane potential: $V_{\text{clip}}(t) = V_{\text{cap}} - \frac{1}{\beta}\operatorname{softplus}(\beta(V_{\text{cap}} - V(t)))$, preserving subthreshold/near-threshold curvature while removing 58 mV AP discontinuities.
- Multi-scale soft spike-rate kernel: sigmoid spike indicator convolved with Gaussian kernels at $\tau \in \{2, 8, 25\}\text{ ms}$, providing finite gradients across spike-count bifurcations.
- Matched event distance: 1D sorted spike-time distance with explicit count-mismatch penalty for derivative-free search and honest held-out scoring.
- Two-stage hybrid fit (`O_hybrid_2stage`): Stage 1 smooth event-aware `L-BFGS-B` -> Stage 2 exact `substep_events` `L-BFGS-B` polish (activated strictly when Stage 1 lands in the matching spike-count basin).

---

## 3. Programme Blocks & Deliverables

| Block | Deliverable Receipt | Core Question |
| --- | --- | --- |
| **Block 1** | `results/biophysics/biophys_block1_inverse_qual_v1.json` | Profile-loss surfaces, fixed-`s_idx` discontinuities, event-aware objectives, matched AdEx vs EIF, 20-seed CRLB calibration |
| **Block 2** | `results/biophysics/biophys_block2_oed_v1.json` | Exhaustive $\binom{8}{3}=56$ admissible OED comparison (D/E/A/T-optimality, cost efficiency) + 10-seed recovery validation |
| **Block 3** | `results/biophysics/biophys_block3_practical_multiscale_v1.json` | Noise/sampling degradation, 6-modality observability matrix, exact OU stochasticity, population heterogeneity, 2-pop E–I circuit extension |
| **Synthesis** | `docs/programme/NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED_SYNTHESIS.md` | Separate evaluation of Scientific Validity, Evidential Strength, Established Contribution, Total Resource Cost, and Negative Results |
