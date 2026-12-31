---
name: jaxfne-identifiability-oed
description: Qualified workflow for biophysical identifiability, Fisher Information Matrix (FIM) analysis, profile loss, multistart recovery, optimal experimental design (OED), and competing-model discrimination in jaxfne-research.
---

# JaxFNE Identifiability & OED Workflow

Use this six-stage sequence when quantifying parameter identifiability, designing perturbation protocols, or comparing competing mechanistic hypotheses. Seal the spec, parameter bounds, seeds, and multiple-comparison family before running.

## Stage 1 — Sensitivity Verification
- Compute parameter sensitivities via `jax.jacfwd` (preferred for small parameter vectors) or forward-mode AD on the exact simulator call.
- Cross-check AD gradients against centered finite differences across multiple step sizes on at least one interior point before trusting any Fisher or optimization result.
- Confirm zero-dose / null-perturbation identity (`max_abs_delta == 0.0`) and precision settings (`JAX_DEFAULT_MATMUL_PRECISION=highest` or `float64`).

## Stage 2 — Fisher Spectrum (Local)
- Form the Gauss–Newton / Fisher Information Matrix (FIM) from noise-weighted sensitivities.
- Report full eigenspectrum, numerical rank, condition number, singular directions, and Cramér–Rao lower bounds (CRLBs) — never a single scalar summary alone.
- Flag silent zero-sensitivity columns immediately (e.g. disconnected populations, clamped parameters, or inactive synapses yield rank collapse).
- For rectangular Jacobians (`m < n`), NumPy `svd` returns only `min(m, n)` singular values and can falsely report `condition_number = 1.0` unless gated on `rank == n_params` (report `null` in strict RFC 8259 JSON, never `Infinity`).

## Stage 3 — Profile Loss (Semi-Global)
- Sweep each target parameter across its physiological box while re-optimizing nuisance parameters.
- Diagnose practical non-identifiability (flat valleys, curved banana ridges, bound saturation) that a locally well-conditioned FIM misses.
- Record where bounds constrain the profile rather than the likelihood.

## Stage 4 — Multistart Recovery (Global)
- Evaluate parameter recovery from diverse initializations with a fixed evaluation budget and explicit box constraints (e.g. clipped Levenberg–Marquardt).
- Report **both** median error and tail risk (`p90`, max error, convergence fraction). An optimizer can cut `p90` tail risk sharply without winning median error at a tight budget.
- Keep optimizer comparisons paired on identical seeds, noise realizations, and eval budgets.

## Stage 5 — Competing-Model Discrimination
- Test protocol leverage across every competing ablation separately (e.g. no-inhibition, no-adaptation, fixed-fast-E), not solely through a pooled `min(ablated) - full` scalar.
- Verify that the chosen perturbation duration and site excite the parameter governing each ablation (short pulses can boost one separation while starving slow adaptation coupling).
- Preserve opposite-sign and regime-dependent results verbatim (e.g. `D`-optimal vs `E`-optimal across distinct regimes).

## Stage 6 — Uncertainty Propagation & Locked Confirmation
- Propagate uncertainty via bootstrap CIs over the true unit of inference (seed/subject/area) and apply Holm–Bonferroni correction across the predeclared primary contrast family (`m`).
- Reserve a disjoint held-out seed bank for single-shot prospective confirmation; retire confirmation seeds permanently after execution regardless of outcome.
- Preserve `NOT CONFIRMED`, `NULL`, and opposite-sign outcomes verbatim as diagnostic findings without post-hoc retuning.

## Guardrails
- Omission firewall: keep `empirical_omission_data_accessed = false` on blind model lineages.
- Record exact `jaxfne` version, `jax` version, backend, dtype, seed list, wall time, and repeat-determinism diff in the JSON receipt.
- Never promote a dev-seed trend to a confirmatory claim before single-shot execution on locked seeds.
- Keep module-level `float64` constants as plain NumPy (`np.float64`) and convert via `jnp.asarray(...)` inside call sites; import-time `jnp.asarray(..., dtype=jnp.float64)` silently truncates to `float32` if imported before `jax.config.update("jax_enable_x64", True)`.
