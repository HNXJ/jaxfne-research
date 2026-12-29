# `biophys-oed-multitask` — Specification v0.1

**Status:** `PROPOSED` (public specification; no simulation executed; owner approval required before consuming reserved seeds).
**Engine target:** `JaxFNE >= v0.5.19` (`float64` `jax.jacfwd` Fisher/Jacobian analysis, `JAX_DEFAULT_MATMUL_PRECISION=highest`).
**Parent lineages:** `fixation-glo` (frozen `2f8b1ac9`, single-task `D_3` OED) and `pathway-sequence-learner` competence benchmarks.
**Firewall:** Strictly public and blind. Zero unpublished empirical outcomes, private draft identifiers, or host-specific paths.

## 1. Motivation & Gap

Two established limitations motivate combining multi-task optimal experimental design (OED) with a neural-vs-minimal-integrator competence test:
- **Gap 1 (remaining parameter sloppiness):** under single-task `D_3` OED on `fixation-glo`, `float64 jacfwd` broke the rank deficiency of nominal design `D_0` (`3/6 -> 6/6`, `+59.9 nats`) and bounded `g_err` and `tau_STD` (lower), yet left `4/6` biophysical parameters sloppy under 95% profile-likelihood bounds.
- **Gap 2 (carrier vs. competence):** on `s_est`-free sequence tests (`P4`), plastic 3-area PFC (`0.659`) outperformed static/reactive baselines (`0.000`) and constant carriers (`0.487`), but a minimal 1-DOF leaky tracker (`0.677`) still edged it slightly.
- **Objective:** (a) select multi-task, perturbation-rich experimental designs via `float64` greedy D-optimal OED to test how many of the `4/6` sloppy parameters become genuinely bounded; and (b) construct non-stationary, multi-context, interference sequence benchmarks that test when plastic multi-area neural circuits strictly outperform minimal 1-DOF integrators under matched readout complexity.

## 2. Multi-Task OED & Competence Protocol

1. **Multi-task Fisher information (`float64 jacfwd`):**
   - Stack task families: rhythmic oddball/SOA sweeps, conductance/gain perturbations, continuous block-transition streams, and `DMS` distractor interference conditions.
   - Compute exact `float64` Jacobians wrt all target biophysical parameters; run greedy D-optimal design selection (`D_0 -> D_k`) and verify 95% profile-likelihood confidence bounds on every parameter (do not rely on local Fisher curvature alone).
2. **Non-stationary sequence competence benchmark:**
   - Include rapid rule reversals, interleaved multi-context sequences (`A/B` with varying hazard rates), and distractor interference where a single scalar leaky state is theoretically rank-limited.
   - Compare plastic multi-area networks (`fixation-glo` / `fixation-oglo`) against matched-readout minimal comparators (`1-DOF` leaky tracker, `2-DOF` linear state-space baseline) with strict out-of-sample held-out evaluation.

## 3. Disjoint Seed Registry, Negative Controls & Falsifiers

- **Retired/locked seeds (FORBIDDEN to reuse, per `SPEC_FIXATION_AUTOMATA_V2.md:5`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Reserved fresh disjoint seeds (owner-gated before execution):** `OED_MT_CONF_SEEDS_8 = [12527..12534]` (verified zero hits across `docs/subprojects/`, `docs/*.md`, `jomission/`, `scripts/`, `manifests/`).
- **Mandatory negative controls:**
  - `C0_StaticRandom`: fixed random-weight recurrent network with identical readout (floor control).
  - `C1_1DOF_LeakyTracker`: tuned scalar leaky integrator (ceiling control for history-only sufficiency).
  - `C2_ShuffledContext`: context-label permutation null preserving marginals and trial order.
- **Falsifiers:**
  - **Identifiability:** if a parameter remains unbounded by its 95% profile likelihood under `D_k`, mark it `NON_IDENTIFIABLE` even if local Fisher eigenvalues are nonzero.
  - **Competence:** if the minimal `1-DOF` leaky tracker matches or exceeds the plastic multi-area circuit within seed uncertainty on the non-stationary benchmark, report the null and do not claim architectural necessity.
  - **Numerical precision:** any `float32` vs. `float64` Jacobian sign or rank disagreement invalidates the design step (`JAX_DEFAULT_MATMUL_PRECISION=highest` required).

## 4. Visualization & Verification Contract

Required before declaring any executed lineage complete (`manifests/visualization_contract.json`):
- `V0`: task-family design matrix and parameter-sensitivity schematic.
- `V1`: initial 1 s baseline raster / trace check confirming finite, stable dynamics for each task family.
- `V2`: final held-out sequence traces comparing plastic circuit vs. `1-DOF` leaky tracker across reversal and interference blocks.
- `V3`: atlas showing log-determinant gain across `D_0 -> D_k`, 95% profile-likelihood slices for all parameters, and paired out-of-sample margin vs. `C1_1DOF_LeakyTracker`.
