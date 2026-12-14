# JaxFNE-Research (package: `jomission`)

Mechanistic computational neuroscience research, biological models, theoretical developments, experimental protocols, simulations, and manuscripts built upon the frozen **JaxFNE** modeling library (`jaxfne==0.5.8` execution authority).

- **Repository:** `https://github.com/HNXJ/jaxfne-research` (formerly `HNXJ/jomission`)
- **Scientific Atlas & Dashboard:** `https://hnxj.github.io/jaxfne-research/`
- **Internal Python package:** `jomission` (retained for scientific continuity, sealed artifact reproducibility, and pinned execution environments)
- **Canonical separation:** `jaxfne` provides the general-purpose modeling toolbox; `jaxfne-research` houses LANSA, Fixation, plasticity, ephaptic coupling, and predictive routing investigations; `jnwb` handles synthetic and experimental neuroscience data analysis.

Simulation output is not evidence for empirical manuscripts or for JaxFNE itself.

## Subprojects

- **jomission-lansa** — spectrolaminar cortex. The best-matching small cortex model per V1/V4/FEF becomes the model used in the omission paradigm.
- **jomission-fixationboat** — the task on which jomission-oxm runs. Given a sequence of waves: A (45°), B (135°), or random R (A ~ B, 50% Bernoulli). A boat is controlled by deep-layer E neurons of FEF. We determine which E or I population, or which layer, is the best controller on a minimal V1–V4–FEF model (3000 neurons, 1000 per area, canonical connections as in the dashboard; layers may be expanded). HDP stays in the spectrolaminar motif model.
- **jomission-oxm** — the omission paradigm on the fixation boat. A/B/R are moving-grating waves, with timing and context identical to the in-vivo omission paradigm. A is the environment wave, input to L4 of V1/V4 as it changes distance from fixation. FEF eye neurons adjust the boat's ±u, v movement through spiking. The decision is made from the firing of two groups, left–right and up–down.

## Architecture

```
V1 → V4 → FEF → PFC
X = { X_{a,l,c} }   a=area, l=layer, c={E,PV,SST,VIP}
C_t = (X_t, H_t, Theta_t, D_t)  →  q_t → φ_t → y_t
```

- 4 cortical areas, laminar (L1, L2/3, L4, L5, L6) × E/PV/SST/VIP populations, explicit FF/FB.
- Continuous trajectory: `init → baseline → ≥1000s AAAB/BBBA exposure → omission → recovery` with no reset of `(X,H,Θ,D)`.
- JaxFNE provides neurons, synapses, HDP/RBD, continuation state, delays, source/field/probe.

## Paradigm: authoritative timing (p1-relative)

| epoch | start (ms) | end (ms) | duration |
|-------|------------|----------|----------|
| fx    | -500       | 0        | 500 ms   |
| p1    | 0          | 531      | 531 ms   |
| d1    | 531        | 1031     | 500 ms   |
| p2    | 1031       | 1562     | 531 ms   |
| d2    | 1562       | 2062     | 500 ms   |
| p3    | 2062       | 2593     | 531 ms   |
| d3    | 2593       | 3093     | 500 ms   |
| p4    | 3093       | 3624     | 531 ms   |
| d4    | 3624       | 4124     | 500 ms   |

A full trial lasts 4624 ms. The p1→d4 span is 4124 ms and includes fixation. `X` means no stimulus during the 531-ms slot. The interval is **not** deleted: the temporal geometry is identical on omission trials.

12 conditions:

```
A: AAAB  AXAB  AAXB  AAAX
B: BBBA  BXBA  BBXA  BBBX
R: RRRR  RXRR  RRXR  RRRX

p2 omission: AXAB  BXBA  RXRR
p3 omission: AAXB  BBXA  RRXR
p4 omission: AAAX  BBBX  RRRX
```

Omission-local windows (time reindexed to t=0 at expected onset): `[-1000,+1000] ms`, baseline `[-250,-50] ms`, omission slot `[0,531] ms`, post `[531,1000] ms`. Do not pool p2/p3/p4 before you test position dependence.

**UNRESOLVED** (explicitly `None`, never invented): reward schedule, full fixation schedule, exact stimulus metadata (identity A/B/R is canonical, visual parameters pending), block ordering, AAAB:BBBA ratio beyond condition taxonomy.

`PARADIGM_EXACT` = exact for currently authoritative variables. Unresolved fields remain `UNRESOLVED`.

## Timescales

- `τ_H ∈ {0.1, 1, 10, 100, 1000} s`: initial design. Each H_k has explicit meaning/driver/domain/coupling. HDP `τ_Θ ≫ τ_X`, bounded, switchable.
- `H` = finite-dimensional biophysical/history state, **not** homeostasis.

## Recording

`C_t → q_t → φ_t → y_t` via JaxFNE source/readout. Outputs: `SPK`, `MUAe-like`, `LFP-like`, `CSD-like`, band/TFR. Terminology stays `*-like` until physical calibration.

## Evaluation (frozen, not tuned)

```
T1 sparse omission-linked spiking
T2 higher-order bias
T3 weak V1 population omission spiking
T4 frontal low-gamma omission effect
T5 gamma-rate coupling
T6 weaker field coupling for omission-selective units
T7 absence of strong fixed between-area lead/lag
```

Failures are evidence about the model.

## First milestone (historical 2026-08 snapshot; active items in `manifests/todo.json`)

- [x] stale mlxEngine removed (provenance: `a526f58`, tree `dcaf37b`)
- [x] JaxFNE installed (`0.4.17` at this milestone; current execution authority `0.5.8` in `manifests/current_state.json`)
- [ ] exact paradigm validation passes
- [ ] 4 areas × layer × E/PV/SST/VIP instantiated
- [ ] FF+FB graph instantiated (`W_{(a,l,c)→(a',l',c')}`)
- [ ] short continuous trajectory executes, H/HDP survive trial boundaries
- [ ] omission removes input but preserves timing
- [ ] JaxFNE source/readout path executes
- [ ] deterministic manifest, tests pass

## Structure

```
jomission/
  paradigm/     exact timing + conditions
  network/      populations, geometry, connectivity, builder
  dynamics/     H-state, HDP config
  simulation/   continuous trajectory orchestration
  recording/    probes, LFP/CSD-like
  analysis/     T1–T7 + Δ_exposure
  ablations/    factorial controls
  configs/      area-specific fractions, connectivity tables
  anatomy/      Chen 2023 macaque laminar tensors & presets
  laminar/       Herrera-aligned column & ephaptic operators
  fixation_boat/ closed-loop visual-motor fixation & GLO
  visual/        LGN quadrature DoG front-end
  harness/       manifest, gate, handoff, and seal validators
  qualification/ target bands & diagnostic qualification
  tfne/          TFNE context & circuit helpers
  visualization/ model summary & atlas rendering
  visualize/     legacy report helpers
tests/          tiered test suites (manifests/test_tiers.json)
manifests/      current_state.json, todo.json, sealed_artifacts.json
results/        tracked JSON receipts
scripts/        experiment, verification, and dashboard builders
docs/           PROGRAMME_COVERAGE_MATRIX.md, HANDOFF_CURRENT.md, OPEN.md
paper/          active manuscripts (jomission_lansa_v3_herrera, jomission_fixation_glo_v1) & frozen archives
site-src/       GitHub Pages scientific atlas sources
```

## Project status and plans

The authoritative execution state and authorized work are in `manifests/current_state.json` and `manifests/todo.json`; see `AGENTS.md`, `MEMORY.md`, `docs/PROGRAMME_COVERAGE_MATRIX.md`, and [context audit and near-term dependencies](docs/CONTEXT_AUDIT_2026-11-13.md) for routing and coverage.

## Provenance

- Stale tree archived at provenance commit `a526f58d69060c1762fa86c0303c3b10b8dd3754` (tree `dcaf37b`).
- Engine: `jaxfne==0.5.8` (execution authority recorded in `manifests/current_state.json` and `pyproject.toml`).
- History preserved; active development lands on `dev` (`main` merges and pushes require explicit owner authorization).

## Install

```bash
pip install -e .[dev]
```

## Tests & Verification

Run `python scripts/project_check.py` (or `--offline` when offline) for Tier-0 workspace, manifest, and policy verification. Run lower covering tiers per `manifests/test_tiers.json` rather than bare whole-tree `pytest` (Tier 3 executes scientific simulations only under an authorizing TODO).
