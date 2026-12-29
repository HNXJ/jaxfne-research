# `oglo-spiking-bridge` — Specification v0.1

**Status:** `PROPOSED` (public specification; no simulation executed; owner approval required before consuming reserved seeds).
**Engine target:** `JaxFNE >= v0.5.19` (conductance-based LIF, `float64` verification checks where precision matters).
**Parent lineage:** `fixation-oglo` (`Automata R1–R6`, `50/50` Lean 4.28.0 theorems, zero oracle flags, `empirical_omission_data_accessed = False`).
**Firewall:** Strictly public and blind. Zero unpublished empirical outcomes, private draft identifiers, or host-specific paths.

## 1. Motivation & Gap

In the frozen 7-area `fixation-oglo` rate model (`Automata R1–R6`), a single parameter vector satisfies multi-task parity across `GLO_7area`, `FourGLO`, `DMS`, and `OGLO_7area` simultaneously. However:
- **Gap (reduced-rate `DMS v6` threshold artifact):** the sharp `0.000 -> 1.000 -> 0.000` inverted-U accuracy curve in `DMS v6` is a deterministic threshold crossing in a reduced-rate model, not a graded psychometric function of biological spiking networks.
- **Objective:** lift the 7-area `fixation-oglo` parameter regime (retaining `OGLO-5` first-beat tempo initialization and `OGLO-6` causal omission kernel) to a **conductance-based spiking LIF realization**, testing whether graded `DMS` behavior and multi-task parity emerge together under finite-size spiking noise and physiological E/I balance.

## 2. Architecture & Invariants

- **7-area spiking realization:** conductance-based LIF neurons arranged across the 7 `fixation-oglo` cortical modules with preserved laminar topology (`S/M/D` or `L2/3/L4/L5/L6`), local Tsodyks–Markram `STD` (`tau_rec ~ 0.65 s`), `STF`, `NMDA`, contextual PE, and subcritical gating.
- **No oracle privileges:** `use_is_stim_flag = False`; continuous non-reset inter-trial dynamics matching `SPEC_FIXATION_AUTOMATA_V2.md`.
- **Causal repairs preserved:** `OGLO-5` first-beat tempo initialization (no cold-prior slow-tempo bias) and `OGLO-6` causal post-onset omission kernel (`phi in [0.04, 0.48]`).
- **Rate-to-spiking transfer mapping:** record the explicit mapping from reduced-rate gains and time constants to spiking conductances (`g_syn`, `tau_syn`, background Poisson drive) with zero post-hoc per-task retuning.

## 3. Evaluation Battery (Synthetic / Published Criteria Only)

1. **Multi-task parity check:** single frozen spiking parameter vector evaluated on `GLO_7area`, `FourGLO`, `DMS` (clean and distractor across neuromodulatory/gain sweep), and `OGLO_7area` (tempo tracking + delay/identity omission proxies).
2. **Graded `DMS` psychometric test:** quantify slope, peak, and bootstrap/seed uncertainty across the gain sweep; verify absence of a degenerate step function (`0.000 -> 1.000 -> 0.000`).
3. **Physiological admissibility:** finite firing rates within physiological cortical bands, asynchronous irregular `CV_ISI`, bounded synaptic conductances, zero NaN/runaway saturation.
4. **Constant-gain null decomposition (`LANSA` `T8B`):** decompose spiking task contrasts into broadband gain vs. within-unit compositional change.

## 4. Disjoint Seed Registry, Negative Controls & Falsifiers

- **Retired/locked seeds (FORBIDDEN to reuse, per `SPEC_FIXATION_AUTOMATA_V2.md:5`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Reserved fresh disjoint seeds (owner-gated before execution):** `OGLO_SPK_CONF_SEEDS_8 = [12427..12434]` (verified zero hits across `docs/subprojects/`, `docs/*.md`, `jomission/`, `scripts/`, `manifests/`).
- **Mandatory negative controls:**
  - `C0_NoSTD`: freeze dynamic `STD` at matched mean conductance (verifies local oddball reliance on dynamic depression).
  - `C1_NoNMDA_STF`: remove slow `NMDA`/`STF` maintenance (verifies working-memory `DMS` dependence).
  - `C2_RateSurrogate`: matched reduced-rate `fixation-oglo` comparator on identical stimulus streams (quantifies the rate-to-spiking gap directly).
- **Falsifiers:**
  - If spiking `DMS` retains a binary `0/1` step with zero intermediate accuracy across the gain sweep, fail the graded-psychometric criterion.
  - If multi-task parity collapses on any of the four tasks without per-task retuning, report partial transfer and halt claims of unified spiking parity.
  - If firing rates fail physiological admissibility or `CV_ISI` collapses into synchronous bursting, fail the substrate gate before interpreting task readouts.

## 5. Visualization & Verification Contract

Required before declaring any executed lineage complete (`manifests/visualization_contract.json`):
- `V0`: schematic of the 7-area spiking topology and rate-to-spiking mapping.
- `V1`: initial 1 s population raster prior to task tuning.
- `V2`: final multi-task rasters (`GLO`, `FourGLO`, `DMS`, `OGLO`).
- `V3`: atlas comparing spiking vs. reduced-rate `DMS` psychometric curves and `T8B` gain shares across all 8 confirmatory seeds.
