# Laminar V1 Routing and Disinhibition (`laminar-v1-disinhib`): Specification v0.1

Status: specification (documentation only; no simulation executed). Public, firewall-clean. Date: 2026-12-26.
Builds on frozen `works/fixation-glo/` (`2f8b1ac9`), `dashboards/jaxfne_fixation_boat/LAYER_MODEL_INVENTORY.md`, and `works/integrated/` (Contest 4F: long-range `E->PV` feedforward inhibition).

Each statement is tagged: ESTABLISHED (in this repo, with path), PROPOSED (hypothesis/design), OPEN (requires owner ruling or run).

## 1. Scientific Problem

Three concrete deficiencies limit current laminar spiking circuits:
1. ESTABLISHED (`works/fixation-glo/paper/main.tex`): Proposition `P3` (`V1 S-M`) **FAILED** (`-0.147 Hz`, `p_sf = 0.7422`), and top-down feedback gain is weak (`<= 0.124 Hz`).
2. ESTABLISHED (`dashboards/jaxfne_fixation_boat/LAYER_MODEL_INVENTORY.md`): structural conflicts remain unresolved between `L5` vs. `L6` motor readout (L6 currently unreachable), all-area vs. `L4` area-1 canonical sensory input, and missing adaptive threshold `theta` / HDP gains.
3. ESTABLISHED (`works/integrated/`): Contest 4F targets long-range `E->PV` feedforward inhibition without yet integrating `VIP->SST` disinhibition across laminar compartments.

PROPOSED objective: test, in conductance-matched ablations, whether canonical `L4->L2/3->L5->L6` routing combined with long-range `E->PV` feedforward inhibition and `VIP->SST` disinhibition resolves `P3` and elevates top-down feedback gain without breaking `V1` selectivity or stability.

## 2. Circuit Variants & Conductance-Matched Ablations

PROPOSED (`2x2x2` minimal structural matrix, identical total parameter/synaptic budgets where compared):
- **`A0_Baseline`:** current `S/M/D` laminar topology (reproduces `P3` fail and weak feedback baseline).
- **`A1_CanonicalL4L6`:** strict `L4` area-1 sensory entry, `L4->L2/3->L5->L6` relay, and explicit `L5`/`L6` feedback/readout comparison.
- **`A2_LongRangeEPV`:** adds long-range `E->PV` feedforward inhibition calibrated from `integrated` Contest 4F.
- **`A3_VIPDisinhib`:** adds `VIP->SST` disinhibitory motif targeting superficial pyramidal cells (`L2/3`) under top-down feedback drive.
- **`A4_Full`:** combines `A1 + A2 + A3`.

## 3. Disjoint Seed Registry, Controls & Constant-Gain Null

- **Retired/locked seeds (FORBIDDEN to reuse, per `SPEC_FIXATION_AUTOMATA_V2.md`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Proposed fresh disjoint seeds:** `LAMV1_CONF_SEEDS_8 = [12227..12234]` (verified zero hits across `docs/`, `jomission/`, `scripts/`, `manifests/`).
- **Mandatory guardrails:**
  - `V1 GO <= 2%` false-alarm guard (early sensory layer must not falsely generate global oddball selectivity).
  - `LANSA` `T8B` **per-unit constant-gain null decomposition** (`docs/laminar_motif/SEAL_T8B.md`): verify any apparent laminar or spectral improvement reflects genuine within-unit composition change rather than broadband amplitude scaling.
  - Conductance-matched static-vs.-dynamic ablation at each added motif (`VIP->SST` off vs. clamped conductance; `E->PV` off vs. clamped conductance).
  - Numerical stability: exact exponential decay or verified fine-step convergence check under `JAX_PLATFORMS=cpu` (`float64` precision check on Jacobian/gain diagnostics).

## 4. Acceptance Criteria & Falsifiers

PROPOSED:
- **PASS:** `A4_Full` (or a simpler sub-variant) flips `P3` (`V1 S-M > 0`, paired `p_Holm < 0.05` over `LAMV1_CONF_SEEDS_8`), increases top-down feedback gain above the `0.124 Hz` baseline (`p_Holm < 0.05`), preserves `V1 GO <= 2%`, and passes the `T8B` gain-null decomposition.
- **FALSIFIER:** if `P3` remains `<= 0` or feedback gain stays `<= 0.124 Hz` across `A1–A4` while maintaining `V1 GO <= 2%`, conclude that laminar wiring alone is insufficient and test explicit dendritic/NMDA nonlinearity or slow neuromodulatory gating next.

## 5. Visualization & Verification Contract

- Mandatory `V0–V3` contract (`manifests/visualization_contract.json`): `V0` laminar wiring schematic (`L4->L2/3->L5->L6`, `E->PV`, `VIP->SST`), `V1` initial 1 s laminar raster before tuning, `V2` final laminar raster under feedforward and feedback pulses, `V3` layer-by-motif atlas with `T8B` gain-share panel.
- Independent non-writer review and clean `project_check.py` receipt required before integrating results to `dev`.

## 6. Open Items

- OPEN: owner ruling resolving `L5` vs. `L6` motor readout and `encoder` form (`tanh(d)` vs. `g*e/(e+d0)`) in `LAYER_MODEL_INVENTORY.md`.
- OPEN: owner approval of `LAMV1_CONF_SEEDS_8 = [12227..12234]`.
