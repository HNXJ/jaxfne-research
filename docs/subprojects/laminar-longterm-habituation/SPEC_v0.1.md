# Multi-Area Laminar Continuous Long-Timescale Adaptation, Habituation, and Activity Analysis (`laminar-longterm-habituation`): Specification v0.1

Status: specification (documentation only; no simulation executed). Public, firewall-clean. Date: 2026-12-26.
Coupled directly to co-primary goals `fixation-glo` (frozen `2f8b1ac9`) and `fixation-oglo` (R1–R6, `f61c5029`, `SPEC_FIXATION_OGLO_7AREA_STAGE6B_V1.md`).

Each statement is tagged: ESTABLISHED (in this repo, with path), PROPOSED (hypothesis/design), OPEN (requires owner ruling or run).

## 1. Scientific Problem

Most circuit evaluations run short isolated trials (`~2–5 s`), missing the slow non-reset dynamics that govern real recording blocks and sessions (`10^1–10^3 s`):
- ESTABLISHED (`fixation-glo`, `fixation-oglo` R1–R6): `STD` (`tau_rec ~ 0.65 s`), two-stage contextual cascades (`tau_1 ~ 1.2–1.8 s`), `OGLO-5` first-beat tempo initialization, and `OGLO-6` causal omission kernels operate **without trial resets or oracle flags** across short blocks.
- GAP: no unified protocol tests whether multi-area laminar circuits (**3-area spiking `V1->V4->PFC` and 7-area laminar `OGLO`**) remain stable, avoid drift or runaway bursting, and express dissociable adaptation, habituation, and predictive-plasticity signatures over **continuous session-comparable durations (`200–900 s`, `50–200` consecutive rhythmic trials)**.

PROPOSED objective: build and execute a continuous non-reset multi-trial block/session benchmark with explicit nested timescales and a session-comparable analysis battery (purely synthetic, zero empirical data access).

## 2. Continuous Multi-Timescale Laminar Architecture

- **Continuous timeline:** `50–200` consecutive `~4.624 s` rhythmic trials (`231–925 s` continuous simulated time; `531 ms` stimulus / `500 ms` delay / `1031 ms` cycle, zero state resets between trials, zero oracle flags `use_is_stim_flag = False`).
- **Block structure (synthetic):** alternating structured (`AAAB`/`BBBA`) and random (`RRRR`) blocks with occasional unannounced single-slot perturbations (`p2`, `p3`, `p4`), testing transitions both within and across blocks.
- **Explicit nested timescale stack:**
  1. **Fast synaptic depression (`STD`):** `tau_rec ~ 0.65 s` (within-trial / consecutive-event recovery).
  2. **Intermediate contextual / tempo cascade (`OGLO`):** `tau_1 ~ 1.2–1.8 s` (`tau_2 = 1.2 * tau_1`), plus `OGLO-5` first-beat tempo tracking.
  3. **Slow spike-frequency adaptation / block habituation (`SFA` / `hab`):** `tau_hab in [5, 60] s` (across-trial habituation within a block).
  4. **Slow predictive & homeostatic plasticity (`W_pred` + `HDP`):** `tau_plast in [10, 300] s` (block-to-block drift, recovery, and rate stabilization).

## 3. Session-Comparable Analysis Battery (Strictly Synthetic / Model-Defined)

Every metric is computed identically across the continuous stream (no oracle trial-start privilege):
1. **Early- vs. late-block habituation curves:** exponential decay time constants and asymptotes across areas (`V1` → `V4` → `PFC` / 7 areas) and layers (`S/M/D` or `L2/3/L4/L5/L6`).
2. **Structured vs. random block divergence over time:** time-resolved separation between regular (`AAAB`/`BBBA`) and random (`RRRR`) blocks as `W_pred` adapts across block transitions.
3. **Continuous slot-position vs. stimulus-count readout stability:** test whether elapsed slot phase (`p1..p4`) remains separable from raw cumulative stimulus count across early, mid, and late session thirds without drift.
4. **Post-perturbation recovery trajectories:** transient recovery amplitude and decay following single-slot perturbations versus matched intact sequences, stratified by `tau_hab` and block age.
5. **Constant-gain null decomposition (`LANSA` `T8B`):** decompose every habituation and block-transition effect into broadband gain vs. within-unit composition change.
6. **Long-horizon stationarity & drift guards:** finite rates, zero NaN/runaway saturation, bounded synaptic weights (`W_pred in [0, W_max]`), and stable inter-trial baseline CV across the full `200–900 s` stream.

## 4. Disjoint Seed Registry, Negative Controls & Falsifiers

- **Retired/locked seeds (FORBIDDEN to reuse, per `SPEC_FIXATION_AUTOMATA_V2.md`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Proposed fresh disjoint seeds:** `LT_HAB_CONF_SEEDS_8 = [12327..12334]` (verified zero hits across `docs/`, `jomission/`, `scripts/`, `manifests/`).
- **Mandatory negative controls:**
  - `C0_FastOnly`: freeze `tau_hab` and `W_pred` (`eta = 0`) — slow block-level habituation and block-transition plasticity must vanish while fast `STD` persists.
  - `C1_NoPlasticity`: keep `tau_hab` active, freeze `W_pred` — isolates passive block habituation from adaptive predictive plasticity.
  - `C2_RandomOnly`: continuous `RRRR` stream of matched length — separates pure elapsed-time drift from structure-dependent habituation.
- **Falsifiers:**
  - If firing rates drift monotonically out of the physiological band (`> 2x` initial baseline or collapse `< 0.2x`) over `200–900 s`, fail the stationarity gate (do not interpret habituation curves).
  - If `C0_FastOnly` shows the same early-vs.-late block slope as the full model, the slow timescale mechanisms are vacuous.
  - If `T8B` shows `> 90%` gain-share on a claimed structure-specific transition effect, report it as amplitude modulation, not compositional reorganization.

## 5. Visualization & Verification Contract

- Mandatory `V0–V3` contract (`manifests/visualization_contract.json`):
  - `V0`: schematic of the 4 nested timescale tiers (`0.65 s`, `1.2–1.8 s`, `5–60 s`, `10–300 s`) across areas/layers.
  - `V1`: initial 1 s laminar raster (before long-horizon tuning).
  - `V2`: final multi-block raster snapshots (early, mid, and late session thirds).
  - `V3`: continuous session atlas (rate trajectories, weight bounds, early-vs.-late habituation, structured-vs.-random divergence, `T8B` gain share).
- Compute budget: smoke a single `20-trial` (~92 s) run first via `suite_lock.py` before launching `LT_HAB_CONF_SEEDS_8` full-length sessions; check peak RAM/VRAM and `jax_default_matmul_precision="highest"` where drift matters.

## 6. Open Items

- OPEN: choose initial target duration (`50` vs. `100` vs. `200` trials per session) based on compute budget after 20-trial smoke.
- OPEN: owner approval of `LT_HAB_CONF_SEEDS_8 = [12327..12334]` and whether the first execution runs on the 7-area reduced-rate `fixation-oglo` model or the 3-area spiking `fixation-glo` model.
