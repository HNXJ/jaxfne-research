# Two-Variable Joint-Amplification Law (`glo-joint-amp-2d`): Specification v0.1

Status: specification (documentation only; no simulation executed). Public, firewall-clean. Date: 2026-12-26.
Builds on frozen `works/fixation-glo/` (`2f8b1ac9`) and zero-simulation decomposition `docs/programme/NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md`.

Each statement is tagged: ESTABLISHED (in this repo, with path), PROPOSED (hypothesis/design), OPEN (requires owner ruling or run).

## 1. Scientific Problem

ESTABLISHED (`NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md`):
- In `fixation-glo` Block 10 (`PRED_CONF_SEEDS_8`, retired), the observed supralinear `Joint` burst is `PFC GO = +7.367 Hz` versus `+4.543 Hz` additive prediction (`+2.824 Hz` interaction).
- Zero-simulation decomposition shows **78.7%** (`+2.223 Hz`) of that interaction originates from a true `Delta P4` burst (`PFC_tgt Delta P4 = +40.295 Hz`, headroom risk `> 30 Hz`) and 21.3% from `Delta P3` (`-0.601 Hz`).
- Every tested 1D scalar curve in `cos(h_pen, h_fin)` fails out-of-sample (OOS) on `Joint` (best 1D `M4_Power_d`: `OOS RMSE = 1.427 Hz`, error `+1.98 Hz`), and the 3-equation minimal model gives `cos34 R^2 = -0.549` because it omits `gate_sc` (~0.70 duty cycle).

PROPOSED objective: derive and prospectively test the minimal **2-variable coupled law** over `(x_std_throughput, h_fin_separation)` modulated by `gate_sc` duty cycle that predicts `Joint` and intermediate SOA/repetition conditions out of sample.

## 2. Candidate Model Families & Baselines

PROPOSED (fit on training conditions, evaluated OOS on held-out `Joint` and intermediate `(SOA, rep)` grid):
1. **Additive null (`B0_Additive`):** linear sum of single-axis effects.
2. **Best 1D baseline (`B1_M4_Power_d`):** prior best scalar function of `cos(h_pen, h_fin)` (`OOS RMSE = 1.427 Hz` historical reference).
3. **2D bilinear coupling (`M1_2D_Bilinear`):** `Delta_GO = f(x_std, cos_h, x_std * (1 - cos_h))` with explicit `gate_sc` multiplier.
4. **2D saturating/headroom model (`M2_2D_Headroom`):** adds explicit soft saturation on `PFC_tgt Delta P4` so high-drive amplification cannot diverge unphysiologically.

## 3. Disjoint Seed Registry & Controls

- **Retired/locked seeds (FORBIDDEN to reuse, per `SPEC_FIXATION_AUTOMATA_V2.md`):** `1377`, `2018..2042`, `2050..2057`, `3018..3034` (incl. `OGLO_CONF_SEEDS_8 = [3027..3034]`), `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`, `8027..8034`.
- **Proposed fresh disjoint confirmatory seeds:** `JOINT2D_CONF_SEEDS_8 = [12127..12134]` (verified zero hits across `docs/`, `jomission/`, `scripts/`, `manifests/`).
- **Negative control:** freeze dynamic `x_std` (conductance-matched static availability) — the 2D coupling term must vanish and leave only the 1D `cos_h` residual.
- **Null/shuffle control:** permute `(x_std, cos_h)` pairings across conditions before fitting; OOS `R^2` must collapse.

## 4. Acceptance Criteria & Falsifiers

PROPOSED:
- **PASS:** `M1_2D_Bilinear` or `M2_2D_Headroom` reduces held-out `Joint` OOS RMSE by `>= 50%` relative to `B1_M4_Power_d` (`<= 0.71 Hz`), beats `B0_Additive` (`p_Holm < 0.05` across paired seeds), and recovers `gate_sc` within `+-0.10` of measured spiking duty cycle.
- **FALSIFIER:** if neither 2D family beats `B1_M4_Power_d` OOS on `JOINT2D_CONF_SEEDS_8`, reject the 2-variable `(x_std, cos_h)` sufficiency hypothesis and escalate to full circuit-state replay (`V4`–`PFC` trajectory variables).

## 5. Visualization & Verification Contract

- Mandatory `V0–V3` contract (`manifests/visualization_contract.json`) for any new simulated lineage: `V0` schematic of 2D coupling & headroom, `V1` initial 1 s raster (before tuning), `V2` final raster on `Joint` peak, `V3` atlas comparing 1D vs. 2D residual surfaces.
- Pure zero-simulation analytical fits may declare an analytical-derivation exemption naming the frozen source arrays.
- Gate checks: `JAX_PLATFORMS=cpu` exact determinism check, SHA-256 manifest of inputs/outputs, and independent non-writer review before merging to `dev`.

## 6. Open Items

- OPEN: owner approval of `JOINT2D_CONF_SEEDS_8 = [12127..12134]` and `M2_2D_Headroom` saturation form before running simulations.
