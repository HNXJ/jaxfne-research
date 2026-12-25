# OM-SPK-1 pilot result, seed 8018 (OPEN-86), 2026-12-25

Plan: [`SEAL_OM_SPK_1.md`](SEAL_OM_SPK_1.md), sealed at `8928c7a6` and accepted there by an outside reviewer. The session ran once, on the vlix GPU. The first and last paragraphs of the verdict are the plan's sentences.

An outside reviewer recomputed the result from the file and accepted it, with corrections to this note that are included here.

## Verdict

The pilot session of OM-SPK-1 (seed 8018) finished without meeting a stop rule, in 31 minutes with 0.04 GB of GPU memory. An eight-seed run can be proposed to HN. The pilot is not evidence for or against prediction.

In this one session `d_A` was +0.138 and `d_B` was +0.057 (`cue_and_force`), +0.045 and +0.047 (`force_only`), 0 and 0 (`cue_only`), +0.010 and −0.017 (`cue_and_force_no_memory`); with one seed this is a description, not a test. The expected context difference was not seen in `cue_only` and in `d_B` of `cue_and_force_no_memory`; the design expects none in these two arms.

## Stop rules

| Rule | Limit | Observed on the test blocks |
|---|---|---|
| S1 finite | all | all finite |
| S2 rates | E 0.5–30 Hz, PV 5–80 Hz | E 1.8–14.7 Hz, PV 15.4–43.3 Hz over all arms |
| S3 command at its limit | 5% of slot 4 | at most 0.02% |
| S4 no memory | 3 standard errors | `d_A` 1.5, `d_B` 2.0 standard errors |
| S5 error on intact trials | 0.5 | `cue_and_force` at most 0.21, `force_only` at most 0.39 |
| S6 weights frozen | no change | no change in the weight norm |
| S7 | 90 minutes | 30.7 minutes |

S5 says nothing about a learned sequence: the arm without memory also stays below its limit (0.26 over the whole trial, 0.16 and 0.18 in slot 4).

The 0.04 GB is JAX's own peak count (35.5 MB). The outside reviewer measured 0.14 GB for the process before the pilot.

## Also reported

The plan's section 5 asks for these. "SD" is over the 12 omitted trials of a context.

| | `cue_and_force` | `force_only` | `cue_only` | no memory |
|---|---|---|---|---|
| Highest rate in any 50 ms of the test blocks, E / PV (Hz) | 16.5 / 47.8 | 11.5 / 38.8 | 22.2 / 57.2 | 4.5 / 23.6 |
| SD of `E_A`, `E_B` after `AAAA` | 0.028, 0.012 | 0.044, 0.028 | 0, 0 | 0.012, 0.020 |
| SD of `E_A`, `E_B` after `AAAB` | 0.021, 0.013 | 0.036, 0.025 | 0, 0 | 0.018, 0.022 |
| Control block, mean `E_A`, `E_B` (6 omissions) | −0.040, +0.144 | −0.053, +0.328 | 0, 0 | −0.096, −0.002 |
| Control block, context state, lowest to highest | 0.05–0.49 | 0.04–0.38 | 0.05–0.61 | 0 |
| Intact error, training blocks 1 and 2 | 0.45, 0.42 | 0.48, 0.46 | – | 0.36, 0.35 |
| Intact error, training blocks 15 and 16 | 0.08, 0.13 | 0.19, 0.23 | – | 0.27, 0.27 |
| Intact error, the 4 test blocks | 0.09, 0.12, 0.09, 0.12 | 0.22, 0.21, 0.22, 0.22 | – | 0.26, 0.27, 0.26, 0.26 |

Odd blocks are `AAAA`, even blocks `AAAB`. Every block and trial is in the result file.

## Omitted trials, described

Mean over 12 omitted trials per context. `E` is the motor impulse in slot 4, `P` the integral of the predicted force alone; both along A and B.

| Arm | Context | `E_A` | `E_B` | `P_A` | `P_B` |
|---|---|---|---|---|---|
| `cue_and_force` | `AAAA` | +0.040 | +0.109 | +0.256 | +0.516 |
| | `AAAB` | −0.098 | +0.166 | −0.107 | +0.702 |
| `force_only` | `AAAA` | −0.043 | +0.292 | +0.443 | +0.823 |
| | `AAAB` | −0.088 | +0.339 | −0.067 | +1.110 |
| `cue_and_force_no_memory` | `AAAA` | −0.080 | +0.014 | +0.042 | +0.022 |
| | `AAAB` | −0.090 | −0.003 | +0.011 | +0.025 |

- The signs and sizes of these differences are not evidence for prediction. This is one seed, and the memory alone makes the contexts differ, even with random weights (plan, sections 2 and 5).
- For the predicted force alone, `d_A` and `d_B` are +0.363 and +0.186 (`cue_and_force`) and +0.510 and +0.287 (`force_only`).
- **After `AAAA` the predicted force is larger along B than along A.** The prediction itself is therefore not the right one for `AAAA`. This holds in all 12 omitted trials, in `cue_and_force` and in `force_only`. On intact `AAAA` trials the prediction does point along A (1.79 against 0.46 with the cue, 1.24 against 0.86 without). The sealed measures `d_A` and `d_B` do not show this. A full push has an integral of 2.5, so all of these predictions are also small.

## Limits

- One seed. The standard errors above are over trials of one session and say nothing about other seeds.
- The machine was busy: load 53.7 at launch and 63.5 at the end (1-minute averages), GPU memory in use by others about 4 GB. The run time is for that state. These values are from the launch log on vlix, which is not in the repository.
- The stored per-trial arrays do not name their rows. The row order is `cue_and_force`, `force_only`, `cue_only`, `cue_and_force_no_memory`. The differences recomputed from them match the stored ones.
- Weights were not stored per trial, so the atlas has no weight panel.

## Proposal to HN

Approve or decline the eight-seed run (seeds 8018–8025, plan section 8). It would take about 4 hours on vlix at this speed; 3.6 hours if seed 8018 is not repeated. This proposal rests on the stop rules alone.

Two of the plan's extra controls (section 8) are worth a decision at the same time:

1. Contexts mixed during learning. It separates a learned prediction from any other effect of the memory.
2. A baseline before learning. **As written in the plan it is empty:** the weights start at zero, so the predicted force, `d_A` and `d_B` would be exactly zero, and `E` would hold only the feedback left from slots 1–3 (`E_A` +0.063, `E_B` 0, computed from the boat model alone). Random fixed weights would make it a real baseline.

Adding either one, or a measure of whether the prediction points the right way, would be a new sealed plan. Seed 8018 could then not count as a development seed.

## Files

| File | SHA-256 |
|---|---|
| `results/omission_theory/om_spk1_pilot_seed8018.json` | `462e06f398bb7fe5c62406bc4d0201919b6b88c64104716f0c26dc65ffd3c8c8` |
| `results/omission_theory/om_spk1_pilot_seed8018_start.json` | `fcbc2cf90497e430830316e6169ec52f87d6fb2b11867ddf692b5867e50854f5` |

| Figure | File |
|---|---|
| V0 construction | `results/viz/OM-SPK-1/jaxfne_network_hspice.png` |
| V1 first raster | `results/viz/OM-SPK-1/raster_initial_1000ms.png` |
| V2 final raster | `results/viz/OM-SPK-1/raster_final.png` |
| V3 atlas | `results/viz/OM-SPK-1/atlas.png` |
