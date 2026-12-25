# Seal: OM-SPK-1, spiking omission circuit, pilot (OPEN-86), 2026-12-25

**Status: SEALED** by the commit that adds this line. The pilot starts only after the outside reviewer's ACCEPT of that commit.

Authority: HN's rulings of 2026-12-24 and 2026-12-25, recorded in [`OMISSION_SETTINGS_AMENDMENT_2026-12-25.md`](OMISSION_SETTINGS_AMENDMENT_2026-12-25.md). HN approved the work through the pilot: **one pilot seed on vlix**, to measure memory, run time and stability, with no scientific claim. This plan chose seed 8018. The eight-seed development run is **not** approved. The pilot starts only after an outside reviewer accepts this file at a named commit.

This is the second version. The first (`5e06afa1`) went to two reviewers, who asked for changes: the learning check S5 missed slot 4 and one context, nothing enforced a single run, a test could have started the pilot on a GPU, and section 2 was incomplete. The pilot had not been started.

## 1. Question and claim

Question for the lineage: after learning `AAAA` and `AAAB` in separate blocks with one set of weights, does a spiking circuit answer the same omitted trial `AAAO` differently in the two contexts?

Claim the pilot is to support: **the circuit is stable, learns the push, and fits on the GPU in a known time, so an eight-seed run can be proposed.** "Learns the push" means a low error on intact trials; it checks that the model works and is not a scientific claim. It does not mean that the sequence is learned: a readout that only repeats the felt push 80 ms late already leaves an error of about 0.20 (the reviewer's calculation). The pilot supports no claim about prediction or omission responses. One seed gives no test.

## 2. What was known when this was written

- Intact trials only, build seed 0: firing rates and the learning curve over 40 trials (80 by one reviewer). The operating point (`g_pve`, `enc_bias`, `enc_gain`) was set on these to give E 1–20 Hz and PV 10–50 Hz in every arm. The first values gave E 13–33 Hz and PV 40–71 Hz.
- Run time: 45 s for 40 intact trials and four arms on the Mac CPU, compilation included (build seed 0). "About 10 minutes per session" was extrapolated from this. Measured since, on the same busy Mac: 937 and 949 s for 800 trials, so about 16 minutes for 840. On vlix the reviewer measured whole calls of 1, 2 and 6 trials (build seed 0, intact trials, precision `highest`, first version of the model): 21.9, 13.9 and 21.4 s on the GPU, 14.4, 16.8 and 31.1 s on two CPUs. That extrapolates to about 27 minutes (GPU) and 50 minutes (CPU) for 840 trials, from one run each and at most 6 trials, with no other GPU job on the card. Peak GPU memory was 0.14 GB. The pilot therefore runs on the GPU.
- Learning: two versions, full length (training blocks, then 4 frozen blocks), intact trials only. Values are the squared error over the squared push in the frozen blocks, larger of the two blocks, whole trial / slot 4.

  | Version | Build seed | Arm | `AAAA` | `AAAB` | S5 |
  |---|---|---|---|---|---|
  | 1: rate 5 per second, 8 training blocks | 0 | `cue_and_force` | 0.93 / 1.10 | 0.05 / 0.03 | **met** |
  | | | `force_only` | 2.12 / 4.11 | 0.11 / 0.06 | **met** |
  | 2: rate 0.1 per second, 16 training blocks (**sealed**) | 0 | `cue_and_force` | 0.11 / 0.15 | 0.09 / 0.11 | not met |
  | | | `force_only` | 0.18 / 0.38 | 0.14 / 0.24 | not met |
  | | 1 | `cue_and_force` | 0.08 / 0.10 | 0.09 / 0.13 | not met |
  | | | `force_only` | 0.18 / 0.40 | 0.15 / 0.24 | not met |

  Version 1 re-learned every block and overwrote the other context. The limit of 0.5, and at most three further versions, were fixed before its result was read. Version 2 was fixed before it ran, from a diagnosis on the same kind of trials: a shared least-squares readout reaches 0.02–0.15, so the features can hold both contexts; and the averaged learning rule was computed for rates 0.02–5 per second and 8, 16 or 32 blocks. Seed 1 was run once, as a check, with nothing changed after it.
- Omitted trials: the untrained circuit (weights zero), in unit tests of the plant; the leak test below; and one probe by the reviewer with fixed random weights, no learning, build seed 0. The weights were drawn once (normal, SD 0.02, chosen freely) and used in all arms. One `AAAO` followed four intact `AAAA` or four intact `AAAB` trials, with the same noise. `E_A` and `E_B` after `AAAA` minus after `AAAB`: `cue_and_force` −0.232, −0.168; `force_only` −0.161, −0.081; `cue_only` −0.220, −0.110; without memory −0.008, +0.004. **No omission response of a trained spiking circuit has been seen.**
- Leak test, build seed 0, the same random weights, no learning, 20 noise draws. The same `AAAO` followed one intact `AAAA` or `AAAB` trial, and parts of the state were set equal at its start. Mean difference `E_A`, `E_B` with 95% interval:

  | State left as its history made it | Without memory | `force_only` |
  |---|---|---|
  | none | exactly 0 | exactly 0 |
  | cells (voltages, synapses, spike traces) | −0.001 ± 0.008, +0.003 ± 0.008 | +0.004 ± 0.007, −0.004 ± 0.009 |
  | delay lines | exactly 0 | exactly 0 |
  | boat | below 0.0001 | +0.0002, −0.0001 |
  | slow memory | exactly 0 | −0.067 ± 0.011, −0.028 ± 0.009 |
  | all | −0.001 ± 0.008, +0.003 ± 0.008 | −0.068 ± 0.008, −0.025 ± 0.010 |

  The zeros are exact at full precision (three draws checked). So no path other than the slow memory carries context in the code. Without memory, spike timing left over from the last trial makes single trials differ by up to 0.04, and this averages out. The margin for the mean, a 95% interval inside ±0.02, was set after the reviewer's probe above had been seen and before any paired result.
- The reviewer's paired leak test, vlix GPU, first version of the model, same seed and weights, no learning: 20 repeats of [intact trial, `AAAO`] per history, paired by noise. Mean difference with 95% interval, `E_A` and `E_B`: without memory +0.002 (−0.007 to +0.012) and −0.001 (−0.007 to +0.005), **inside the margin**; `force_only`, the positive control, −0.110 (−0.119 to −0.100) and −0.040 (−0.052 to −0.027). An exact repeat gave 0. Limits: one wiring, one random readout, and strict alternation of intact and omitted trials. Trained weights can scale noise and any leak differently.
- The scripts and outputs of these checks are in [`om_spk1_build_checks/`](om_spk1_build_checks/).
- Rate level: the smoke case of the amendment, and `results/omission_theory/omission_felt_force_rate_check_2026-12-25.json`. In the push-only arm the circuit feels the push 50 ms after it starts, which works as a late cue. At rate level the context difference is then `d_A` 0.18 and `d_B` 0.14, with the memory times scaled to the new grid, and 0.10 and 0.08 without scaling. With 100 ms instead of 50 ms they are 0.22 and 0.16, and 0.15 and 0.10 without scaling. These values led to the scaled times. **The check used the trial schedule of seed 8018**, so one model choice was made on the pilot seed's own schedule, at rate level.

## 3. Model

Code: `jomission/omission/spiking_v1.py`; every constant is in `SpikingConfig`. Construction figure: `results/viz/OM-SPK-1/jaxfne_network_hspice.png`. First raster, before the operating point was set: `raster_initial_1000ms.png`; after: `raster_calibrated_1000ms.png` (same folder).

- **Input:** 4 groups of 100 Poisson afferents: felt force A and B, cue A and B, 50 ms late.
- **Slow memory:** the bank of 2026-12-10 with times 1.37, 2.75 and 4.30 s, driven by all events, and a 12 s trace of B events that carries the context. These are synaptic states, not spiking cells. Nothing is reset between trials, so the bank also carries a trace of the previous trial's fourth slot.
- **Circuit:** 400 E and 100 PV leaky integrate-and-fire cells with random fixed connections. Each E cell receives a random mix of the slow states and the cue.
- **Readout:** one linear map from E spikes to the predicted force, shared by both contexts. It learns by a normalised delta rule (rate 0.1 per second) from the felt error, 50 ms late, and is frozen after training.
- **Boat:** specification section 1. Command = feedback (`kp` 4, `kd` 3, computed directly, not by spikes) minus the predicted force, limited to 6 per component.
- The circuit receives no context label, slot number or omission flag.

Not in the model: layers, SST and VIP cells, several areas, and spiking feedback control. A result here is about this circuit only.

## 4. Session

Settings ruled by HN are in the amendment, section 1. My choices, which were not put to HN:

| Choice | Value | Reason |
|---|---|---|
| Push impulse | 2.5 | exact cancellation peaks at 5.23, inside the limit of 6; 3.0 would need 6.28 |
| Interval between trials | 2 s | value of `FixationBoatConfig` |
| Block order | alternating; even seeds start with `AAAA` | equal shares; the first context is balanced over seeds |
| Omitted slot | 4 | the contexts share `AAA`, so only slot 4 tests context |
| Spacing | omissions never adjacent | each omission follows an intact trial |
| Pilot seed | 8018 | first of the eight development seeds |
| Session length | 840 trials per arm: 16 training, 4 test and 1 control block | section 2: 8 fast-learning blocks lost one context |
| Learning rate | 0.1 per second | section 2 |

Per arm: 16 training blocks (weights learn), 4 test blocks, then 1 random control block (weights frozen); 840 trials, 5,564 s of simulated time at 1 ms steps. Seed 8018 sets the schedule, the wiring and the noise. The four arms share all three.

| Arm | Cue | Push | Slow memory |
|---|---|---|---|
| `cue_and_force` (HN's design) | yes | yes | yes |
| `force_only` (the comparison HN was told of) | no | yes | yes |
| `cue_only` | yes | no | yes |
| `cue_and_force_no_memory` | yes | yes | no |

In `cue_only` there is no push, so the error and the weights stay at zero and `d_A` and `d_B` are zero by construction. The arm shows only that the cue alone drives no command; it is not a null result.

## 5. Measures

`E_A` and `E_B` are the motor impulses against A and B during slot 4 of an omitted trial (specification section 3). They include the feedback left from slots 1–3. That part drops out of the differences only as far as the predictions in slots 1–3 are equal in both contexts, which the check of section 2 shows to be only roughly true. The part that comes from the prediction alone is therefore saved as well (below). `M` is their mean per test context (12 omitted trials each).

- `d_A = M_AA − M_BA`, `d_B = M_BB − M_AB`. Expected sign if the circuit predicts from context: both positive. **Evidence for a context-specific prediction needs `d_A` and `d_B` both positive across seeds. One of them alone, or their size, is not evidence:** the memory changes the activity, so any readout, even a random one, turns it into some difference (section 2). If one context only raises the overall activity, both impulses move the same way and `d_A` and `d_B` take opposite signs.
- Beside them, and not in their place: the same two differences for the predicted force alone, integrated over slot 4 along A and B. They leave out the feedback. The gap between them and `d_A`, `d_B` contains two parts: the feedback left from slots 1–3, and the reaction within slot 4, where the predicted push moves the boat and the feedback pushes back. `d_A` and `d_B` will therefore usually be the smaller ones in size, even with identical slots 1–3.
- Also reported: the highest population rate in any 50 ms, `M`, its spread over trials, the control block with its context state, rates, share of slot 4 with the command at its limit, error on intact trials per block, run time and GPU memory.

## 6. Stop rules

S1–S6 are checked by `stop_rules` in the model code, per arm, on the frozen test blocks; S7 by the runner and the resource board.

| Rule | Met when |
|---|---|
| S1 | any value is not finite |
| S2 | any trial has a mean rate outside 0.5–30 Hz (E) or 5–80 Hz (PV) |
| S3 | the command is at its limit for more than 5% of slot 4 |
| S4 | in the arm without memory, `d_A` or `d_B` exceeds 3 standard errors, which would mean that context leaks in |
| S5 | in an arm with memory and push, the squared error on intact trials is at least half of the squared push, in either context, over the whole trial or inside slot 4 |
| S6 | the readout weights change after training |
| S7 | the session is killed, crashes, or passes 90 minutes from its start record |

S4 tests two normal-like values at 3 standard errors, so it fires by chance in roughly 1% of sessions. With the trial-to-trial SD of the leak test (0.026 and 0.021) and 12 trials per context, it can fire only for differences above about 0.03. S4 not met is therefore no proof that there is no leak. If it fires, the leak is looked for before anything else, in the code and with build seed 0.

**One run.** The runner first runs two intact trials with build seed 0, so that memory and compile faults appear before the session. It then writes a start record and begins. It refuses to begin if a start record or a result exists. A second start record lies outside every clone, in `~/.local/share/jomission/` on the host, so another clone cannot run the session again. The preflight shows that the model compiles and fits; the session itself compiles again. A failure before the start record may be repeated; any failure after it is S7 and is not repeated without HN's word.

## 7. Verdict sentences, written before the run

- **No rule met:** "The pilot session of OM-SPK-1 (seed 8018) finished without meeting a stop rule, in T minutes with G GB of GPU memory. An eight-seed run can be proposed to HN. The pilot is not evidence for or against prediction."
- **S4 alone met, and no leak found:** "The pilot session of OM-SPK-1 (seed 8018) met stop rule S4: the arm without memory differed between contexts by more than 3 standard errors. No leak was found; the rule fires by chance in about 1% of sessions. HN decides whether the lineage goes on."
- **Any other rule met, or S4 with a leak found:** "The pilot session of OM-SPK-1 (seed 8018) met stop rule Sx in arm Y. No eight-seed run is proposed for this lineage. A changed model is a new lineage."
- **Context differences, in either case:** "In this one session `d_A` was a and `d_B` was b (arm by arm); with one seed this is a description, not a test." This sentence is used unchanged if the differences are zero or negative, and then adds: "The expected context difference was not seen."

`d_A` and `d_B` of the pilot are shown to HN but are no ground for or against the eight-seed run; that proposal rests on the stop rules alone.

Nothing is adjusted after the pilot within this lineage. The session runs once; the runner refuses to overwrite its result.

## 8. Comparisons sealed for a later eight-seed run

Not approved, and written here so that the pilot cannot shape them. Seeds 8018–8025. Four primary comparisons: `d_A` and `d_B`, in `cue_and_force` and in `force_only`. Each is an exact two-sided sign-flip test over the 8 seed values, Holm-corrected over the four; the smallest corrected p is 0.031. The report gives the mean, a 95% interval and all seed values. A claim of context-specific prediction in an arm needs both `d_A` and `d_B` of that arm to pass with positive sign.

- In `cue_and_force`, no context difference is what good use of the cue produces. A null there is reported with its interval and says nothing about memory.
- In `force_only`, a null means that no context difference was detected in this circuit with 8 seeds; it does not show that there is none. The felt push acts as a late cue and shrinks the difference.
- Seed 8018 will already be known from the pilot, and its schedule was used in the rate-level check of section 2. The report must say so and give the result of the other seven seeds beside it (their smallest corrected p is 0.063). If anything in the model or session changes, the pilot seed cannot be reused as a development seed.
- A context difference on `AAAO` can come only from the slow memory. The test covers a random readout, whose sign varies from seed to seed. It does not cover a systematic effect of that memory which is not a prediction; proposal 1 below is meant for that.

**Proposed, not approved, not run.** Each would add to HN's design and needs HN's word:

1. A control with the memory present and the contexts mixed during learning. A learned prediction loses its context difference there; another effect of the trace does not.
2. A cue of graded reliability, which would trace the range between push-only and a perfect cue.
3. The same circuit on the same trials before learning, as a baseline, so that the change by learning can be measured.

## 9. Execution

- Host: vlix GPU, through its resource board, with the board's load noted beside the run time; one job. Two limits: S7 allows 90 minutes from the start record; the board kills the job 100 minutes after launch (`--max-s 6000`, `--vram-gb 2`), which leaves 10 minutes for the preflight. Environment `~/.venvs/jomission0519gpu` (JaxFNE 0.5.19), nothing installed into it. `PYTHONPATH` is the clone's root.
- Command: `OM_SPK1_GO=<reviewed commit> python -u scripts/run_omission_spk1.py pilot <reviewed commit>`. Without the variable the runner refuses. No test can reach the session: the circuit is stubbed in every test of the runner.
- The runner sets `jax_default_matmul_precision` to `highest`. It prints the import path, the JaxFNE version and the backend. It stops if the import is from another checkout, the version is not 0.5.19, the backend is not a GPU, or anything in `jomission/`, the runner or this file differs from the reviewed commit.
- Output: `results/omission_theory/om_spk1_pilot_seed8018.json`, its `_start.json` (here and in the host folder), and `results/viz/OM-SPK-1/raster_final.png`.
- A GPU run is a new realization of the model, not a bit-exact copy of a CPU run.
- No empirical omission data are read. Nothing from this lineage appears on public pages.
