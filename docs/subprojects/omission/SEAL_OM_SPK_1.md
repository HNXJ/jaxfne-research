# Seal: OM-SPK-1, spiking omission circuit, pilot (OPEN-86), 2026-12-25

Authority: HN's rulings of 2026-12-24 and 2026-12-25, recorded in [`OMISSION_SETTINGS_AMENDMENT_2026-12-25.md`](OMISSION_SETTINGS_AMENDMENT_2026-12-25.md). HN approved the work through the pilot: **one session, seed 8018, on vlix**. The eight-seed development run is **not** approved. The pilot starts only after an outside reviewer accepts this file at a named commit.

## 1. Question and claim

Question for the lineage: after learning `AAAA` and `AAAB` in separate blocks with one set of weights, does a spiking circuit answer the same omitted trial `AAAO` differently in the two contexts?

Claim the pilot is to support: **the circuit is stable, learns the push, and fits on the GPU in a known time, so an eight-seed run can be proposed.** The pilot supports no claim about prediction or omission responses. One seed gives no test.

## 2. What was known when this was written

- Intact trials only, build seed 0: firing rates and the learning curve over 40 trials. The operating point (`g_pve`, `enc_bias`, `enc_gain`) was set on these to give E 1–20 Hz and PV 10–50 Hz in every arm. The first values gave E 13–33 Hz and PV 40–71 Hz.
- Omitted trials: only the untrained circuit (weights zero), in unit tests of the plant. **No omission response of a trained spiking circuit has been seen.**
- Rate level: the smoke case of the amendment, and `results/omission_theory/omission_felt_force_rate_check_2026-12-25.json`. In the push-only arm the circuit feels the push 50 ms after it starts, which works as a late cue. At rate level the context difference is then `d_A` 0.18 and `d_B` 0.14, with the memory times scaled to the new grid, and 0.10 and 0.08 without scaling. These values led to the scaled times.

## 3. Model

Code: `jomission/omission/spiking_v1.py`; every constant is in `SpikingConfig`. Construction figure: `results/viz/OM-SPK-1/jaxfne_network_hspice.png`. First raster, before the operating point was set: `raster_initial_1000ms.png`; after: `raster_calibrated_1000ms.png` (same folder).

- **Input:** 4 groups of 100 Poisson afferents: felt force A and B, cue A and B, 50 ms late.
- **Slow memory:** the bank of 2026-12-10 with times 1.37, 2.75 and 4.30 s, driven by all events, and a 12 s trace of B events that carries the context. These are synaptic states, not spiking cells. They run on through the interval between trials.
- **Circuit:** 400 E and 100 PV leaky integrate-and-fire cells with random fixed connections. Each E cell receives a random mix of the slow states and the cue.
- **Readout:** one linear map from E spikes to the predicted force, shared by both contexts. It learns by a normalised delta rule from the felt error, 50 ms late, and is frozen after training.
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

Per arm: 8 training blocks (weights learn), 4 test blocks, then 1 random control block (weights frozen); 520 trials, 3,444 s of simulated time at 1 ms steps. Seed 8018 sets the schedule, the wiring and the noise. The four arms share all three.

| Arm | Cue | Push | Slow memory |
|---|---|---|---|
| `cue_and_force` (HN's design) | yes | yes | yes |
| `force_only` (the comparison HN was told of) | no | yes | yes |
| `cue_only` | yes | no | yes |
| `cue_and_force_no_memory` | yes | yes | no |

## 5. Measures

`E_A` and `E_B` are the motor impulses against A and B during slot 4 of an omitted trial (specification section 3). They include the feedback left from slots 1–3, which is the same in both contexts and drops out of the differences. `M` is their mean per test context (12 omitted trials each).

- `d_A = M_AA − M_BA`, `d_B = M_BB − M_AB`. Expected sign if the circuit predicts from context: both positive.
- Also reported: `M`, its spread over trials, the control block with its context state, rates, share of slot 4 with the command at its limit, error on intact trials per block, run time and GPU memory.

## 6. Stop rules

Checked by `stop_rules` in the code, per arm, on the test blocks unless stated.

| Rule | Met when |
|---|---|
| S1 | any value is not finite |
| S2 | any trial has a mean rate outside 0.5–30 Hz (E) or 5–80 Hz (PV) |
| S3 | the command is at its limit for more than 5% of slot 4 |
| S4 | in the arm without memory, `d_A` or `d_B` exceeds 3 standard errors, which would mean that context leaks in |
| S5 | in an arm with memory and push, the squared error on intact trials in the last training block is at least half of the push |
| S6 | the readout weights change after training |
| S7 | the job is killed or passes 90 minutes |

S4 tests two normal-like values at 3 standard errors, so it fires by chance in roughly 1% of sessions. If it fires, the leak is looked for before anything else.

## 7. Verdict sentences, written before the run

- **No rule met:** "The pilot session of OM-SPK-1 (seed 8018) finished without meeting a stop rule, in T minutes with G GB of GPU memory. An eight-seed run can be proposed to HN. The pilot is not evidence for or against prediction."
- **Any rule met:** "The pilot session of OM-SPK-1 (seed 8018) met stop rule Sx in arm Y. No eight-seed run is proposed for this lineage. A changed model is a new lineage."
- **Context differences, in either case:** "In this one session `d_A` was a and `d_B` was b (arm by arm); with one seed this is a description, not a test." This sentence is used unchanged if the differences are zero or negative, and then adds: "The expected context difference was not seen."

Nothing is adjusted after the pilot within this lineage. The session runs once; the runner refuses to overwrite its result.

## 8. Comparisons sealed for a later eight-seed run

Not approved, and written here so that the pilot cannot shape them. Seeds 8018–8025. Four primary comparisons: `d_A` and `d_B`, in `cue_and_force` and in `force_only`. Each is an exact two-sided sign-flip test over the 8 seed values, Holm-corrected over the four; the smallest corrected p is 0.031. The report gives the mean, a 95% interval and all seed values.

- In `cue_and_force`, no context difference is what good use of the cue produces. A null there is reported with its interval and says nothing about memory.
- In `force_only`, a null means that no context difference was detected in this circuit with 8 seeds; it does not show that there is none. The felt push acts as a late cue and shrinks the difference.
- Seed 8018 will already be known from the pilot. The report must say so and give the result of the other seven seeds beside it (their smallest corrected p is 0.063). If anything in the model or session changes, the pilot seed cannot be reused as a development seed.

## 9. Execution

- Host: vlix GPU, through its resource board; one job. Environment `~/.venvs/jomission0519gpu` (JaxFNE 0.5.19), nothing installed into it. `PYTHONPATH` is the clone's root.
- Command: `python -u scripts/run_omission_spk1.py pilot <reviewed commit>`.
- The runner sets `jax_default_matmul_precision` to `highest`. It prints the import path, the JaxFNE version and the backend. It stops if the import is from another checkout, the version is not 0.5.19, the backend is not a GPU, or the sealed files differ from the reviewed commit.
- Output: `results/omission_theory/om_spk1_pilot_seed8018.json` and `results/viz/OM-SPK-1/raster_final.png`.
- A GPU run is a new realization of the model, not a bit-exact copy of a CPU run.
- No empirical omission data are read. Nothing from this lineage appears on public pages.
