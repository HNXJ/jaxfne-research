# Plan: OM-SPK-2, mixed-context control and prediction direction (OPEN-86), 2026-12-25

**Status: APPROVED BY HN.** HN asked for this plan on 2026-12-25 after the pilot of [`OM-SPK-1`](OM_SPK_1_PILOT_RESULT_2026-12-25.md) and approved the run the same day at commit `2c2b3611`. The first check ended without a result (section 9), and on 2026-12-26 HN approved repeating it on the Mac and running the seeds there if it passes. The run starts after an outside review accepts this file with that change.

## 1. Question

After learning `AAAA` and `AAAB` in separate blocks with one set of weights, does the circuit predict the missing push of `AAAO` from what it learned about the context?

The pilot left three gaps:

1. **The memory alone makes the contexts differ.** A difference is not yet a learned prediction. This plan adds a control that has the same memory but learns the contexts mixed.
2. **The prediction pointed the wrong way after `AAAA`.** The sealed measures could not show it. This plan tests the direction.
3. **The cause of the wrong direction was unknown.** Section 2 finds it: the circuit leans towards the context it learned last.

## 2. What was known when this was written

The pilot result (seed 8018) is known. In addition, a design check was done on the Mac with build seeds 0 and 1. **No omission seed was run, and no learning session.** The activity of the E cells does not depend on the readout, so the average effect of the learning rule can be computed from recorded activity of the untrained circuit. Scripts and outputs: [`om_spk2_design_checks/`](om_spk2_design_checks/).

The check saw predictions on omitted trials for the two build seeds. The numbers below are integrals of the predicted force over slot 4, along A and B; a full push has 2.5.

**The method reproduces the pilot.** Push only, constant rate 0.1 per second, 16 blocks, `AAAB` learned last:

| | after `AAAA` | after `AAAB` |
|---|---|---|
| Pilot, seed 8018 | 0.44, 0.82 | −0.07, 1.11 |
| Computed, build seed 0 | 0.45, 0.77 | −0.02, 0.96 |
| Computed, build seed 1 | 0.52, 0.73 | −0.04, 1.01 |

**The wrong direction comes from the block order.** With `AAAA` learned last, the same computation gives 0.76, 0.20 and 0.81, 0.25 after `AAAA`: the right direction. The first context depends on the seed's parity, so the old eight-seed plan would have mixed the two cases.

**The old eight-seed plan would probably have stopped.** With `AAAA` learned last (odd seeds) its computed slot 4 error is 0.55 and 0.54, above the limit of 0.5 (S5).

**A falling learning rate reduces both.** Eighteen rules were compared on build seed 0 by their error on intact trials only: two constant rates and four falling ones, each over 16, 24 and 32 blocks. The rule chosen changes least with the block order among those with a slot 4 error below 0.45: rate 0.5 per second in the first pair of blocks, 0.5/k in pair k, 32 blocks. The cut of 0.45 was set with the errors in view, and the omission predictions of the constant rates were already known. The chosen rule's own predictions on omitted trials were read after the choice, and build seed 1 was a check with nothing changed after it. The cut left out one rule that changes even less with the order (rate from 0.2, 32 blocks: 0.045 against 0.076), because its slot 4 error of 0.47 is close to the S5 limit.

Push only, chosen rule, computed:

| Learning | Wiring | after `AAAA` | after `AAAB` | `s_A` | `s_B` | `c_A` | `c_B` |
|---|---|---|---|---|---|---|---|
| blocks, `AAAB` last | 0 | 0.56, 0.50 | −0.01, 0.88 | 0.58 | 0.38 | 0.06 | 0.90 |
| | 1 | 0.63, 0.49 | −0.01, 0.91 | 0.64 | 0.42 | 0.14 | 0.93 |
| blocks, `AAAA` last | 0 | 0.72, 0.30 | 0.12, 0.71 | 0.60 | 0.42 | 0.42 | 0.59 |
| | 1 | 0.75, 0.31 | 0.10, 0.76 | 0.65 | 0.45 | 0.44 | 0.66 |
| mixed | 0 | 0.60, 0.59 | 0.27, 0.53 | **0.33** | −0.06 | 0.01 | 0.26 |
| | 1 | 0.63, 0.55 | 0.17, 0.65 | **0.46** | 0.10 | 0.08 | 0.48 |

- **The control matters.** Mixed learning, which cannot know the context, still gives `s_A` of 0.33 and 0.46. More than half of the difference along A is therefore not a learned prediction. Read alone, `s_A` would overstate the result.
- **The direction alone is not enough either.** Mixed learning can give small positive `c_A` and `c_B`.
- **The block order still matters.** `c_A` is 0.06 and 0.14 with `AAAB` last, against 0.42 and 0.44 with `AAAA` last. Four seeds begin with each context, and every measure is also reported for the two halves.
- **The weakest part is `c_A` with `AAAB` last.** Its error within one session was about 0.03 in the pilot. This is the likeliest way for claim 2 to fail.
- **The cue design cannot carry the claim.** With cue and push, even the best shared readout of this circuit (least squares, build seed 0) gives 0.07, 0.14 after `AAAA`: little prediction, in the wrong direction. This agrees with the amendment, section 3: the cue makes memory unnecessary. The claims therefore rest on the push-only comparison. HN's design runs beside it and is described.

Limits of the check: **the chosen rule has not yet run in the spiking circuit**, which is why section 4 begins with a check. The averaged rule ignores learning noise and repeats a few recorded blocks (two per context, six mixed). The two build seeds are two wirings, not a sample.

## 3. Model

The circuit of [`SEAL_OM_SPK_1.md`](SEAL_OM_SPK_1.md), section 3, with its code and constants unchanged (`jomission/omission/spiking_v1.py`). **One change:** the learning rate falls as described above, over 32 training blocks instead of 16 at a constant 0.1 per second.

The construction figure and the first raster of OM-SPK-1 (`results/viz/OM-SPK-1/jaxfne_network_hspice.png`, `raster_calibrated_1000ms.png`) are those of this circuit before learning, and serve as V0 and V1. The final raster (V2) and the atlas (V3) follow the run.

## 4. Session

**First step: a check without omissions.** The full learning session of section 4 is run once with build seeds 0 and 1, on intact trials only, one seed for each block order. It must meet S1, S2, S3 and S5 (section 7) in both push-only conditions. If it does not, no omission seed starts and this plan ends; there is no second try. A check that crashes counts as not passed, and repeating it needs HN's word; two short trials run first, so that a fault of the machine shows before the check counts as started. It uses the block order of seeds 8020 and 8019, but not their wiring or noise. It shows errors and rates, and no omission response. Because the real session also leaves out 15% of the pushes, a passed check makes S5 less likely there but does not rule it out.

HN's settings and the choices of OM-SPK-1 stay: 15% omitted, omitted trials without cue and push, 531 ms on and 500 ms off, blocks of 40 with 6 omissions and none in the first 8, impulse 2.5, 2 s between trials.

Per seed and condition: 32 training blocks, 4 test blocks and 1 control block with frozen weights; 1,480 trials, 9,804 s of simulated time.

| Condition | Learning | Cue | Push | Slow memory | Use |
|---|---|---|---|---|---|
| `blocks/force_only` | separate blocks | no | yes | yes | claims |
| `mixed/force_only` | mixed | no | yes | yes | claims (control) |
| `blocks/cue_and_force` (HN's design) | separate blocks | yes | yes | yes | described |
| `mixed/cue_and_force` | mixed | yes | yes | yes | described |
| `blocks/no_memory` | separate blocks | yes | yes | no | leak check |

The leak check keeps the cue. Without cue and memory the cells receive no signal at all, since the felt push reaches them only through the memory, so a push-only version could not show a leak.

**Mixed learning** has the same trials as blocks: 544 `AAAA`, 544 `AAAB` and 192 omitted, with the omissions in the same places. Only the order of the 1,088 delivered fourth events is shuffled over the whole training phase, so the last trials say nothing about the next one. After training, all conditions get the same test blocks, with the contexts in separate blocks. In these blocks the 12 s memory of B sits nearer its extremes than during mixed learning. The control therefore removes an effect of the memory only as far as mixed learning has shaped the response to such states. All conditions of a seed share the wiring and the noise.

`cue_only` is left out. Without a push nothing is learned and all its values are zero.

**Seeds: 8019–8026.** Seed 8018 is spent on the pilot. 8026 takes its place, so that eight seeds remain and four begin with each context. 8026 was not named before, so HN's approval of this plan includes it. Seeds 8027–8034 are locked by another programme. The numbers 8018–8025 are also used there, for a different model.

## 5. Measures

`P_A` and `P_B` are the integrals of the predicted force along A and B over slot 4 of an omitted trial, averaged over the 12 omitted test trials of a context.

| Measure | Definition | Positive means |
|---|---|---|
| `s_A` | `P_A` after `AAAA` minus `P_A` after `AAAB` | A is predicted more in its own context |
| `s_B` | `P_B` after `AAAB` minus `P_B` after `AAAA` | the same for B |
| `c_A` | `P_A` minus `P_B`, after `AAAA` | the prediction points to A where A is due |
| `c_B` | `P_B` minus `P_A`, after `AAAB` | the prediction points to B where B is due |

`s_A + s_B = c_A + c_B` always. The `s` measures ask whether the contexts differ, the `c` measures whether each prediction is right.

**Why the predicted force and not the motor impulse.** The impulses `d_A` and `d_B` of OM-SPK-1 also contain the feedback left from slots 1–3, and within slot 4 the feedback pushes back against the prediction. In the pilot they were 0.05 where the predicted force differed by 0.51 and 0.29 (push only). This choice was made after seeing the pilot. `d_A` and `d_B` are still reported for every condition, with intervals, and no claim rests on them. A supported claim is about the circuit's prediction and not about the size of its motor response.

Also reported, for every condition and seed: all six measures, the control block, rates, highest rate in 50 ms of the test blocks, share of slot 4 at the command limit, intact error per block, readout weights at the end, run time and memory.

## 6. Claims and tests

Both claims concern `blocks/force_only`.

| Claim | Parts, all required |
|---|---|
| 1. Learned context effect | `s_A` > 0, `s_B` > 0, and each larger than in `mixed/force_only` |
| 2. Right direction | claim 1, and `c_A` > 0, `c_B` > 0 |

- Each part is an exact two-sided sign-flip test over the eight seed values, with a positive mean required. For the comparison with mixed learning the value is the difference within a seed. The smallest possible p is 0.008.
- A claim needs every part at p ≤ 0.05. Its p is the largest of its parts. This needs no further correction: a false claim needs a false part to pass. Claim 2 contains claim 1, so there is no choice between them.
- **What claim 2 does not say.** Claim 1 shows that `s_A + s_B`, which equals `c_A + c_B`, is larger than after mixed learning. It does not show this for `c_A` and `c_B` one by one. Since mixed learning can give small positive values of both, each is compared with its mixed value and reported beside the claim, with its interval, but is not required: with `AAAB` last the computed gain of `c_A` is only 0.05 and 0.06, about the error of one session.
- All other measures, and their differences between blocks and mixed learning in both arms, are described with mean, 95% interval, all seed values and the mean for each first context, without a claim.
- **Changed from section 8 of the OM-SPK-1 seal:** four comparisons of `d_A` and `d_B` in two arms with Holm's correction are replaced by the two claims above, on the predicted force in the push-only arm. The change was made after the pilot and the design check.
- **Leak check:** `s_A` and `s_B` in `blocks/no_memory`. If either has p ≤ 0.02, no claim is made and the leak is looked for first. By chance this happens in about 3% of runs. Not finding a leak does not prove that there is none.

## 7. Stop rules

Checked after each seed. If one is met in a push-only condition (the first two rows of section 4), or S7 anywhere, no claim is possible: the run ends, and the runner does not go on with another seed.

| Rule | Met when |
|---|---|
| S1 | any value is not finite |
| S2 | any test trial has a mean rate outside 0.5–30 Hz (E) or 5–80 Hz (PV) |
| S3 | the command is at its limit for more than 5% of slot 4 |
| S5 | the squared error on intact test trials is at least half of the squared push, in either context: over the whole trial or in slot 4 after blocks, over the whole trial after mixed learning |
| S6 | the readout weights change after training |
| S7 | a seed crashes, is killed, or takes more than 2 hours |

If the run ends early, the values of the finished seeds are listed, without tests and without a claim.

S4 of OM-SPK-1 is replaced by the leak check over seeds. After mixed learning the slot 4 error has no limit, because the fourth push cannot be known in advance (0.53 and 0.47 computed). A rule met in one of the other three conditions is reported with that condition and does not end the run.

No seed is replaced or repeated. The runner prints no omission measure before the last seed is done.

## 8. Verdict sentences, written before the run

- **Claim 2 holds:** "In this circuit, over eight seeds, the prediction on omitted trials depended on the learned context, more than after mixed learning, and pointed to the push that was due in both contexts." Then always: "Compared with mixed learning, the pointing towards A after `AAAA` changed by x [interval] and towards B after `AAAB` by y [interval]." Unless an interval lies wholly above zero: "That this pointing was itself learned is not shown for [A / B]."
- **Claim 1 holds, claim 2 does not:** "The prediction on omitted trials depended on the learned context, more than after mixed learning. It did not reliably point to the push that was due [after `AAAA` / after `AAAB` / in either context]."
- **Neither holds:** "No learned context effect on omitted trials was shown in this circuit with eight seeds." The parts that failed are named with their intervals. If the `s` parts pass and the comparison with mixed learning does not, this is added: "The contexts differed, but not more than after mixed learning, so the difference cannot be called learned."
- **Leak found, or a stop rule met:** "No claim is made: [rule, condition, seed]."

Every version ends with: "This is a result about one model circuit without layers, SST or VIP cells. It says nothing about cortex. In the design with cue and push, no context difference is what good use of the cue produces."

Nothing is adjusted after the first seed. A changed model is a new lineage.

## 9. Execution

- Host: HN's Mac, on the processor, one job. Ten intact trials with build seed 0 took 1.1 s each for all five conditions, so a session of 1,480 trials takes about 27 minutes: **about 3.6 hours for eight seeds and 1 hour for the check**.
- **Changed on 2026-12-26, before any result.** The plan named the vlix GPU. The check started there on 2026-12-25 at commit `2c2b3611`, ran for 5 hours and was stopped by the job limit without a result; it printed and saved no error, rate or prediction. Its start record is `results/omission_theory/om_spk2/check_vlix_unfinished_start.json`. The pilot's own call, 2.2 s per trial during the pilot, took 37 s per trial on vlix after the stop (ten intact trials, build seed 0), while two other jobs used the GPU. At that speed every seed would have met S7. HN then approved this Mac. Only the machine changes, and with it JAX (0.11.2 here, 0.10.2 on vlix; JaxFNE is 0.5.19 on both, and every record names the versions). Circuit, seeds, limits, measures and claims are as before. Rounding in single precision differs between a processor and a GPU, so single trials would not match digit for digit; all conditions and seeds of this run are computed on one machine.
- Commands, in this order: `OM_SPK2_GO=<reviewed commit> python -u scripts/run_omission_spk2.py check <reviewed commit>`, the same with `run`, then `python scripts/run_omission_spk2.py analyse`.
- The runner refuses if the variable is missing, the sealed files differ from the reviewed commit, JaxFNE is not 0.5.19, the machine is not a Mac computing on its processor, the check has not passed at the same plan commit, or a stop rule was met. Start records are also kept outside the clone. It first runs two intact trials with build seed 0. `analyse` shows nothing while a seed is unfinished; `analyse --ended` is only for a job that is gone (S7).
- If the job stops between two seeds, the same command goes on with the next seed. Results may be committed in between; the sealed files may not change. A seed that stopped halfway is S7.
- Output: `results/omission_theory/om_spk2/check.json` and `seed<N>.json`, their start records, `analysis.json`, and `results/viz/OM-SPK-2/raster_final.png`.
- Tests: `tests/test_omission_spk2.py`. The circuit is stubbed in every test of the runner.
- No empirical omission data are read. Nothing from this lineage appears on public pages.

## 10. For HN

1. **The run: approved** on 2026-12-25, and for the Mac on 2026-12-26. First the check on build seeds without omissions, then, only if it passes, eight seeds, 8019–8026.
2. **The claims rest on the push-only comparison, not on the cue design.** This follows from the ruling that cue and push come together. If the claim should be about a cued circuit, the cue has to change (late, less reliable, or once per trial), which is a new ruling on `D-OM-2`.
3. **Claim 2 asks whether the prediction points the right way, not whether each direction by itself was learned** (section 6). Requiring the second as well would be stricter, and by the design check it would probably fail.
