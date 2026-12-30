# Depth: questions and rules

Continues [SPEC.md](SPEC.md) (tests 1 to 9), which is not changed. Every rule here is committed before the runs it governs. Rates, bytes and groups mean the same
as there: sd is the standard deviation of the 50 ms rates of a group in a frozen copy, B the extra rate of group B when A is cued, D that of D when C is cued.

## Test 10: 14 levels in the small model (fixed 2026-12-27, before its runs)

**Question.** Each level adds one learned input per cell, while inhibition is fixed. Test 9 left open what happens deeper than 12 levels. Does the rule with a resting
weight keep a network with the learned input of 14 levels quiet and able to recall, if the E→PV weight is raised once and by hand?

**Seen before** (`exploratory/`, development seeds 1 to 3, no limits fixed in advance).
- With the inhibition of tests 7 to 9 (0.30 nS, 173 pA) the small model is quiet at 12 levels. At 14 it had an sd of 4.3 and 4.5 Hz at 1 s, and of 1.0 and 3.9 Hz at 8 s, in two networks; at 16 and 20
  levels it burst throughout.
- Eight settings meant to calm it were tried at 14 levels, seven of them on one seed only: a stronger E→PV weight, a lower ceiling c, and a spread of the E or PV current. 0.45 nS with 167 pA was the
  smallest change of the E→PV weight tried. It gave sd 0.55 to 0.62 Hz, B 2.8 to 3.4 Hz, and in-group bytes of 3.55 in three of three networks, up to 8 s. Two unpaired networks were quiet, with
  B between -0.35 and 0.50 Hz.
- The PV current is lowered with the stronger weight so that PV cells of the untrained network fire about as before. 167 pA lies on the line between the pairs 0.3 nS, 173 pA and 0.6 nS, 161 pA of SPEC.md.

- A lower ceiling with the old inhibition also worked in the one network tried (c 4: sd 0.54 to 0.56 Hz, B 2.2 to 2.7 Hz). c stays at 5 here so that the rule is that of tests 7 to 9.

The setting was chosen on these results, so they count for nothing here.

**Networks** (`depth.py`, which takes all else from `surrogate.py`): 5,184 cells, in-group levels 5 to 12 as extra inputs, the link and the cross level with the
delays of levels 13 and 14. The rule and its numbers are those of tests 7 to 9 (h 0.1, c 5 bytes, gate 0.2). Seeds 71 to 82, not used before in this study.

| Arm | Cues of a round | Rounds | E→PV, PV current | Use |
|---|---|---|---|---|
| paired | A+B, C, D | 60 | 0.45 nS, 167 pA | decides |
| unpaired | A, B, C, D | 60 | 0.45 nS, 167 pA | control; a burst counts against the rule |
| untrained | none | 0 | 0.45 nS, 167 pA | B before |
| weaker | A+B, C, D | 60 | 0.30 nS, 173 pA | second question |

**Procedure.** That of tests 7 and 8: train, then 32 s with plasticity on and without cues; at 1, 8, 16 and 32 s a frozen copy gives sd over 3 s and the answers to 24 cues to A, 24 to C and 24
without current.

**A paired network passes** if it meets every limit of test 8 (`failed` in `surrogate.py`):
- sd ≤ 1 Hz at each of the four times;
- in-group byte within a factor of 1.3 of 3.3 at each time;
- in-group, A-B and C-D bytes change by no more than 5 % of the A-B byte after the first readout;
- B, averaged over the four times, ≥ 2 Hz and ≥ 3 times B of the untrained network with the same seed, averaged over the same times; at 32 s B is more than 1.65 standard errors above 0;
- D ≤ B/2, both averaged over the four times.

**Decision**, in this order.
1. A run is missing: no verdict. A run that crashes or is stopped is repeated from the same commit; a finished run is never repeated.
2. Six or fewer of the 12 paired networks pass, or three or more of the 24 paired and unpaired networks have an sd above 1 Hz at any time: refuted in this form.
3. An unpaired network has, at any of the four times, an A-B or A→B byte above a quarter of the A-B byte that the paired network of the same seed had at 1 s, or a B above half of the B of that network, both averaged over the four times: no verdict, because pairing is then not what is measured.
4. At least 10 of 12 pass and none of the 24 has an sd above 1 Hz: supported. Else undetermined.

The seeds are not extended and no number is tuned on them.

**Second question, judged apart.** Is the stronger E→PV weight needed at c = 5? Yes, if at least 10 of the 12 "weaker" networks have an sd above 1 Hz at one or more of the four times; a burst that ends
before 32 s counts, as it does for the paired networks. Else: not shown. The number above 1 Hz at 32 s is reported beside it. This has no effect on the verdict.

**Runs.** All 48 from one commit of this repository and one of jaxfne, in clones of their own with nothing uncommitted; the program checks both.

**What the outcomes mean.**
- Supported: one test of the same genome at 14 real levels on the GPU (1,327,104 cells) may be written, with its own rules. It is a reason to test at size, no evidence about size: in test 9 the
  small model gave the bytes and the answers of the large network, but not its sd (0.6 against 0.07 Hz).
- Refuted or undetermined: no test at 14 levels on the GPU with this setting.
- In no case does it show that depth is solved. The weight was raised by hand for 14 levels. In the exploratory runs the same setting burst at first at 16 levels, and 0.525 nS was needed there.

**Limits.** "Quiet" refers to the frozen copies at the four times; the learning network itself is not recorded, so a burst during training or before 1 s would not be seen. 60 cues per group, 32 s, no noise, one stored pair, one input per cell and level. The price of tests 7 to 9 remains: cues to a group without its partner erase the link into it. The networks
differ only by seed, and 12 of 12 would show a pass rate above 0.78, 10 of 12 one above 0.56 (one-sided 95 %).

**Prediction.** Supported 0.80, undetermined 0.14, refuted 0.04, no verdict 0.02. The most likely miss is B below 2 Hz in one or two networks. "Weaker" bursts in at least 10 of 12: 0.85.

**Cost.** 48 runs of about 10 to 15 min on one CPU each.

## Test 11: does a stored pair survive single cues? (fixed 2026-12-27, before its runs)

**Question.** Tests 7 to 9 found the price of the rule: a cue to a group without its partner erases the link into it, and links that were never paired rise to the same level. After 100 single cues recall
was no longer specific. Can the pair survive 400 single cues if a synapse changes at full speed only when its partner cell has just fired at least twice?

**Rule.** As before a byte moves only at a spike of the receiving cell whose own trace is at least 0.2. It moves towards c min(x_pre, 1) at the rate h = 0.1 if the trace of the partner x_pre is at least 1.0, and
at the rate 0.001 otherwise. One spike raises the 20 ms trace by 1, so one spike alone is always below 1.0 one step later; it takes two or more recent ones. c is 4 bytes instead of 5, because the condition selects high traces, where
min(x_pre, 1) is 1, and the resting weight of a paired link rises towards c.

**Why the unpaired links rise under the present rule (inferred).** A cell that fires about 6 Hz has a mean trace of about 0.12. Under single cues each link moves towards 5 * 0.12 = 0.6 byte at full speed; 0.63 to 0.67 was measured.

**Seen before** (`exploratory/`, development seeds 1 and 2; nothing here counts).
- At 12 levels thresholds of 0.2, 0.5, 0.8, 1.0 and 1.3, slow rates of 0.001 to 0.01 and ceilings of 3.5, 4 and 5 were tried. Below 1.0 the unpaired links rose or the network burst; at 1.3 almost nothing was learned.
- At 14 levels two settings of the new rule were tried with 0.45 nS (slow rates 0.001 and 0.003), and the second also with 0.525 nS, where B was only 1.2 Hz. The setting above kept 86 and 87 % of the A-B byte after 400 single cues, with B 3.3 and 2.8 Hz, C-D 0.11 byte and sd at most 0.72 Hz. A slow rate of 0.003 kept 64 to 66 % with B about 1.5 Hz, below the limit.
- The present rule kept 19 % in the same networks, with B 0.3 to 0.4 Hz.
- All these readouts were taken 1 s after the single cues; nothing was seen at 8 to 32 s. No unpaired network was run with the new rule.

**Networks** (`protect.py`): those of test 10 (14 levels, 0.45 nS, 167 pA), seeds 83 to 94, not used before in this study.

| Arm | Rule | Cues of a round | Rounds | Single cues | Use |
|---|---|---|---|---|---|
| protected | new | A+B, C, D | 60 | 400 | decides |
| present | tests 7 to 10 | A+B, C, D | 60 | 400 | shows that the cues are a real challenge |
| unpaired | new | A, B, C, D | 60 | 400 | control; a burst counts against the rule |
| untrained | new | none | 0 | 0 | B before |

**Procedure.** Train, 1 s without cues, one readout ("trained"). Then 400 single cues to A, B, C and D in random order, 100 to each, one every 600 ms, with plasticity on. Then 32 s without cues, plasticity on, with readouts at 1, 8, 16 and 32 s as in
test 10. All limits use the four readouts after the single cues, unless they name the trained one.

**A protected network passes** if all of these hold:
- the limits of test 10 (sd, in-group byte, drift, B against 2 Hz and against the untrained network, last B, D), on the four readouts; with a ceiling of 4 bytes the upper limit of the in-group byte, 4.29, cannot be reached;
- sd ≤ 1 Hz in the trained readout;
- the A-B byte, mean of both directions, at 1 s is at least 70 % of its trained value;
- the C-D byte is at no time above a quarter of the trained A-B byte.

**Decision**, in this order.
1. A run is missing: no verdict. A run that crashes or is stopped is repeated from the same commit; a finished run is never repeated.
2. Six or fewer of the 12 protected networks pass, or three or more of the 24 protected and unpaired networks have an sd above 1 Hz in the trained readout or one of the four after the single cues: refuted in this form.
3. An unpaired network has, in any of these five readouts, an A-B or A→B byte above a quarter of the trained A-B byte of the protected network of the same seed, or a B above half of the B of that network, both averaged over the four times: no verdict. The same if fewer than 10 of the
   12 networks with the present rule have lost at least half of their trained A-B byte 1 s after the single cues, because the single cues are then no challenge.
4. At least 10 of 12 pass and none of the 24 has an sd above 1 Hz: supported. Else undetermined.

The seeds are not extended and no number is tuned on them. All 48 runs come from one commit of this repository and one of jaxfne, in clones of their own with nothing uncommitted.

**Reported only.** After the last readout the protected networks are trained on a second pair (60 rounds of C+D, A, B) and read once more: the C-D byte and D show whether a protected network can still learn, and the A-B byte what the first pair loses, which includes the effect of 60 more cues each to A and to B alone. The program prints the number of networks with C-D above 2 bytes.

**What the outcomes mean.**
- Supported: the rule may be written into the simulator, off by default, with old genomes unchanged bit for bit, its tests first and a review by someone else. Then a test at size with its own rules. It says nothing about further learning; the count for the second pair is given beside it.
- Otherwise the simulator is not touched.
- Supported does not mean that the memory is permanent. In the exploratory runs the pair still faded, by 13 to 14 % in 400 cues: this is slower forgetting. The rule and its ceiling change together, so the test cannot say which of the two does the work.

**Limits.** Those of test 10. Also one schedule of single cues, 0.6 s apart, and no cue to three groups or to wrong pairs. This test does not depend on the verdict of test 10, but if test 10 fails, its setting is in doubt and this is said beside the result.

**Prediction.** Supported 0.70, undetermined 0.17, refuted 0.08, no verdict 0.05. The most likely misses are B below 2 Hz, and an in-group byte near 4 that brings the sd close to 1 Hz. The second pair is learned (C-D above 2 bytes) in at least 10 of 12: 0.7.

**Cost.** 48 runs of about 15 to 30 min on one CPU each.

## Test 12: all 14 levels built, 1,327,104 cells (fixed 2026-12-27, before its runs)

**Standing.** Test 10 was supported (12 of 12), and its section allowed one test of the same genome at 14 real levels. This is that test. The small model carried the learned input of 14 levels on 5,184 cells; here every level is built. At 12 levels
the small model gave the bytes and the answers of the large network, but not its sd (0.6 against 0.07 Hz).

**Question.** Does the setting of test 10 keep a network of 14 levels quiet, with recall and with held weights?

**Genomes.** HG45 (`genomes/HG45.json`): HG of test 9 with 0.45 nS E→PV and 167 pA for PV. "old" is HG itself.

**Seen before.** No result of a 14-level network of this size. For the cost, HG45 was run for 3.1 s of network time with development seed 1; only computing time, memory, lost spikes (none) and finite voltages were printed.
The program is tried at 4 levels with seed 1 for errors.

**Networks** (`deep.py`), seeds not used before in this study.

| Arm | Genome | Cues of a round | Rounds | Seeds | Use |
|---|---|---|---|---|---|
| paired | HG45 | A+B, C, D | 60 | 95, 96, 97 | decides |
| unpaired | HG45 | A, B, C, D | 60 | 95 | control; a burst counts against the rule |
| old | HG | A+B, C, D | 60 | 95 | reported only: does the large network need the stronger inhibition? |

**Procedure.** That of test 9 without the single cues at its end: 0.6 s to settle, a readout, 60 rounds, 32 s with plasticity on and without cues, readouts at 1, 8 and 32 s. A readout is a frozen copy: sd over 3 s, then 8 cues to A, 8 to C and 8 without current.

**A paired network passes** if it meets the limits of test 9 (`failed` in `resting.py`):
- sd ≤ 1 Hz at 1, 8 and 32 s;
- E and PV rates between 0.5 and 30 Hz after learning, and the E rate within a factor of 1.5 of that before learning;
- in-group, A-B and C-D bytes at 8 and 32 s within 5 % of the A-B byte of their values at 1 s;
- B, averaged over the three times, ≥ 2 Hz and ≥ 3 times B before learning;
- the lower bound of the gain (SPEC.md, section 6) at 32 s above 0;
- |D| ≤ B/2, both averaged over the three times.

One readout before learning was too noisy in test 9, where untrained networks had a rhythm (sd 2 Hz). In test 10 the untrained networks with 0.45 nS had a largest sd of 0.22 to 0.33 Hz, and a B, averaged over four times, within 0.07 Hz of 0, so one readout is expected to be enough here. If B before has a standard error above
0.5 Hz in a paired network, this is said beside the verdict; the verdict is not changed.

**Decision**, in this order. An unpaired network fails if its sd is above 1 Hz at any of the three times. "old" plays no part.
1. Two or more of the four networks (three paired, one unpaired) fail: refuted in this form, even if another run is missing.
2. A run is missing or not valid: no verdict.
3. The unpaired network has an A-B or A→B byte above 0.8 at any of the three times, or a B, averaged over the three times, above 1 Hz: no verdict.
4. One network fails: undetermined. None fails: supported.

**Runs.** All from one commit of this repository and one of jaxfne, in clones of their own with nothing uncommitted. A run saves its state after each readout and goes on from there after a stop; this gives the same numbers as an unbroken run (checked at 4 levels, on the CPU).
A run that lost spikes or has a voltage that is not finite is repeated once from the start with `--share 0.5`; the first files are kept, and the verdict reads the repeat. A network whose run (the repeat, if there is one) is not valid or not finished counts as failed if a saved readout after learning has an sd above 1 Hz, otherwise as missing. Order: paired 95, unpaired 95, paired 96, paired 97, old 95. No run is left out because of what an earlier one shows, except that
the test may end early once two of the four networks have failed.

**What the outcomes mean.**
- Supported: a genome of 451 bytes grows a network of 1.3 million cells and 27 million synapses, 18 million of them plastic, that learns a pair, recalls it, is quiet in frozen copies at 1, 8 and 32 s and holds its weights for 32 s. The inhibition was set by hand for this depth. If "old" is quiet too, the stronger inhibition is not shown to be needed at this size.
- Refuted by sd, rates or drift: the small model misleads about balance at this size. Refuted by B, the gain or D: balanced, but too weak or not specific.
- It is no step towards a billion plastic synapses by itself. That needs about 57 inputs per cell and level at this depth, which is a separate test.

**Limits.** Three networks of one genome: 3 of 3 shows a pass rate above 0.37 (one-sided 95 %), and networks of this size are nearly alike. The learning network itself is not recorded. No noise, one stored pair, 32 s, no single cues afterwards (test 9 showed that they erase the pair under this rule).

**Prediction.** Supported 0.80, undetermined 0.08, refuted 0.10, no verdict 0.02. Expected: B 2.6 to 3.0 Hz, in-group byte about 3.5, sd below 0.2 Hz. "old" has an sd above 1 Hz at 1 s: 0.5, because the large networks have been much quieter than the small model.

**Cost.** About 2.5 h per network on the GPU alone, longer when it is shared; 3 to 4 GB of its memory (a state takes 1 GB, and a readout holds three).

**Amendment, 2026-12-27, after the first readout of the first network.** The runs began at commit `22a25ef0`. On the shared GPU the readout before learning of "paired 95" took about an hour, and a job here is stopped after 2 h. The program saved only between stages, and the first job was
stopped during the stage of the learning; nothing of that stage was saved or seen. It now also saves inside a stage: after the learning, after the sd, and after every 8 cues of a readout, which stays one continuous run. Before the runs start again, a run at 4 levels on the CPU that is stopped at every one of these saves must give the same file as an
unbroken run, and the same numbers as the first version. All networks start again from the new commit, "paired 95" too, and its whole record before learning must equal the one seen (`data/depth_test12_first_start.json`); if it does not, nothing else is run until the cause is found and written here. The one seen was: sd 0.16 Hz, E 5.05 Hz, PV 19.59 Hz, B 0.05 Hz, D -0.01 Hz, bytes 0.005. No readout after
learning had been made. Networks, cues, limits and decision are unchanged.

**The repeated record, 2026-12-27, before any readout after learning.** The runs started again at commit `f814eda6`, after the check at 4 levels had passed. The record before learning was not equal in every number, so the test stopped there, as written above. Compared number by number,
the sd, the rates, all answers and all mean bytes were equal; only the standard deviation of the bytes of 3 of the 15 levels differed, by 1 part in 10 million. All arrays of the two saved states, the weights among them, were the same byte for byte. The cause: the GPU's 32-bit standard deviation of
the same stored weights takes one of two neighbouring values, always the same one within a process, but not from one process to the next. In ten fresh processes with 300 repeats each, both values appeared for each of the three levels; five of the processes ran beside another load on the GPU, which made no clear difference. Why a process gets one or the other was not traced (probably how the
sum is compiled). The network itself repeated exactly, and these standard deviations play no part in any limit. The runs therefore go on from the saved state, at the same commit.

## Test 13: 57 inputs per cell and level in the small model (fixed 2026-12-27, before its runs)

**Question.** A network of 14 levels has 18 million plastic synapses with one learned input per cell and level. A billion needs 57. Does the rule with a resting weight keep a network with the learned input of 14 levels, 57 inputs per
level and each input 1/57 as strong, quiet and able to recall?

**Why it is not the same as test 10.** The summed learned input of a cell is unchanged, but it comes over 57 times as many synapses, each weaker. The input of a cell then fluctuates less and the cells of a group are driven more alike, which favours a common rhythm (inferred; the exploratory runs agree with it).

**Seen before** (`exploratory/`, development seeds 1 to 3, up to 8 s, 55 inputs per level, no limits fixed in advance).
- The setting of test 10 with a spread of the PV current of 10 % had an sd of 1.4 Hz. More spread lowered it, and a higher ceiling c brought B back.
- Eight settings were tried at 55 inputs. The one chosen had sd 0.71 to 0.77 Hz and B 2.4 to 2.9 Hz in two paired networks, and sd 0.77 to 0.83 Hz in two unpaired ones.
- Three other settings met both limits in every paired network (two or three each) over the two readouts. With a spread of 20 % and c = 5.5 one unpaired network of two reached 1.05 Hz; with 15 % and c = 5 the one unpaired network reached 1.06 Hz. 0.375 nS with 170 pA, a spread of 20 % and c = 5 also met both limits in two paired networks (sd 0.81 to 0.87 Hz); no unpaired one was run. So the margin to the limit of 1 Hz is small.
- No run without a spread was made at 55 inputs.

The setting was chosen on these results, so they count for nothing here. Not seen: anything with 57 inputs, or after 8 s.

**Setting** (`genomes/HK57.json`, 505 bytes): that of test 10 with 57 inputs per cell and level, each with a largest weight of 120/57 nS; a PV current drawn for each cell between 75 and 125 % of 167 pA (field `i_jitter` 0.25); c = 5.5 bytes.

**Networks** (`many.py`, which takes the rest from `surrogate.py`): 5,184 cells, 3.9 million plastic synapses. Seeds 101 to 112, not used before in this study.

| Arm | Cues of a round | Rounds | Spread of the PV current | Use |
|---|---|---|---|---|
| paired | A+B, C, D | 60 | 25 % | decides |
| unpaired | A, B, C, D | 60 | 25 % | control; a burst counts against the rule |
| untrained | none | 0 | 25 % | B before |
| even | A+B, C, D | 60 | none | second question |

**Procedure, limits of a paired network and decision:** those of test 10, word for word, with these arms in place of its arms. In short: supported if at least 10 of 12 paired networks pass, none of the 24 paired and unpaired networks has an sd above
1 Hz at 1, 8, 16 or 32 s, and no unpaired network learned the pair; refuted if six or fewer pass or three or more of the 24 are above 1 Hz. The seeds are not extended and no number is tuned on them.

**Second question, judged apart.** Is the spread of the PV current needed at this setting? Yes, if at least 10 of the 12 "even" networks have an sd above 1 Hz at one or more of the four times. Else: not shown. This has no effect on the verdict.

**Check before the runs.** With `--inputs 55` and seed 1 the program must repeat the exploratory paired network of the chosen setting (`exploratory/runs.json`, `scan2`, `epv45jp25c55_s1_D14_K55`) exactly before learning, at 1 s and at 8 s. If it does not, nothing else is run.

**Runs.** All 48 from one commit of this repository and one of jaxfne, in clones of their own with nothing uncommitted; the program checks both. A network whose voltages stop being finite ends its run with an error, and would do so again; the test then has no verdict, and this is reported with the network's name.

**What the outcomes mean.**
- Supported: a test with 57 inputs per level and all levels built may be written, with its own rules, if test 12 is supported too. It is a reason to test at size, no evidence about size.
- Refuted or undetermined: no such test with this setting.
- In no case does it show that a network of a billion plastic synapses learns.

**Limits.** The small model takes its extra inputs from the 1,152 E cells of the group, so its cells share far more input than those of the full network. Counted on the wiring for the in-group levels, the shared part of the input of two cells, as a fraction of a cell's own (dot product of the input vectors), is
0.37 against 0.002 for any two cells of a group, and 0.42 against 0.15 for two cells of one module. The 741 in-group inputs of a cell come from about 533 cells. This probably favours a rhythm more than the full network would, but it is no bound on the sd or the B of the full network. No noise, one stored pair, 32 s; the
learning network is not recorded. Cues to single groups are expected to erase the pair, as in test 10.

**Prediction.** Supported 0.60, undetermined 0.28, refuted 0.10, no verdict 0.02. Expected: B 2.3 to 3.0 Hz, largest sd of a network 0.7 to 0.95 Hz, A-B byte about 2.95. "even" above 1 Hz in at least 10 of 12: 0.90, inferred from the sd of 1.4 Hz at a spread of 10 % and c = 5.

**Cost.** 48 runs of about 10 minutes on one CPU each, 2 GB of memory per run.

## Test 14: 57 inputs per cell and level with all 14 levels built, a billion plastic synapses (fixed 2026-12-28, before its runs)

**Standing.** Tests 12 and 13 were both supported, and the section of test 13 allows this test to be written only then. Test 13 carried 57 inputs per cell and level on 5,184 cells; here every level is built: 1,327,104 cells, 1,018,036,224 synapses, 1,008,599,040 of them plastic.

**Question.** Does the setting of test 13 keep a network of a billion plastic synapses quiet, with recall and with held weights?

**Genomes.** HK57 (`genomes/HK57.json`), unchanged from test 13. "even" is HK57E: the same without the spread of the PV current.

**Seen before.** With HK57 at 14 levels and development seed 1, 0.4 s and 3 s of network time were run for cost and correctness. Seen were: 1.4 to 3.0 s of computing per 50 ms, a peak of 3.0 GB of GPU memory, no lost spikes, as many deliveries as spikes times connections (19,182,939,144), and the mean bytes of the levels after 8 of the 60 rounds
(0.93 in the group, 0.48 at the level of the link, 0.03 at the cross level). No sd, rate or answer was computed.

**Networks** (`deep.py`, `--test 14`), seeds not used before in this study.

| Arm | Genome | Cues of a round | Rounds | Seeds | Use |
|---|---|---|---|---|---|
| paired | HK57 | A+B, C, D | 60 | 113, 114, 115 | decides |
| unpaired | HK57 | A, B, C, D | 60 | 113 | control; a burst counts against the rule |
| even | HK57E | A+B, C, D | 60 | 113 | reported only: does the large network need the spread of the PV current? |

**Procedure, limits for a paired network, decision and rules for runs** are those of test 12, with "even" in the place of "old". The order is paired 113, unpaired 113, paired 114, paired 115, even 113.
If "even" loses spikes or has a voltage that is not finite, it too is repeated once with `--share 0.5`. Whatever becomes of it, it does not change the verdict; if it is missing or not valid, that is said beside its numbers. "even" shows the spread to be needed at this size only if its sd is above 1 Hz at one of the three times.
Before a repeat, the files of the first attempt are moved to a folder of their own.

**Changes to the program since test 12.** A readout holds two states on the GPU instead of three. The E rates of A, B, C and D of the learning network itself are kept for every 50 ms of learning and rest ("live"). They are reported, not judged: they show a burst during learning or between readouts, which tests 9 to 13 could not see. Before the runs, at 4 levels on the CPU:
the program with `--test 12` must repeat the numbers of the version that ran test 12, "live" aside; a run of test 14 halted at every save must equal an unbroken one; and planted cases must trigger every rule of the decision. If one of these fails, no network is run. A run counts as finished only with all three readouts and all 24 cues in each. The largest GPU memory of a run is kept with it.
The rules and the program were read by an outside reviewer before the runs; its points on the missing-readout check, the memory record, the arm "even" and two sentences above were taken in.

**What the outcomes mean.**
- Supported: a genome of 505 bytes grows a network of 1.3 million cells and a billion plastic synapses that learns a pair, recalls it, is quiet in frozen copies at 1, 8 and 32 s and holds its weights for 32 s. The inhibition, the spread and the ceiling were set by hand for this depth. The peak of GPU memory is reported beside it.
- Refuted by sd, rates or drift: the small model misleads about balance with many inputs. Refuted only by B, the gain or D: balanced, but too weak or not specific.
- In no case does it say anything about single cues after learning. They erase the pair under this rule, and at 57 inputs no setting of the protecting rule is ready for a test (`exploratory/README.md`).

**Limits.** Those of test 12: three networks of one genome (3 of 3 shows a pass rate above 0.37, one-sided 95 %), one stored pair, no noise, 32 s. The synapses are many but weak: each is 1/57 as strong as in test 12, so the total learned input of a cell is about the same. The network stores one pair, not more than the network of test 12.

**Prediction.** Supported 0.75, undetermined 0.10, refuted 0.12, no verdict 0.03. Expected: B 2.4 to 3.0 Hz, in-group byte 2.9 to 3.1, sd below 0.2 Hz, peak GPU memory below 6 GB. "even" has an sd above 1 Hz at 1 s: 0.75, because the small model burst strongly without the spread and test 12 showed that its warning about the old inhibition held at size.

**Cost.** About 3 h per network on the GPU alone, longer when it is shared.

## Test 15: does a pair stored in a billion plastic synapses survive 400 single cues? (fixed 2026-12-30, before its runs)

**Standing.** Test 14 was supported: with 57 inputs per cell and level and all 14 levels built, 1.01 billion plastic synapses learn one pair. Its rule loses the pair to single cues (tests 9 to 11). Test 11 kept a pair with the protecting rule, in the small model and with one input per level.

**Question.** With the protecting rule, does the network of test 14 keep a pair through 400 single cues, quiet and with recall? And does a network with the same ceiling but one rate lose it, so that the lower ceiling alone, which came with the rule in test 11, is not what keeps it?

**Genomes.** HK57P (`genomes/HK57P.json`) is HK57 of test 14 with the protecting rule: a gated change has its full rate, 0.1, only if the trace of the source cell is at least 1.0, and the rate 0.001 otherwise; the ceiling c is 4 bytes instead of 5.5. HK57R is HK57P without the condition: one rate, the same ceiling.

**Seen before** (`exploratory/`, nothing here counts).
- Small model, 57 inputs, 240 rounds, c 4, spread of the PV current 25 %: 86 % of the link kept after 400 single cues, sd 0.91 to 1.00 Hz, so near the limit that no test was written. With a spread of 35 %, the rule with one rate kept 15 to 16 %, with sd 0.46 to 0.54 Hz.
- Full network, HK57P, development seed 4, one network: after 240 rounds sd 0.05 Hz, B 3.32 Hz, A-B 3.300 bytes. After 100 single cues 99.6 % of the link was left, after 400 cues 98.5 %, with B 3.23 Hz, D -0.02 Hz, sd 0.06 Hz and C-D 0.009 bytes. No unpaired network, no network with one rate and nothing later than 1 s after the cues was seen at this size.

**Networks** (`hold.py`), seeds not used before in this study.

| Arm | Genome | Cues of a round | Rounds | Single cues | Seeds | Use |
|---|---|---|---|---|---|---|
| paired | HK57P | A+B, C, D | 240 | 400 | 116, 117, 118 | decides |
| onerate | HK57R | A+B, C, D | 240 | 400 | 116 | control: do the single cues erase a link without the condition? |
| unpaired | HK57P | A, B, C, D | 240 | 400 | 116 | control; a burst counts against the rule |

**Procedure.** 0.6 s to settle and a readout ("before"); 240 rounds, 1 s without cues and a readout ("trained"); 400 single cues to A, B, C and D in random order, 100 to each, one every 600 ms, 1 s without cues and a readout ("after_1"); 31 s more without cues and a readout ("after_32"). Plasticity is on throughout.
A readout is that of test 14: a frozen copy, sd over 3 s, then 8 cues to A, 8 to C and 8 without current.

**A paired network passes** if all of these hold:
- quiet: sd ≤ 1 Hz in the three readouts after learning;
- rates: in these three, E and PV between 0.5 and 30 Hz, and E within a factor of 1.5 of that before learning;
- learned: B ≥ 2 Hz in "trained";
- kept: the A-B byte, mean of both directions, is at least 90 % of its trained value in "after_1" and "after_32" (70 % in test 11; raised because the exploratory network kept 98.5 %);
- the C-D byte is at most a quarter of the trained A-B byte in the three readouts;
- held: from "after_1" to "after_32" the in-group, A-B and C-D bytes move by at most 5 % of the trained A-B byte;
- recall: B, averaged over the two readouts after the single cues, ≥ 2 Hz and ≥ 3 times B before learning;
- the lower bound of the gain (SPEC.md, section 6) in "after_32" is above 0;
- |D| ≤ B/2, both averaged over the two readouts after the single cues.

**Decision**, in this order. The unpaired network fails if its sd is above 1 Hz in one of the three readouts after learning.
1. Two or more of the four networks with HK57P fail: refuted in this form, even if another run is missing.
2. A run is missing or not valid: no verdict.
3. The unpaired network has an A-B or A→B byte above 0.8, or a B above 1 Hz, in one of the three readouts after learning: no verdict.
4. The network with one rate is not quiet, has a trained A-B byte below 1, or keeps more than half of its trained A-B byte in "after_1": no verdict, because the cues are then not shown to be a challenge.
5. One network fails: undetermined. None fails: supported.

**Runs.** Those of test 12: one commit of each repository, clones of their own with nothing uncommitted, one repeat with `--share 0.5` if spikes were lost or a voltage is not finite, and a run that stays invalid or unfinished counts as failed for rule 1 if a saved readout after learning has an sd above 1 Hz, otherwise as missing. With fewer than two failures rule 2 holds for it.
The simulator is jaxfne `15b67353`, the first commit with the protecting rule. Order: paired 116, onerate 116, unpaired 116, paired 117, paired 118. The test may end early once two of the four networks have failed.
Runs are cut into pieces by the machine's time limits and go on from their saves. Before the runs, at 4 levels on the CPU: a run halted at every save must equal an unbroken one, and planted cases must trigger every limit and every rule of the decision. If one of these fails, no network is run. On the GPU the peak of memory and the standard deviations of the bytes can differ slightly after a restart (test 12); neither is judged.
The rules and the program were read by an outside reviewer before the runs. Its points were taken in: two errors in the program (a crash of the verdict for a link of 0 bytes, and a burst that was not on record if the run died later), and narrower words about the network with one rate and about the outcomes.

**What the outcomes mean.**
- Supported: at this size the pair survives 400 single cues, in three networks of one genome of 546 bytes. The network with one rate has the wiring, ceiling and cues of paired 116, so the lower ceiling alone does not keep a link. This is one network against one, and it is about the bytes: the condition acts during the training too, so the two networks start the single cues with links of different strength, and the network with one rate may recall weakly from the start (in the small model B was 1.1 to 1.4 Hz). Which part of the condition matters, the needed trace or the slow rate, is not tested.
- Refuted by "kept" already in "after_1": the rule protects less than the exploratory network suggested. Only in "after_32": the link fades in rest. Refuted by sd: the small model's warning about bursts was right after all.
- It does not mean that the memory is permanent, that a second pair can be stored beside the first, or that the network stores more than one pair.

**Limits.** 3 of 3 shows a pass rate above 0.37 (one-sided 95 %), and networks of this size are nearly alike. One schedule of single cues, one pair, no noise, 32 s after the cues. For "trained" and "after_1" the exploratory network makes a pass likely; the readout at 32 s and both controls are new.

**Prediction.** Supported 0.80, undetermined 0.07, refuted 0.05, no verdict 0.08. Expected for the paired networks: 97 to 99.5 % kept, B 3.0 to 3.5 Hz, sd below 0.15 Hz. The network with one rate keeps 10 to 30 %. The most likely way to no verdict is that this network learns too little or bursts.

**Cost.** About 6 to 8 h per network on the GPU alone, longer when it is shared; about 5 GB of its memory.
