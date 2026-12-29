# Depth: results

Rules: [SPEC_DEPTH.md](SPEC_DEPTH.md). Earlier results: [RESULTS.md](RESULTS.md).

## Test 10: 14 levels in the small model (2026-12-27, study commit `db407f4b`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** 12 of 12 paired networks pass, none of the 24 paired and unpaired networks has an sd above 1 Hz, and no unpaired network learned the pair. 12 of 12 shows a pass rate above 0.78
(one-sided 95 %) for networks of this small model: 5,184 cells with the learned input of 14 levels. It is a reason to test the setting at size, no evidence about size.

| Over 12 networks | paired | unpaired | untrained | weaker (old inhibition) |
|---|---|---|---|---|
| B, mean of four times (Hz) | 2.93 (2.68 to 3.27; limit 2) | -0.22 to 0.26 | -0.05 to 0.07 | 2.74 (0.97 to 3.88) |
| D, mean of four times (Hz) | -0.24 to 0.26 | -0.10 to 0.29 | -0.07 to 0.02 | -0.16 to 0.22 |
| largest sd of a network (Hz) | 0.59 to 0.71 (limit 1) | 0.63 to 0.75 (limit 1) | 0.22 to 0.33 | 4.27 to 4.65 |
| in-group byte at 32 s | 3.54 to 3.59 | 3.72 to 3.73 | below 0.01 | 3.35 to 3.39 |
| A-B byte at 32 s | 3.50 to 3.59 | 0.07 to 0.10 | below 0.01 | 3.23 to 3.32 |
| C-D byte at 32 s | 0.04 to 0.05 | 0.07 to 0.10 | below 0.01 | 0.04 to 0.05 |

- **The stronger E→PV weight is needed at c = 5, by the rule fixed for this question:** 12 of 12 networks with the old inhibition (0.30 nS, 173 pA) have an sd above 1 Hz.
- **But that burst mostly calms by itself.** Above 1 Hz were 12 of these 12 networks at 1 s, 8 at 8 s, none at 16 s and one at 32 s. While they burst their in-group byte fell by up to 0.10 and their A-B byte by up to 0.22, and after that they were calmer.
  At 16 and 32 s their sd is 0.69 to 1.04 Hz, still above the 0.50 to 0.71 Hz of the paired networks. Their B in the table includes the readouts during the burst, where single values lie between -5.1 and 6.0 Hz, so it is no sign of equal recall.
  So the old inhibition fails the limit at first and then calms at slightly smaller weights. That the smaller weights end the burst is inferred, not tested. This was not predicted.
- **The weights hold.** From 1 to 32 s no in-group, A-B, A→B, C-D or cross mean of a paired or unpaired network moved by 0.001 byte or more.
- **The price stays.** 20 cues to B alone take the A→B byte from about 3.5 to 0.91-1.01, and B to 0.28-0.97 Hz. 60 cues to A alone leave A→B at 3.47 to 3.60 and B at 2.68 to 3.43 Hz, but erase most of the link into the cued group: the mean of
  both directions falls to 2.17-2.28, so B→A is left at about 0.9 byte (derived). Test 11 is about this price.
- **Prediction.** Supported was given 0.80, and "weaker bursts in at least 10 of 12" 0.85; both came true. The network-to-network spread of B is smaller here (sd 0.17 Hz) than in tests 7 and 8 (about 0.5 Hz).
- Before the 48 runs the program repeated the exploratory network of seed 1 exactly at 1 and 8 s.
- Not seen: sd comes from frozen copies at the four times. The learning network is not recorded, so a burst during training or before 1 s would be missed.
- Not tested: a network in which all 14 levels are built, more than one input per cell and level, more than 32 s, noise, several stored pairs. The weight was set by hand for this depth; in the exploratory runs the same setting burst at first at 16 levels.

The verdict and every number above were recomputed from the raw runs by a second reader.

Raw numbers: `data/depth_test10.json.gz` (verdict and all 48 runs).

## Test 11: a stored pair under 400 single cues (2026-12-27, study commit `0dd88eda`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** 12 of 12 protected networks pass, none of the 24 protected and unpaired networks has an sd above 1 Hz, and no unpaired network learned the pair. The cues were a real challenge: the present rule lost at least
81 % of the A-B byte in 12 of 12 networks. 12 of 12 shows a pass rate above 0.78 (one-sided 95 %) for networks of this small model (5,184 cells with the learned input of 14 levels).

The new rule changes a synapse at full speed only if the trace of its partner cell is at least 1.0, so after at least two recent spikes; otherwise at a hundredth of that speed. Its ceiling is 4 bytes instead of 5. These values were chosen in
exploratory scans on seeds 1 and 2.

The single cues went to A, B, C and D in random order, 100 to each, with plasticity on. "After" is the mean of the readouts at 1, 8, 16 and 32 s after them, given as mean and range over 12 networks.

| | protected, trained | protected, after | present rule, trained | present rule, after | unpaired, after |
|---|---|---|---|---|---|
| A-B byte, both directions | 3.50 (3.39 to 3.57) | 3.04 (2.94 to 3.09) | 3.55 (3.48 to 3.58) | 0.64 (0.58 to 0.67) | 0.12 (0.10 to 0.14) |
| share of it kept (limit 70 %) | | 86 to 87 % | | 17 to 19 % | |
| B (Hz; limit 2) | 2.87 (2.45 to 3.20) | 2.69 (2.35 to 3.09) | 2.74 (2.34 to 3.10) | 0.46 (0.21 to 0.82) | 0.14 (0.03 to 0.33) |
| D (Hz) | 0.05 (-0.24 to 0.46) | 0.06 (-0.07 to 0.34) | 0.04 (-0.29 to 0.31) | 0.45 (0.24 to 0.76) | 0.09 (-0.12 to 0.28) |
| C-D byte | below 0.01 | 0.11 (0.09 to 0.12) | 0.04 (0.03 to 0.05) | 0.65 (0.62 to 0.70) | 0.12 (0.11 to 0.13) |
| in-group byte | 3.47 (3.37 to 3.52) | 3.95 (3.95 to 3.95) | 3.56 (3.54 to 3.58) | 3.66 (3.64 to 3.68) | 3.94 (3.93 to 3.95) |
| largest sd in one readout (Hz; limit 1) | 0.59 | 0.84 | 0.65 | 0.76 | 0.78 |

- **The pair is remembered and stays specific.** Under the present rule the paired A-B link and the never paired C-D link end alike (0.64 and 0.65 byte), and B is no higher than D (0.46 and 0.45 Hz). Under the new rule the A-B byte is still about 28 times the C-D byte.
- **It is slower forgetting, not permanent memory.** The pair lost 13 to 14 % in 400 cues, and links that were never paired rose from below 0.01 to about 0.11 byte. How this goes on after many more cues was not tested.
- **A protected network still learns (reported only).** After everything else 60 rounds of C+D, A and B alone brought the C-D byte to 3.34-3.59 in 12 of 12 networks, and D to 3.11 Hz (2.43 to 3.51). The first pair was still there: A-B byte 2.66-2.81, about 9 % less than before this training, and B 2.45 Hz (1.95 to 2.92; below 2 Hz in one network).
  So two pairs can be stored at once in this model. This was one readout, 1 s after the training, and no limit was set for it.
- **The margin to bursts shrinks.** The in-group bytes go to 3.95 of at most 4 under single cues, the largest sd is 0.84 Hz after them and 0.95 Hz after the second pair (limit 1). More stored pairs may need more inhibition.
- **Prediction.** Supported was given 0.70 and the second pair 0.70; both came true.
- **Which part does the work?** The rule and its ceiling (4 instead of 5 bytes) changed together, so the test cannot say. By the form of the rule a lower ceiling alone should not protect the pair, because the present rule moves every link towards c times the partner's trace at full speed (derived, not run).
- The run was stopped once by a time limit after 27 finished networks and went on from the same commit; the unfinished networks were started again, as the rules allow. Before the 48 runs the program repeated two exploratory networks exactly.
- Not seen: sd comes from frozen copies. The learning network is not recorded, so a burst during training or during the 240 s of single cues would be missed.
- Not tested: a network in which all levels are built, unequal numbers of cues, cues to three groups or to wrong pairs, noise, more than 400 cues.

The verdict and every number of this section were recomputed from the raw runs by a second reader.

Raw numbers: `data/depth_test11.json.gz`.

## Test 12: all 14 levels built (2026-12-28, study commit `f814eda6`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** The three paired networks miss no limit, and the unpaired network is quiet and did not learn the pair. Each network has 1,327,104 cells and 27.1 million synapses, 18 million of them plastic. 3 of 3 shows a pass rate above
0.37 (one-sided 95 %), and the three networks are nearly alike.

| | paired 95 | paired 96 | paired 97 | unpaired 95 | old inhibition 95 (reported only) |
|---|---|---|---|---|---|
| B at 1, 8, 32 s (Hz; limit 2 for the mean) | 2.91, 2.95, 2.93 | 2.94, 2.96, 2.94 | 2.97, 2.92, 2.94 | 0.08, 0.08, 0.06 | -2.22, 2.89, 2.84 |
| D at 1, 8, 32 s (Hz) | 0.07, 0.01, 0.09 | 0.07, 0.02, 0.05 | 0.09, 0.03, 0.08 | 0.10, 0.05, 0.07 | 0.05, 0.08, 0.07 |
| sd before learning (Hz) | 0.16 | 0.16 | 0.17 | 0.16 | 1.97 |
| sd at 1, 8, 32 s (Hz; limit 1) | 0.04, 0.03, 0.04 | 0.04, 0.03, 0.04 | 0.04, 0.03, 0.03 | 0.04, 0.04, 0.04 | 3.91, 0.09, 0.05 |
| lower bound of the gain at 32 s (Hz; limit 0) | 2.66 | 2.79 | 2.86 | | |
| in-group byte at 32 s | 3.55 | 3.55 | 3.55 | 3.72 | 3.36 |
| A-B byte at 32 s | 3.54 | 3.54 | 3.54 | 0.08 | 3.29 |
| C-D byte at 32 s | 0.04 | 0.04 | 0.04 | 0.08 | 0.05 |

- **The full networks are far quieter than the small model.** Their largest sd after learning is 0.04 Hz, against 0.59 to 0.71 Hz for the paired networks of test 10. B is about the same (2.93 to 2.95 Hz here, 2.93 Hz on average there).
- **The old inhibition bursts at first at this size too** (one network): sd 3.91 Hz at 1 s, 0.09 Hz at 8 s. The burst is in groups A and B (7.7 and 7.8 Hz, against 0.1 Hz or less in C and D). The A-B byte fell by 0.14 from 1 to 32 s and the in-group byte by 0.07. The small model showed the same burst and
  the same calming in test 10, so its warning about bursts held here, although its sd in quiet networks is much larger.
- **The weights hold.** From 1 to 32 s no in-group, A-B, A→B, C-D or cross mean of a paired or unpaired network moved by more than 0.0002 byte.
- **Prediction.** Supported was given 0.80. B, the in-group byte and the sd lie in the ranges expected. That the old inhibition would burst at 1 s was given 0.5; it did.
- The runs were stopped by time limits several times and went on from their saves, as the amendment allows. No run lost spikes or had a voltage that is not finite, and none was repeated with a larger share.
- Not seen: sd comes from frozen copies at the three times. The learning network is not recorded, so a burst during training or before 1 s would be missed.
- Not tested: other genomes, more than one learned input per cell and level at this size, noise, several stored pairs, more than 32 s, and single cues after learning, which erase the pair under this rule (tests 9 to 11). It is no step to a billion plastic synapses by itself.

The verdict and every number of the table were recomputed from the raw runs by a second reader.

Raw numbers: `data/depth_test12.json.gz` (verdict and all five runs).

## Test 13: 57 inputs per cell and level in the small model (2026-12-27, study commit `6de0d2ba`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** 12 of 12 paired networks pass, none of the 24 paired and unpaired networks has an sd above 1 Hz, and no unpaired network learned the pair. 12 of 12 shows a pass rate above 0.78 (one-sided 95 %) for networks of this small model:
5,184 cells with the learned input of 14 levels, 57 inputs per cell and level, 3.9 million plastic synapses. By the rules it allows a test with 57 inputs and all levels built to be written only if test 12 is supported too, which it is. It is no evidence about size.

Setting (`genomes/HK57.json`): that of test 10 (0.45 nS E→PV, 167 pA for PV) with three changes: 57 inputs per cell and level, each 1/57 as strong; a PV current drawn for each cell between 75 and 125 % of 167 pA; a ceiling c of 5.5 bytes instead of 5. Of the last two, only the need for the
spread was tested.

| Over 12 networks | paired | unpaired | untrained | even (no spread of the PV current) |
|---|---|---|---|---|
| B, mean of four times (Hz) | 2.69 (2.40 to 2.93; limit 2) | -0.25 to 0.35 | -0.13 to 0.10 | 0.67 to 5.21 |
| D, mean of four times (Hz) | -0.32 to 0.35 | -0.08 to 0.29 | -0.11 to 0.18 | -2.14 to 2.27 |
| largest sd of a network (Hz) | 0.69 to 0.94 (limit 1) | 0.76 to 0.94 (limit 1) | 0.36 to 0.41 | 11.1 to 11.9 |
| in-group byte at 32 s | 2.92 to 3.07 | 3.12 to 3.31 | below 0.01 | 2.90 to 3.02 |
| A-B byte at 32 s | 2.90 to 3.08 | 0.08 to 0.11 | below 0.01 | 2.78 to 3.02 |
| C-D byte at 32 s | 0.06 to 0.08 | 0.09 to 0.11 | below 0.01 | 0.16 to 1.49 |

- **The margin to bursts is thin.** The largest sd in one readout is 0.94 Hz in both arms, against 0.71 and 0.75 Hz in test 10 with one input per level. Above 0.90 Hz are 5 of the 12 unpaired networks and 1 of the 12 paired ones. Single readouts of B in paired networks lie between 2.05 and 3.71 Hz.
- **The spread of the PV current is needed at this setting, by the rule fixed for this question.** All 12 networks without it burst. The bursts weaken, but unlike those of the old inhibition in test 10 none ended within 32 s: all 12 are above 1 Hz at each of the four times, with a median sd of 11.5, 9.8, 9.1 and 6.6 Hz.
  The bursts also rewrite the weights: links between groups that were never paired rise up to 1.6 bytes, and the A-B mean of a network moves by up to 0.97 byte. B and D of these networks are read during bursts and mean nothing.
- **The weights hold** in the two arms with spread. From 1 to 32 s no in-group, A-B, A→B, C-D or cross mean moved at all: in the frozen copies no spike outside cues opened the gate of the rule, which needs two close spikes of a cell, so there was nothing to update (inferred). The test shows stability in quiet, not under activity.
- **The price stays, as expected.** 20 cues to B alone take the A→B byte from about 3.0 to 0.65-0.76, and B to -0.22 to 1.03 Hz. 60 cues to A alone leave A→B at 2.92 to 3.09, but the mean of both directions falls to 1.77-1.87, so B→A is left at 0.61 to 0.69 byte (derived).
- **Prediction.** Supported was given 0.60, and "even" above 1 Hz in at least 10 of 12 networks 0.90; both came true. B and the largest sd lie in the ranges expected, except one network with a largest sd of 0.692 Hz, just below its range. The A-B byte was expected at about 2.95; it is 3.00 on average.
- Before the 48 runs the program repeated the exploratory network with 55 inputs exactly, before learning and at 1 and 8 s. The job was stopped once by a time limit after 28 finished networks and went on from the same commit; the unfinished networks were started again, as the rules allow.
- Not seen: sd comes from frozen copies at the four times. The learning network is not recorded.
- Not tested: a network with all levels built. Cells of the small model share far more input than those of the full network (SPEC_DEPTH.md, limits of test 13), so neither its sd nor its B can be carried over. Also not tested: noise, several stored pairs, more than 32 s, and whether a network of a billion plastic synapses fits the memory and the time at hand.
- The rule of test 11, which protects a pair, was not tested at 57 inputs. As it stands it failed in two exploratory networks at 55 (`exploratory/README.md`: B about 1 Hz). So quiet and recall are shown here only for the rule under which single cues erase the pair.

The verdict and every number of this section were recomputed from the raw runs by a second reader.

Raw numbers: `data/depth_test13.json.gz` (verdict and all 48 runs).

## Test 14: a billion plastic synapses, all 14 levels built (2026-12-29, study commit `95987fae`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** The three paired networks miss no limit, and the unpaired network is quiet and did not learn the pair. Each network has 1,327,104 cells and 1,018,036,224 synapses, 1,008,599,040 of them plastic, grown from a genome of 505 bytes. 3 of 3 shows a pass rate above
0.37 (one-sided 95 %), and the three networks are nearly alike.

| | paired 113 | paired 114 | paired 115 | unpaired 113 | even 113 (no spread of the PV current; reported only) |
|---|---|---|---|---|---|
| B at 1, 8, 32 s (Hz; limit 2 for the mean) | 2.64, 2.60, 2.63 | 2.65, 2.60, 2.63 | 2.63, 2.61, 2.59 | 0.07, 0.05, 0.06 | -0.52, 9.27, 5.17 |
| D at 1, 8, 32 s (Hz) | 0.03, 0.01, 0.05 | -0.01, 0.08, 0.07 | 0.05, 0.07, 0.05 | 0.05, 0.12, 0.04 | -0.73, -4.08, -2.64 |
| sd before learning (Hz) | 0.02 | 0.02 | 0.02 | 0.02 | 0.16 |
| sd at 1, 8, 32 s (Hz; limit 1) | 0.05, 0.05, 0.05 | 0.05, 0.05, 0.05 | 0.05, 0.05, 0.05 | 0.05, 0.05, 0.05 | 10.81, 9.90, 8.85 |
| lower bound of the gain at 32 s (Hz; limit 0) | 2.51 | 2.43 | 2.44 | | |
| in-group byte at 32 s | 3.00 | 3.00 | 3.00 | 3.16 | 2.97 |
| A-B byte at 32 s | 3.00 | 2.99 | 2.99 | 0.10 | 2.83 |
| C-D byte at 32 s | 0.07 | 0.07 | 0.07 | 0.10 | 0.13 |
| peak GPU memory allocated by JAX (GB) | 5.38 | 5.36 | 5.37 | 5.36 | 5.35 |

- **What the number of synapses does and does not mean.** Each plastic synapse is 1/57 as strong as in test 12, so the total learned input of a cell is about the same. The network stores one pair, like that of test 12. The test shows that learning, quiet and recall survive at this number of synapses on one GPU; it does not show that more synapses store more. What tells the paired from the unpaired network is the A-B link (3.00 against 0.10 bytes), about 34 million synapses or one plastic synapse in 30; the in-group synapses grow in both.
- **Without the spread of the PV current the one network tested burst at all three times; with it none of four did.** By the rule fixed for this question the spread is therefore called needed at this size, but this is one network, and no other cure was tried. The network differed already before learning (sd 0.16 against 0.02 Hz). Its weights changed while it burst (that the bursts caused this is inferred): from 1 to 32 s the A-B byte fell from 3.72 to 2.83, and the cross level, between groups never paired, rose from 0.18 to 0.55. B and D of this network are read during bursts and mean nothing.
- **The small model agrees on the bursts and on B.** No tolerance for this agreement was fixed before. In test 13 its networks without the spread had an sd of 11.1 to 11.9 Hz at their largest, and B of the paired ones was 2.69 Hz on average (here 2.61 to 2.63). In quiet networks its sd is again much larger than that of the full network (up to 0.94 against 0.05 Hz).
- **No burst during learning either.** The rates of the learning network itself were kept in windows of 50 ms. During the cues the groups not being cued stayed at or below 4.8 Hz in the paired networks and 7.7 Hz in the unpaired one; in "even" they reached 17.2 Hz (read after the runs, no limit set). In the paired networks no group was above 5.4 Hz in a window after the last cue, and from 1 to 32 s all stayed between 4.3 and 4.8 Hz. Bursts shorter than a window that leave its mean unchanged would not show.
- **The weights hold.** From 1 to 32 s no in-group, A-B, A→B, C-D or cross mean of a paired or unpaired network moved by more than 1e-6 byte. As in test 13, no spike outside cues opened the gate of the rule (inferred), so this shows stability in quiet, not under activity.
- **Prediction.** Supported was given 0.75, and an sd of "even" above 1 Hz at 1 s 0.75; both came true. B, the in-group byte, the sd and the peak of memory lie in the ranges expected. The computing time does not: about 5 h per network, not 3.
- The runs were stopped by time limits many times and went on from their saves, as the rules allow. No run lost spikes or had a voltage that is not finite, and none was repeated.
- Not tested: other genomes, noise, several stored pairs, more than 32 s, and single cues after learning, which erase the pair under this rule (tests 9 to 11). No setting of the protecting rule is ready for a test at 57 inputs (`exploratory/README.md`).

A second reader recomputed the verdict and the table from the raw runs without the study's code; all numbers matched. The rates during the cues were added afterwards and were not part of that check.

Raw numbers: `data/depth_test14.json.gz` (verdict and all five runs).
