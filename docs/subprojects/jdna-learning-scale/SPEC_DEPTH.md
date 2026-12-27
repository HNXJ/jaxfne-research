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
