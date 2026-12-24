# Gate G2, second run: pass

2026-12-23. Criteria: [G2B_SPEC.md](G2B_SPEC.md), committed as `062e421e` before any circuit of the test or sham set was simulated; `e2f277dc` corrected numbers in its explanation, not the criteria. Scored once: [g2b_result.json](results/g2b_result.json). jaxfne `bdbec1f4`. The criteria are drafts, not signed by the owner.

**This is the second attempt.** The [first](G2_RESULT.md) failed on false alarms. The delay was then taken off the list, so this pass is about six mechanisms, not seven.

| | Criterion | Result | |
|---|---|---|---|
| B1 | right answers at least 0.60 | size 1.4: 226 of 240, 0.94 (0.90 to 0.96); size 1.2: 200 of 240, 0.83 (0.78 to 0.88) | met |
| B2 | lower bound of every recall above 0.25 | lowest: excitation onto excitatory cells at 1.2, 30 of 40, bound 0.60 | met |
| B3 | upper bound of false alarms below 0.25 | 1 of 120, upper bound 0.05 | met |
| B4 | shuffled changes below 0.25 | 0.13 and 0.09 | met |
| B5 | nominal label of sham pairs below 0.20 | 1 of 240; 5 of 240 called changed at all | met |

- Brier score 0.08 at size 1.4 and 0.23 at 1.2; the best constant answer gives 0.83.
- The most frequent mistake at size 1.4 is to call a change of excitation onto excitatory cells one of inhibition onto them (7 of 40). At size 1.2, adaptation is most often missed (6 of 40 called unchanged).

**Meaning.** In these simulated circuits, an ordinary classifier finds which of six parameters was multiplied or divided by 1.2 or 1.4. The two states had the same wiring, the same recorded cells (125 of 400) and the same other parameters, and each was recorded for 22 s with current steps into each class. The solver was trained on 1,120 labelled pairs from the same family of circuits; a contestant without such training may do worse.

**What the pass leaves out.** "No change" now means "none of the six". When the second solver was given the 80 delay-changed pairs of the first test set after the verdict, it called 77 of them unchanged. The false alarms fell because the question was narrowed, not because a change of the delay became visible.

**Difficulty.** At size 1.4 the reference solver leaves little room above it. Whether the tasks must be harder is decided by the pilot with agents (gate G3).

## Review

A reviewer who did not write the code recomputed every number of both runs from the saved statistics, and could not refute the pass. No circuit was simulated again.

- Five other random starts of the solver give 225 to 230 right at size 1.4, 197 to 205 at 1.2, and 1 to 4 false alarms: all would pass.
- B4 has a looser limit than in the first run (0.25, was 0.20); the result meets the old one too.
- **B5 is weak**: a nominal label can only be named in a pair that is called changed, and only 5 were. A direct search for a leak found none: classifiers trained on the nominal labels inside the sham set reached 0.18 and 0.20 (a constant answer gives 0.17), and a classifier that sees only the state before the change reached 0.16 (constant 0.20). Later gates use this search instead of B5.
- That the criteria came before the data rests on commit and file times of one machine. The commits named here and in [the first result](G2_RESULT.md) (`d5340d3d`, `062e421e`, `e2f277dc`) are local and not published: this folder was published as one commit after the review. The hashes of the code in the second result file match the files here; the first run used an earlier `g2_run.py`. Later gates publish the criteria first.

The statistics of all pairs (114 files) are kept outside the repository; [their hashes](results/g2_data_sha256.txt) are here, `code/g2_run.py` generated the 39 files of the second run, and its earlier version the 75 of the first.
