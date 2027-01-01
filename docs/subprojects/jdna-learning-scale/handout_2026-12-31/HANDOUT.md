# Handout: learning at scale of JDNA circuits (session jaxfne-dev-automata, 2026-12-31)

Temporary branch, not for merging. It starts at `0af38353`, the commit that fixed the rules of test 15.

## Where things stand

- **Tests 10 to 14 are closed and in `dev`** (`af72e846`, gate passed on that commit: 427 passed, 1 skipped). Test 14: 1.01 billion plastic synapses learn one pair, 3 of 3 paired networks, 5.4 GB of GPU memory allocated by JAX; recomputed by a second reader.
- **Test 15 is paused, not finished.** Question: does the pair survive 400 single cues with the protecting rule? Rules: `docs/subprojects/jdna-learning-scale/SPEC_DEPTH.md`, "Test 15". Program: `hold.py`. Both are on `_temp_jdna_depth` at `0af38353`, not in `dev`.
- Nothing of this session is running.

## Test 15 so far

Reported by the runs themselves; the verdict program has not been run and nobody has recomputed these numbers.

| Network | State | A-B byte trained, 1 s and 32 s after 400 single cues | B (Hz) at these times | sd (Hz), largest |
|---|---|---|---|---|
| paired 116 | finished | 3.311, 3.260, 3.260 (98.5 % kept) | 3.26, 3.26, 3.28 | 0.06 |
| onerate 116 | finished | 2.242, 0.338, 0.338 (15 % kept) | 1.35, 0.16, 0.21 | 0.04 |
| unpaired 116 | finished | 0.003, 0.011, 0.011 | -0.06, 0.02, -0.02 | 0.06 |
| paired 117 | paused after the 400 cues, in the readout "after_1" | 3.301, not read, not read | 3.29 | 0.06 |
| paired 118 | not started | | | |

No run has lost spikes or has a voltage that is not finite. There is no verdict: with the three finished networks as they are, it depends on paired 117 and 118.
`test15_runs_so_far.json.gz` beside this file holds the records of the three finished runs and the unfinished one (readouts before and after training).

## To go on

1. Keep the study at `0af38353` and jaxfne at `15b67353`, both without uncommitted changes. `hold.py` refuses a save from other commits, and the verdict refuses runs of different commits. The checks before the runs passed for exactly this pair.
2. Continue with the same command for each network, in this order; it goes on from its save, and exit code 75 means "time used up, start it again":

   ```
   python hold.py run paired 117 --dir <runs> --budget 4900
   python hold.py run paired 118 --dir <runs> --budget 4900
   ```

   `PYTHONPATH` is the jaxfne checkout, `JDNA_CONTEST_CODE` is `docs/subprojects/jdna-contest/code`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`. Needs: 24 GB of memory, 2 processors, 5 GB of GPU memory (measured peak 4.26).
   About 7 hours per network alone on the GPU, two to three times as long beside another GPU job. Rounds of 15 minutes are too short when the GPU is shared: one step between two saves can take longer.
   The saves are on the machine of the runs, not in this repository. If the save of paired 117 is lost, move its files aside and start it from the beginning.
3. When all five are finished: `python hold.py verdict <runs> --out verdict.json`. Do not look for a reason to drop or repeat a finished run.
4. Write the result into `RESULTS_DEPTH.md`, `README.md` and `PROVENANCE.md` (rules `ce7b3bae`, after the review `0af38353`), with `data/depth_test15.json.gz`. Have it recomputed from the raw runs by someone else.
5. Merge `dev` into `_temp_jdna_depth` (it was 155 commits behind, and a trial merge had no conflict), run `scripts/project_check.py`, then fast-forward `dev`.

## Words to keep straight

- It is one pair in a large network. More synapses have not been shown to store more.
- onerate against paired 116 is one network against one. It shows that the lower ceiling alone does not keep the pair; it does not show which part of the condition matters.
- onerate learned a weaker link and recalled weakly from the start (B 1.35 Hz), so compare shares of the link, not answers.
- Never a model of a brain.

## Other items

- **Mechanism contest** (`MECHANISM-CONTEST-G3`): the pilot is on hold by HN (2026-12-27) and must not be started. The steps without agents (G0 and G1) are open.
- After test 15: capacity (a second pair beside the first), noise, and sensory input are untested at this size.
