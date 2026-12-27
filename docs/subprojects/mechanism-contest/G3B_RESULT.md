# Harder tasks: the resting rates say little, but the solver raises too many false alarms

Scored once on 2026-12-26 by the frozen plan [G3B_SPEC.md](G3B_SPEC.md). No agent took part.

**Result: fail.** Three of four criteria were met. H4 was not: the solver called 28 of 120 unchanged pairs changed (0.23, 95 % interval 0.17 to 0.32), and the plan asks for an upper bound below 0.25, which allows at most 20. In the words of the plan, a change of input alone is taken for a change of the circuit. A pass needed all four, so no pilot with agents follows from this run.

| | Criterion | Found | Met |
|---|---|---|---|
| H1 | at most 5 % of the pairs dropped, at most 10 % of any answer | training 5 of 1,120 (0.4 %), test 4 of 600 (0.7 %); at most 3 of 160 and 2 of 80 of one answer | yes |
| H2 | resting rates alone: upper bound of the share right below 0.19 (chance 0.143) | 176 of 1,085 (0.162), upper bound 0.185; control on the unadjusted pairs of G2: 0.71, above 0.40 | yes |
| H3 | all statistics, six mechanisms at size 1.4: lower bound above 0.40 | 223 of 236 (0.94), lower bound 0.91 | yes |
| H4 | all statistics, unchanged pairs called changed: upper bound below 0.25 | 28 of 120 (0.23), upper bound 0.32 | **no** |

## What each solver sees and gets right

Test pairs. The solver chooses among seven answers, so a guess is right in 0.14.

| Solver | Size 1.2 | Size 1.4 | Unchanged pairs called changed |
|---|---|---|---|
| R: resting rates | 28 of 240 (0.12) | 30 of 236 (0.13) | 88 of 120 (0.73) |
| V: all mean rates | 83 of 240 (0.35) | 149 of 236 (0.63) | 61 of 120 (0.51) |
| F: all 250 statistics | 166 of 240 (0.69) | 223 of 236 (0.94) | 28 of 120 (0.23) |
| X: resting rates and the true inputs | 141 of 240 (0.59) | 152 of 236 (0.64) | 3 of 120 (0.03) |
| *For comparison: all statistics, rates not adjusted ([G2B_RESULT.md](G2B_RESULT.md), other circuits)* | *200 of 240 (0.83)* | *226 of 240 (0.94)* | *1 of 120 (0.01)* |

- **The construction works within the limit set.** On the test pairs, too, the resting rates name the mechanism no better than a guess.
- **More than mean rates is needed.** F is right in 0.35 (size 1.2) and 0.31 (size 1.4) more of the pairs than V.
- **Large changes are named as often as in G2; small changes and unchanged pairs less often.** The comparison is indicative only: G2 had other circuits, no change of input, and training sizes up to 1.6 instead of 1.45. Weakest at size 1.2 is `b_pA` (20 of 40).
- **The changed input is visible in the data.** The statistics of F predict the change of the two inputs on the test pairs with R² 0.90 (E) and 0.93 (I).
- **One prediction was wrong.** X was expected at about 0.56 and 0.85; it reached 0.59 and 0.64. Its recall of `w_ei` and `w_ee` was even lower at the larger size. This was not examined. X rarely calls an unchanged pair changed, so exact knowledge of the inputs might remove most false alarms; F with the true inputs was not run.

## What changes the number of false alarms

Exploratory: made after the verdict, on the training pairs only (`code/g3b_false_alarms.py`), each circuit judged by a network that was not trained on it. The penalty had been chosen on these same circuits and was not chosen again for the smaller sets, so the numbers are a little optimistic and the gain from more circuits may look steeper than it is. Nothing here changes the verdict.

| Circuits used for training | Unchanged pairs called changed | Mechanism named, sizes 1.25 to 1.45 |
|---|---|---|
| 40 | 73 of 160 (0.46) | 341 of 506 (0.67) |
| 80 | 58 of 160 (0.36) | 398 of 506 (0.79) |
| 128 | 32 of 160 (0.20) | 440 of 506 (0.87) |

Both numbers still improve at the largest training set, so the number of training circuits still limits this solver. Whether another solver would do better was not tested. Of the 32 false alarms, 20 were called `b_pA`.

The solver answers with the most probable class. If it instead said "none" whenever that has a probability of at least 0.2, the false alarms would fall to 14 of 160 (0.09) and the mechanism would still be named in 419 of 506 (0.83) of the larger changes; at sizes 1.1 to 1.25 it would fall from 254 to 217 of 449. The value 0.2 is the best looking of five that were tried, so these numbers are optimistic. They say that a stricter rule may pass, not that it does.

## Limits

- The test pairs are used up. A new rule or a larger training set can only be judged on new ones.
- The network often stopped at its limit of 400 iterations before it had converged, as in the earlier runs. The frozen scoring was run with warnings off, so how often is not recorded for it; in the exploratory run it was all 15 fits (warnings on the console, seen again when a reviewer repeated it).
- One network with one random start was used. The spread between starts was not measured.
- Seven of the 596 accepted test pairs are strongly synchronous in state B (variance over mean of the count of E spikes in 5 ms above 5; the largest is 39, against at most 3.6 in state A). All are at size 1.4: four increases of `w_ee`, two decreases of `w_ie`, one decrease of `w_ei`. They are too few to explain H3. In the training set it is 22 of 1,115 pairs, at sizes from 1.14.
- All four dropped test pairs are at size 1.4 (two of `w_ee`, two of `w_ei`), so H3 is scored on 236 of 240 pairs.
- In one dropped test pair the adjustment failed outright: the excitatory rate ended about 8 times away from its target.
- An untrained agent is not this solver. The result says nothing about how agents would do.

## What could follow

*HN approved the second attempt on 2026-12-26; it passed on 2026-12-27 ([G3C_RESULT.md](G3C_RESULT.md)).*

The plan stops here. A second attempt would be a new plan with the same thresholds: add the used test pairs to the training set, fix the penalty and the rule for "none" on training pairs before any new pair is simulated, and judge H3 and H4 on 600 new pairs. It would also have to say on which training pairs H2 is judged. The added pairs have exactly the sizes 1.2 and 1.4, so the training set would lean towards the sizes that are tested; the new plan would have to weigh that. It needs about 7 GPU hours at the pace of this run and no tokens. Whether to make it is HN's decision, and so is any run with agents.

## Files

`results/g3b.json` (scores, drops and shifts by answer and size, versions of the scoring code), `results/g3b_false_alarms.json`. The pairs were simulated with the code of commit `d6fe54d4`; the raw data are not in the repository.
