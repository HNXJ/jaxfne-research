# Harder tasks, second attempt: pass

Scored once on 2026-12-27 by the frozen plan [G3C_SPEC.md](G3C_SPEC.md), on 600 new pairs. No agent took part.

**Result: pass.** When the resting rates say nothing about the answer, a trained solver can still name the changed mechanism, and it recognises most unchanged circuits although their background input was changed.

| | Criterion, on the new pairs | Found | Met |
|---|---|---|---|
| H1 | at most 5 % of the pairs dropped, at most 10 % of any answer | 3 of 600 (0.5 %), all `w_ee` (3 of 80) | yes |
| H2 | resting rates alone, a choice among six mechanisms: lower bound of the share right not above 0.167 | 79 of 477 (0.166), lower bound 0.135 | yes |
| H3 | all statistics, six mechanisms at size 1.4: lower bound above 0.40 | 224 of 237 (0.945), lower bound 0.908 | yes |
| H4 | all statistics, unchanged pairs called changed: upper bound below 0.25 | 9 of 120 (0.075), upper bound 0.136 | yes |

## What each solver gets right

| Solver | Size 1.2 | Size 1.4 | Unchanged pairs called changed |
|---|---|---|---|
| R: resting rates | 0 of 240 | 0 of 237 | 0 of 120 |
| V: all mean rates | 97 of 240 (0.40) | 134 of 237 (0.57) | 5 of 120 (0.04) |
| F: all 250 statistics | 183 of 240 (0.76) | 224 of 237 (0.95) | 9 of 120 (0.08) |
| X: resting rates and the true inputs | 160 of 240 (0.67) | 165 of 237 (0.70) | 11 of 120 (0.09) |

R answers "none" to every pair, because its rule for "none" is easily met when nothing can be seen; H2 therefore asks it for a mechanism.

- **Mean rates are not enough.** F is right in 0.36 (size 1.2) and 0.38 (size 1.4) more of the pairs than V.
- **The weakest mechanism is `b_pA`.** F names it in 17 of 40 pairs at size 1.2 and 33 of 40 at 1.4; four of its nine false alarms are `b_pA`. The others are named in 28 to 37 of 40 at size 1.2 and in at least 38 of 40 at 1.4 (`w_ee`: 36 of 37).
- **Small changes are sometimes missed.** F calls 30 of 240 changed pairs "none" at size 1.2, and 7 of 237 at 1.4.
- **The rule for "none" was needed for H4.** With the most probable answer instead, F would have had 21 false alarms (upper bound 0.253, limit 0.25). The rule, and not only the larger training set, makes the difference between narrowly missing and clearly meeting the limit.
- **Rule and mean of networks held up.** The share of false alarms expected from the training pairs was 0.09; the single networks give 10 to 12 of 120.

## Limits

- This is the second attempt. The first ([G3B_RESULT.md](G3B_RESULT.md)) failed on H4; the solver was then changed and judged on pairs that nothing had been fitted to. The limits of H1, H3 and H4 are unchanged; H2 has a new form (G3C_SPEC.md).
- H2 cannot exclude a small leak: its upper bound is 0.20.
- Training pairs at exactly 1.2 and 1.4 were added, so the scores may be better at these sizes than between them.
- 15 of the 597 accepted pairs are strongly synchronous in state B (variance over mean of the count of E spikes in 5 ms above 5): nine increases or decreases of `w_ee`, three of `w_ei`, three of `w_ie`. They are too few to explain H3.
- The solver learned from 1,711 labelled pairs what changed inputs do. The result does not show that an untrained agent can solve these tasks, nor that the mechanism can be told apart from every other change of input, nor that anything of this holds in animals.

## What follows

The plan allows one thing: a plan for a second pilot with agents, with its acceptable range and cost, put to HN. No agent runs before HN decides. The 600 pairs are used up as a test set; tasks for agents need new circuits.

## Files

`results/g3c_rule.json` (penalty and rule, fixed before the pairs existed), `results/g3c.json`. The pairs were simulated and scored with the code of commit `525eb330`; the raw data are not in the repository.
