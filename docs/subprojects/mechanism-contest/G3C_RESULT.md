# Harder tasks, second attempt: pass

Scored once on 2026-12-27 by the frozen plan [G3C_SPEC.md](G3C_SPEC.md), on 600 new pairs. No agent took part.

This is the second attempt. The first ([G3B_RESULT.md](G3B_RESULT.md)) failed because the solver called 28 of 120 unchanged pairs changed. For this one the used test pairs were added to the training set, five networks were averaged and trained longer, and a rule for "none" was fixed on training pairs before the new pairs existed.

**Result: pass.** When a change of background input hides the answer in the resting rates, a trained solver can still name which of six mechanisms changed (0.95 of the pairs at size 1.4, 0.76 at 1.2), and it recognises 111 of 120 circuits in which only the input changed.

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

R gives "none" at least its threshold of 0.10 in every pair, so it always answers "none", and its 0 false alarms mean nothing. H2 therefore asks it for a mechanism. Choosing among the six mechanisms without "none", F is right in 441 of 477 changed pairs (0.92), X in 332 (0.70), V in 311 (0.65) and R in 79 (0.17). The penalty and threshold of X lie at the ends of what was tried, so X may be better than shown; no criterion uses it. All networks converged. The recalls of R, V and X are in `results/g3c.json`.

| Solver | Changed pairs called "none", size 1.2 and 1.4 | False alarms name | False alarms of single networks | False alarms without the rule |
|---|---|---|---|---|
| R | 240 of 240, 237 of 237 | | 0 | 18 of 120 |
| V | 72, 40 | `w_ei` 2, `w_ee`, `w_ie` and `w_ii` 1 each | 5 to 10 | 46 |
| F | 30, 7 | `b_pA` 4, `w_ee` 2, `tau_i_ms` 2, `w_ei` 1 | 10 to 12 | 21 |
| X | 8, 0 | `b_pA` 7, `w_ei` 2, `tau_i_ms` 2 | 8 to 12 | 6 |

- **Statistics beyond mean rates add much.** F is right in 0.36 (size 1.2) and 0.38 (size 1.4) more of the pairs than V.
- **The weakest mechanism is `b_pA`.** F names it in 17 of 40 pairs at size 1.2 and 33 of 40 at 1.4; four of its nine false alarms are `b_pA`. The others are named in 28 to 37 of 40 at size 1.2 and in at least 38 of 40 at 1.4 (`w_ee`: 36 of 37).
- **Small changes are sometimes missed.** F calls 30 of 240 changed pairs "none" at size 1.2, and 7 of 237 at 1.4.
- **The rule for "none" was needed.** With the most probable answer instead, this solver would have had 21 false alarms and failed H4 narrowly (upper bound 0.253, limit 0.25). How much each of the other changes helped was not tested.
- **The estimate from the training pairs held.** It was 0.09 false alarms; the new pairs gave 0.075. Single networks give 10 to 12 of 120, the mean of five gives 9.
- **The changed input is visible in the data.** The statistics of F predict the change of the two inputs with R² 0.89 (E) and 0.94 (I).

## Limits

- The solver was changed after the first attempt had failed, and judged on pairs that nothing had been fitted to. The limits of H1, H3 and H4 are unchanged; H2 has a new form (G3C_SPEC.md).
- The pass does not mean that the solver ignores the input: it can use the traces of the input in the statistics. It also knew from training how often pairs are unchanged; an agent would have to be told or find out.
- H2 cannot exclude a small leak: its upper bound is 0.20.
- Training pairs at exactly 1.2 and 1.4 were added, so the scores may be better at these sizes than between them. On training pairs with spread sizes, judged by networks that had not seen the circuit, F named the mechanism in 248 of 449 (0.55, sizes 1.1 to 1.25) and 447 of 506 (0.88, sizes 1.25 to 1.45); at exactly 1.2 and 1.4 the same networks reached 0.69 and 0.91.
- 15 of the 597 accepted pairs are strongly synchronous in state B (variance over mean of the count of E spikes in 5 ms above 5): nine increases of `w_ee` (two at size 1.2), three decreases of `w_ei` and three of `w_ie` (all at 1.4). They are too few to explain H3.
- The solver learned from 1,711 labelled pairs what changed inputs do. The result does not show that an untrained agent can solve these tasks, nor that the mechanism can be told apart from every other change of input, nor that anything of this holds in animals.

## What follows

The plan allows one thing: a plan for a second pilot with agents, with its acceptable range and cost, put to HN (draft: [G3D_SPEC.md](G3D_SPEC.md)). No agent runs before HN decides. The 600 pairs are used up as a test set; tasks for agents need new circuits.

## Files

`results/g3c_rule.json` (penalty and rule, fixed before the pairs existed), `results/g3c.json`. The pairs were simulated and scored with the code of commit `525eb330`; the raw data are not in the repository.
