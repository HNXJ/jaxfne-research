# Harder tasks, second attempt: more training circuits and a fixed rule for "unchanged"

Frozen on 2026-12-26 with the rule of step 1, after two reviews and before any new pair was simulated. HN approved a second attempt on the same day ("yes please, proceed", to the proposal at the end of [G3B_RESULT.md](G3B_RESULT.md)). No agent runs belong to this document. Result: [G3C_RESULT.md](G3C_RESULT.md).

**Question.** The first attempt failed on one criterion of four: the solver called too many unchanged pairs changed. Does a solver with more training circuits, and a rule for "unchanged" fixed beforehand, meet all of them on new pairs?

It is the last attempt of this kind. If it fails, this type of task is dropped.

## What stays and what changes

The pairs, the adjustment of the resting rates and the tolerance are those of [G3B_SPEC.md](G3B_SPEC.md), with the same simulation code. The limits of H1, H3 and H4 are the same numbers. Changed:

| | First attempt | Now |
|---|---|---|
| Training pairs | 1,115 accepted pairs of 160 circuits | these and the 596 accepted pairs of the used test set: 1,711 pairs of 756 circuits |
| Solver | one network, at most 400 iterations | mean of five networks with different random starts, at most 2,000 iterations |
| Answer | the most probable one | "none" if its probability is at least *t*, else the most probable mechanism |
| Test pairs | 600 | 600 new ones: new circuits, new noise, same numbers per answer and size |

The added pairs have exactly the sizes 1.2 and 1.4, as the new test pairs do. The scores at these sizes may therefore be better than for sizes in between; the rule file gives both. *t* comes from networks trained on four fifths of the circuits and is applied to networks trained on all.

## Step 1: the rule, on training pairs only

`g3c_solve.py rule` judges every training pair by networks that saw no pair of its circuit (five folds). For each of the solvers R, V, F and X (G3B_SPEC.md) it takes the penalty with the smallest log loss, and then the largest *t* of 0.05, 0.10, ..., 0.50 that calls at most 10 % of the unchanged pairs changed. The target lies below the limit of H4, at most 20 of 120 (17 %), to leave room for chance: a true rate of 0.10 passes H4 in more than 99 %, 0.13 in about 90 %, 0.17 in about 52 %.

**Go or stop.** The new pairs are simulated only if F reaches the target with some *t* and still names the mechanism at sizes 1.25 to 1.45, in the 1,115 pairs whose sizes are spread, with a lower 95 % bound above 0.40. Otherwise the attempt has failed without them. The frozen plan, the code and the rule (`results/g3c_rule.json`) are committed and pushed before the first new pair; the scoring refuses a rule that is not committed, and writes one file, `results/g3c.json`, once.

Penalty and *t* are chosen on the same held-out probabilities that give these shares, so the shares are a little optimistic. The new pairs decide.

**Result of step 1** (`results/g3c_rule.json`): go. All 500 networks converged.

| Solver | Penalty | *t* | Unchanged pairs called changed | Mechanism named, sizes 1.25 to 1.45 |
|---|---|---|---|---|
| R | 3 | 0.10 | 0 of 280 | 0 of 506 |
| V | 3 | 0.15 | 22 of 280 (0.08) | 264 of 506 (0.52) |
| F | 1 | 0.25 | 26 of 280 (0.09) | 447 of 506 (0.88) |
| X | 0.1 | 0.50 | 28 of 280 (0.10) | 364 of 506 (0.72) |

R says "none" to every pair, as expected of a solver that sees nothing. The penalty and *t* of X lie at the ends of what was tried, so X may be better than shown; no criterion uses it.

## Step 2: new pairs, scored once

`g3b_run.py test2`, seeds used for nothing else, about 7 to 8 GPU hours. The networks are trained on all training pairs with the penalty of step 1, and *t* is applied unchanged.

| | Criterion, on the new pairs | If it fails |
|---|---|---|
| H1 | at most 5 % of the pairs dropped, and at most 10 % of any one answer | no conclusion |
| H2 | R on the changed pairs, choosing among the six mechanisms without "none": the lower 95 % bound of the share right is not above 1/6 | the resting rates give the answer away after all; no conclusion |
| H3 | F over the six mechanisms at size 1.4: the lower 95 % bound of the share right is above 0.40 | fail |
| H4 | F on the unchanged pairs: the upper 95 % bound of the share called changed is below 0.25 | fail |

*Pass*: all four. H2 differs from the first attempt, where its form needed the balanced training set and was met (176 of 1,085, upper bound 0.185). That set and the construction are the same now, so it is not tested again, and neither is its control on unadjusted pairs; the new H2 only guards against a leak in the new pairs. "None" is not allowed there because the rule for it would hide a leak: resting rates cannot tell unchanged pairs, so R would nearly always say "none". With about 476 changed pairs, H2 holds up to 95 right (0.20): a true 1/6 passes in about 97 %, 0.19 in about 72 %, 0.21 in about 31 %. A small leak can therefore pass, as in the first attempt.

H3 needs about 111 of 240 right: a true 0.50 passes in about 89 %, 0.45 in about 37 %.

Always reported, without a threshold: every solver at both sizes, the recall of every mechanism, the share of changed pairs called "none", which mechanisms false alarms name, the false alarms of each single network and without the rule, how many networks converged, the choice among the six mechanisms without "none", F minus V, how well F predicts the true inputs, and strong synchrony by answer and size.

**What a pass allows**: a plan for a second pilot put to HN, who decides on it. **What it does not show**: that an untrained agent can solve the tasks. The solver knows from training how often pairs are unchanged and what adjusted inputs do to them; an agent would have to be told or find out.
