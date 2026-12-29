# Gate G3, second pilot: the harder tasks with agents

Draft 2, 2026-12-27, after one review. Nothing here has been approved. The tools below do not exist yet, and no agent runs before HN says yes to the cost.

**Question.** The first pilot was too easy: 11 of 12 right ([G3_RESULT.md](G3_RESULT.md)). The harder tasks can be solved by a trained solver although their resting rates alone give no detectable hint ([G3C_RESULT.md](G3C_RESULT.md)). Do single agents find the hidden change in them neither always nor never?

Everything not named here stays as in [G3_SPEC.md](G3_SPEC.md): arms, tools, limits per task, answer format, treatment of failures, secrets and the published hash of the key.

## What changes

| | First pilot | Now |
|---|---|---|
| Tasks | 12, one background input for all cells, equal in A and B | 12 new ones, made as the test pairs of [G3C_SPEC.md](G3C_SPEC.md): state B has its own input to excitatory and to inhibitory cells, set so that its resting rates are those of A times random factors |
| Sizes | log-uniform from 1.2 to 1.4, answers equally likely | the same |
| Told to the agents | | in addition: in state A both cell classes get the same background input; in state B the two inputs differ from it and from each other in every task, "none" included; that is not an answer; the resting rates of B were set at random, so by themselves they do not identify the change, but a model fitted to the data has to match them |
| `simulate` | one input rate | two input rates, `ext_hz` and `ext_i_hz` |
| Arm d | solver of G2 | solver F of G3C: the same five networks, fitted again on the same 1,711 pairs because they were not stored, with the same penalty and rule for "none" |

A task whose adjustment misses the tolerance is replaced by the next one from the same secrets before any agent sees it; replacements are reported.

## Before any task is given out

1. The changed tools pass their tests, among them: the package names no true value; both inputs work in `simulate`; nothing in it shows the value of either input.
2. Someone other than the writer reviews tools and package.
3. Arm d runs on the task files. It counts as right if the answer after its rule for "none" is the true one. On pairs of this kind that is about 0.85 (interpolated between the sizes tested, and possibly lower between them). If it is right in fewer than 7 of 12, which has a chance below 1 % at 0.85, the task files are checked before anything else happens.
4. The hash of the key is pushed; one smoke call as in the first pilot.

## The rule

**4 to 8 of 12 right**, as in the first pilot. By G3_SPEC.md this is the second pilot, so a result outside this range ends track A, also if it falls outside by chance.

G3_RESULT.md called this range a poor fit and proposed to fix a new one from the scores of the solver. This draft keeps the old one, for two reasons. The solver learned from 1,711 labelled pairs, so its 0.85 does not say what an untrained agent can reach; no better range follows from it. And a wider range lets a guess through: with 3 to 9, twelve guesses would pass in 24 % instead of 8 %. The price is a higher chance of ending track A although the tasks are usable:

| True share right | 1/7 (a guess) | 0.30 | 0.50 | 0.70 |
|---|---|---|---|---|
| Chance of 4 to 8 | 0.08 | 0.51 | 0.85 | 0.51 |
| Chance of 3 to 9 | 0.24 | 0.75 | 0.96 | 0.75 |

- With 4 to 8 right, stage 3 (a writer and a critic on the same tasks) becomes possible. It needs its own yes from HN.
- With 0 to 3 right, the tasks are too hard for single agents. With 9 to 12, too easy.

"Right" also counts a nearly uniform answer whose highest value happens to be true. Reported beside it, without a rule: the Brier score against the constant answer (0.857), and how many right answers had a probability of at least 0.30.

## Cost

| | Agent calls | Tokens planned at most | Estimate |
|---|---|---|---|
| Smoke call | 1 | 0.15 million | less than 0.01 million |
| Stage 2, one agent per task | 12 | 1.8 million | 0.3 to 1 million; the first pilot took 0.26 million, and harder tasks may take more |
| Two repeats after crashes | 2 | 0.3 million | 0 |
| **Asked for now** | **up to 15** | **2.25 million** | |
| Stage 3, only with a new yes | 36 | 1.8 million | |

No run starts if it could take the total past 2.25 million (`--cap`); tokens are counted after a run, so a single run can use more than its 150,000. Cache reads come on top (0.86 million in the first pilot).

Model and account as in the first pilot: Sonnet 5.5 at default effort, on HN's alternative Claude account; if its usage limit is reached, the pilot waits. Time, estimated: at most 3 hours for the twelve runs, three at once (the first pilot took 10 minutes), and about 2 GPU hours, half of them to make the tasks. Changing and reviewing the tools comes before that and uses the tokens of the session that does it, not of the pilot; the amount was not estimated.

How often agents will be right is unknown. That is what the pilot measures.

## What the pilot cannot show

Which workflow is better (stage 3 and more tasks would be needed), how other models would do, or anything about real recordings. Twelve tasks place the share of right answers only roughly.
