# Gate G3, stage 2: the tasks are too easy

One agent on each of twelve tasks, 2026-12-25. Plan: [G3_SPEC.md](G3_SPEC.md). Record of the run: [G3_RUN.md](G3_RUN.md).

**Result.** The agents were right on 11 of 12 tasks (0.92, 95 % interval 0.65 to 0.99). The plan asked for 4 to 8, so the pilot stops: arm b was not run, and this pilot says nothing about which workflow is better.

| | Right | Brier score (0 is best) |
|---|---|---|
| Agents (Sonnet 5.5, one call per task) | 11 of 12 | 0.286 |
| Reference solver, no language model | 12 of 12 | 0.008 |
| Constant answer | | 0.857 |

The solver was trained on 1,120 labelled pairs from the same family; the agents had no such training. Its network stopped at 400 iterations with a warning that it had not converged.

**Cost.** 258,847 tokens for the twelve runs, 5,281 to 53,707 each, plus 858,436 read from cache. Each run took 0.2 to 3.9 minutes and 0 to 724 of the 2,000 circuit-seconds. No run failed, was late or was repeated. A run used about a seventh of its token share on average. The two smoke calls before it took 2,368 tokens. Settings and account: G3_RUN.md.

## Every task

Size is the factor by which the parameter was multiplied (B over A).

| Task | True change | Size | Agent's first choice | Its probability | Brier | Tokens | Minutes | Circuit-s |
|---|---|---|---|---|---|---|---|---|
| 1 | `w_ee` | 0.76 | `w_ee` | 0.72 | 0.10 | 39,314 | 3.9 | 522.5 |
| 2 | `b_pA` | 0.77 | `b_pA` | 0.50 | 0.32 | 53,707 | 3.5 | 724.0 |
| 3 | `b_pA` | 1.37 | tie of `w_ee` and `b_pA` | 0.27 | 0.66 | 14,449 | 1.9 | 112.0 |
| 4 | `tau_i_ms` | 0.74 | `tau_i_ms` | 0.95 | 0.00 | 39,265 | 3.5 | 418.5 |
| 5 | `tau_i_ms` | 0.78 | `tau_i_ms` | 0.60 | 0.19 | 7,737 | 1.0 | 45.5 |
| 6 | `w_ie` | 1.37 | `w_ie` | 0.50 | 0.31 | 9,239 | 0.9 | 52.0 |
| 7 | `w_ie` | 0.76 | `w_ie` | 0.62 | 0.23 | 22,721 | 2.4 | 264.0 |
| 8 | `w_ie` | 1.26 | `w_ie` | 0.80 | 0.05 | 9,334 | 1.3 | 71.5 |
| 9 | `w_ii` | 0.78 | `w_ii` | 0.37 | 0.51 | 21,266 | 2.9 | 245.5 |
| 10 | `tau_i_ms` | 0.75 | `tau_i_ms` | 0.62 | 0.19 | 8,481 | 1.3 | 110.5 |
| 11 | `tau_i_ms` | 0.71 | `tau_i_ms` | 0.58 | 0.23 | 28,053 | 2.3 | 176.0 |
| 12 | none | | none | 0.25 | 0.66 | 5,281 | 0.2 | 0.0 |

The one task counted as wrong is a tie at the top; the rule asks for one strictly highest probability.

## Why the tasks were easy

**Two mean rates carry most of the answer.** Each change shifts the resting rates of excitatory and inhibitory cells in a characteristic way. Several changes shift them in the same direction and differ mainly in size; only `tau_i_ms` stands apart. `simulate` lets an agent look the shifts up. To see how much the two rates give away, the solver was trained again on the same pairs with fewer statistics (`code/g3_rates_only.py`, made after the pilot):

| Statistics given to the solver | Test pairs, size 1.2 | Test pairs, size 1.4 | Unchanged pairs | Pilot tasks |
|---|---|---|---|---|
| Change of the two resting rates | 134 of 240 (0.56) | 204 of 240 (0.85) | 117 of 120 | 11 of 12 |
| All 250 | 200 of 240 (0.83) | 226 of 240 (0.94) | 119 of 120 | 12 of 12 |

The last row repeats the result of [G2B_RESULT.md](G2B_RESULT.md) exactly, as it should. The two rates come close to the full set at size 1.4, less so at 1.2. A guess among the six changes is right in 0.17. That the agents succeeded for the same reason is inferred from their logs: all compared these rates, and several also used the responses to current. The test pairs had been opened before, for G2.

**The draw was a little easy.** Four of the eleven changes were of `tau_i_ms`, the kind the solver finds most easily, one was of `w_ee`, the hardest, and none of `w_ei`. The smallest change was a factor of 1.26, although sizes down to 1.2 were possible. Eleven changes all at least that large have a chance of about 2 %.

**The range of 4 to 8 was a poor fit.** The solver was already known to be right in 0.83 to 0.94 of the pairs. The plan set the range without using that number.

**No leak was found.** An agent that had not made the tasks checked the packages (sizes, times, headers), the noise and the wiring of the two states, the tools and all twelve logs. It found nothing that gives the answer away except the spike counts. No script of this check is kept here. The agents' internal reasoning is not in the logs and could not be read.

## What else the runs show

- **The agents were less sure than they were right.** Their first choices add up to 6.8 expected right answers; 11 were right. That, more than wrong choices, is what separates their Brier score from the solver's.
- **They stopped early.** The most anyone used was about 36 % of the tokens and of the simulation time. Three agents called the simulator once; one never did and still counts as right, with 0.25 on "none" and 0.125 on everything else.
- **"Right" is a weak measure.** It counts that near-uniform answer in full. The Brier score does not.

These are observations on twelve tasks and one model, not tests.

## Proposal for new tasks

Make the resting rates uninformative, so that the answer has to come from the dynamics. Matching the rates of the two states exactly would not do: an unchanged pair would then keep its background input, and every other pair would not. So the rates differ at random in all pairs:

1. For every pair, unchanged ones included, draw a target for the resting rates of state B: the rates of state A times a random factor for excitatory and one for inhibitory cells, from one distribution for all seven answers. After the hidden change, adjust the background input of each cell class until the expected rates, not the counts of one recording, meet the target. Tell the agents that the background input may differ.
2. The change of the resting rates then carries no information on the answer by construction. The question becomes which mechanism changed when the rates do not tell, which recordings under homeostatic regulation also raise.
3. Before any agent sees a task, and at no token cost, solvers are trained on parts of the statistics: resting rates only (near chance, a check of the construction); all rates, those during current included; and all statistics. One more asks only whether anything changed. The adjusted input could itself give the mechanism away, through the variability or the gain of the cells, so a solver that is given the true inputs shows how much they carry.
4. If the full solver is not clearly above chance, the tasks cannot be solved from these data and are dropped. If it only ties the solver on all rates, the rates during current carry the answer, and whether such tasks are still worth giving is decided separately.
5. A new acceptable range, preferably of the Brier score, is fixed from the solver's results before any agent run. It would replace the 4 to 8 of G3_SPEC.md, including its rule for ending track A, only with HN's yes. A solver trained on labelled pairs is only a rough guide to an untrained agent.

Smaller changes or shorter recordings would also lower the score, but only by adding noise.

The model has one background input for all cells, so the simulator needs a second one. Whether both rates can always be matched has not been tested.

## Files

`results/g3_key.json` (its SHA-256 was pushed in `bbfa8ca4`, before the first task was given out), `g3_answers.json` (answers and notes of the agents), `g3_arm_d.json`, `g3_report.json`, `g3_rates_only.json`. These twelve tasks are used up.
