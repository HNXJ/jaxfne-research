# Gate G3: difficulty, spread and cost with agents

Draft 4, 2026-12-25, revised after two critiques of draft 1 and the reviews of the tools. The run needs the owner's approval of the cost below; the decision and the state of the run are in [G3_RUN.md](G3_RUN.md).

**Questions.** (1) Do single agents find the hidden change neither always nor never? (2) How much does the Brier score of two workflows differ from task to task, roughly? (3) What does one run cost? The pilot does not decide which workflow is better, and its tasks are not used again.

## Tasks

- Twelve pairs of states from the family of [G2B_SPEC.md](G2B_SPEC.md): same circuits, recordings and seven answers. The answer is drawn for each task with equal probabilities, the size of a change log-uniformly between 1.2 and 1.4 (the range tested in G2), up or down.
- Answer, size, wiring, parameters and noise come from 128-bit secrets made for the pilot. Noise keys take all 128 bits; `circuits.py` alone would cut them to 32.
- The key is stored outside everything an agent can reach. Its SHA-256 is published before the first run.
- **Package**: spike counts of both states; the protocol; the model family with its centre values and the range of the jitter; the seven answers in fixed order, their equal probabilities and the distribution of the size; the answer format; a description of the simulator tool. The contest's name, statistics, solver and results are not included.

## Arms

| | Workflow | Agent calls per task |
|---|---|---|
| a | One agent analyses and answers | 1 |
| b | A writer answers; a critic sees the answer, the notes and the data; the writer revises | 3 |
| d | Solver of the second G2 run, no language model; checks that the task files are sound | 0 |

Same model and settings for all agents, at most three runs at once.

**Limits per task, equal for a and b**: 150,000 tokens (input, cache writes and output; cache reads are reported separately), 45 minutes, 2,000 circuit-seconds of simulation. Arm b splits time and simulation as writer 60 %, critic 15 %, revision 25 %; its tokens are told to the agents in the same shares but judged on the sum of the three calls, as in arm a. Arm d is not on an equal budget: it was trained on labelled pairs.

**Tools.** An agent has two tools and nothing else: no shell, web or file tools, no project instructions or memory.

- `run`: executes Python in a `bwrap` sandbox with 2 CPUs and 8 GB, without network, that contains only the Python environment and the task folder.
- `simulate`: runs the model outside the sandbox on the GPU, counts circuit-seconds and refuses calls beyond the limit.

The simulation limit covers `simulate` only. An agent may also simulate inside `run`, where the 2 CPUs and the remaining time are the limit (estimated at about 500 circuit-seconds in 45 minutes); this holds for both arms.

Time and simulation are enforced while running. Tokens are counted from the usage record afterwards; a run over the limit counts as late.

**Answer**: seven probabilities that add up to 1; an 80 % interval for the size of each candidate; the evidence in at most 300 words. Arm b also stores the first draft's probabilities.

**Failures.** A crash of the service or the machine is repeated once, with at most two repeats in the pilot. A missing, late or invalid answer scores 2. A call that is still running at its time limit is stopped and counts as late, whatever it has written; the agents are told so. If only the critic or the revision fails, the first draft counts and the task is listed among the failed runs. A call that the operator stops counts as a crash.

## Stages

1. **Before any task is given out**: the tools pass their tests, including attempts to read the key, the disk and the network from inside `run`. One smoke call on a throwaway package checks that the agent program offers exactly the two tools, loads nothing else and records its usage; if a check fails, the pilot does not start. Arm d is run on the task files.
2. **Arm a on 12 tasks.** With 4 to 8 right, stage 3 follows. Otherwise the pilot stops, the logs are read for the cause, and a new plan goes to the owner. If the true rate is 50 %, 4 to 8 occurs with 85 % probability; at 30 % or 70 % the pilot stops only about half the time.
3. **Arm b on the same 12 tasks.**

## What is reported

1. Right answers and Brier scores by arm, beside the constant answer (0.857) and arm d.
2. The standard deviation of the paired difference b - a, with every single difference and a 95 % bootstrap interval, with and without failed runs. Twelve tasks give only its order of magnitude, so no rule is attached to it.
3. Draft against final answer within arm b, which separates the critic's effect from the difference between two writers. Failed runs are left out of this comparison and listed.
4. Tokens, minutes and circuit-seconds per run; repeats and failures.

**When track A is dropped.** If a second pilot with revised tasks again ends outside 4 to 8 right answers, or if the spread asks for more tasks than the owner will pay for. A failed smoke check only delays the pilot. Track B does not depend on this gate.

The size of track A is otherwise the owner's decision. Tasks needed to detect a Brier difference of 0.15 with 80 % power:

| SD of the difference | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| Tasks | 16 | 34 | 58 | 90 | 128 | 173 |

With confident answers, 0.15 corresponds to about 11 more right answers in 100. Sixty tasks detect 0.22 at an SD of 0.6 and 0.29 at 0.8.

## Cost

| | Agent calls | Tokens at most |
|---|---|---|
| Smoke call | 1 | 0.15 million |
| Stage 2 (arm a) | 12 | 1.8 million |
| Stage 3 (arm b) | 36 | 1.8 million |
| Two repeats | up to 6 | 0.3 million |
| **Whole pilot** | **up to 55** | **4.05 million** |

After the smoke call, no new run starts if it could take the total past 4 million; repeats count. The model, its settings and the paying account are fixed before the smoke call and recorded with the results. Stage 2 alone is a smaller pilot: it answers questions 1 and 3 but not 2. Because tokens are counted after a run, a run can exceed its own limit; the excess counts toward the total. Cache reads come on top. If the limit ends the pilot early, it is reported as incomplete.
