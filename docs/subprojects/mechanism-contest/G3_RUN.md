# Gate G3: record of the run

Plan: [G3_SPEC.md](G3_SPEC.md). Entries are added in order and not rewritten.

## 2026-12-25: decision

The question put to HN was the smoke call alone, planned at 150,000 tokens, before any decision on the twelve tasks. The full case shown with it: stage 2 planned at 2.25 million tokens (smoke call, 12 runs, up to 2 repeats, 150,000 each); tokens are counted only after a run, so a run can exceed its share; cache reads come on top; 45 minutes per run; no new run past 4 million.

HN's answer, verbatim:

> we are in the ocma automata mode so continue to make the work if it worths ; continue at auto model
>
> use delegate cli for neon or helium or hydrogen or use claude alternative account with opus or sonnet 5.5 5.6 feel free

The session's reading, which HN can correct: yes to the smoke call; yes to stage 2 if the smoke call passes and its cost is reasonable. Stage 3 (arm b) is not covered and is asked separately.

Chosen by the session within that answer:

- Model: Sonnet 5.5 (`claude-sonnet-5-5`), default effort, for every agent. Account: HN's alternative Claude account. If its usage limit is reached, the pilot waits; no other account is used.
- The total for the smoke call and stage 2 is held at 2.25 million tokens, not 4 million (`--cap`).
- Environment: Python 3.14.4, jax 0.10.2, jaxfne 0.5.19 (`835f816a`), in a virtual environment made for the pilot; runs directory with a neutral name outside every project.

## 2026-12-25: first smoke call, FAIL

Tools at `4c5f7c51`, after 105 of 105 tests passed in the pilot's environment. Agent program 2.1.349. One call, 2.6 s, 1,838 tokens (1,657 more from cache).

- Passed: exactly the two tools; no project instructions (the planted code word did not reach the agent); usage recorded; the call of `run` worked; no permission denied.
- Failed: "no other server or plugin". The program had six plugins of its own switched on (agents-md, privacy, plugin-authoring, flag-gate, flag, verbs). They added no tool, command, skill or server.
- The memory check tested nothing: the stream has no field for memory files.

The check was kept as it is. The launcher now switches these six plugins off, and the smoke call plants its code word in an `AGENTS.md` as well, because one of the plugins handles such files. By the plan, a failed smoke call only delays the pilot; no task was given out.

## 2026-12-25: second smoke call, PASS

Launcher as committed in `c8f73ed9`, same agent program, model and account, `--cap 2250000`. One call, 2.3 s, 530 tokens. All six checks passed: exactly the two tools; no other server or plugin; no memory; no project instructions; usage recorded; the call of `run` worked and none was denied. The memory check again tested nothing, for the reason above.

The call does no analysis, so its cost says nothing about the cost of a task. The two smoke calls used 2,368 tokens together.

## 2026-12-25: corrections after an independent review

A reviewer who did not write the change found the launcher change right and these statements above incomplete or wrong.

- The total is not "held" at 2.25 million tokens. `--cap` counts only the calls recorded in one runs directory. It starts no run, and no repeat, that could take that total past the cap by the planned shares; a run can still use more than its share. The smoke calls have directories of their own, so the flag did nothing on them. Stage 2 is therefore started with `--cap 2247000`, which leaves room for their 2,368 tokens. The flag is not stored: it has to be given again on every restart, or the limit goes back to 4 million.
- Waiting at a usage limit is a rule for the operator, not something the launcher does. A limit reached before a call has used any tokens stops the launcher. A limit reached later counts as a crash: the call is charged its whole share and takes one of the two repeats.
- The launcher asks for a configuration directory that is empty apart from the sign-in. The one used here is in ordinary use and has instructions, skills and settings of its own. The recorded stream of the first smoke call shows no skill, tool or server from it, and about 1,800 input tokens in all; the planted code word does not test this directory.

## 2026-12-25: tasks made, before any task was given out

Twelve secrets were drawn once; the twelve packages and the key were made from them on the GPU. The operator stopped a first build after at least two tasks, because its time limit was set too short; the second used the same secrets, and the counts of state A of tasks 1 and 2 were byte-identical in both. No task was looked at, replaced or left out.

- SHA-256 of the key: `3ed09967e9db98cbd2ebc3052ae4ea49a8523e193c5f15199b742fd2006ac7c2`
- SHA-256 of the answers of arm d (the solver, no model), made before the first agent call and not yet scored: `ff36050f2efd66fe460c4c383344af83f771b45a808432838b287ed4771a5f96`. Its classifier stopped at its limit of 400 iterations with a warning that it had not converged.

After the fixes of the review, 90 of 90 tests of `code/test_g3.py` pass; the programs themselves are those of `c8f73ed9`. Stage 2 starts after this entry is pushed: arm a, twelve tasks, `--cap 2247000`, three runs at once.

## 2026-12-25: stage 2, done; the pilot stops

Started after `bbfa8ca4` was pushed. The job waited for CPUs from 16:05 and ended at 16:15 (CST): twelve runs, no failure, no repeat, 258,847 tokens (858,436 more from cache). With the smoke calls, 261,215 tokens of the 2.25 million planned. The account's usage limit was not reached.

11 of 12 right, outside 4 to 8, so stage 3 does not follow. Scores, cause and a proposal for new tasks: [G3_RESULT.md](G3_RESULT.md).
