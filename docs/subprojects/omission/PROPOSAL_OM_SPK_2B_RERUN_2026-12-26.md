# Proposal: repeat OM-SPK-2 with fresh seeds (OPEN-86), for HN's decision

Written on 2026-12-26 after a forced restart of the Mac ended OM-SPK-2 at its fifth seed, and committed before any omission value of the four finished seeds was read. Nothing here is approved or started.

## Why repeat

OM-SPK-2 ended for a reason outside the model (S7). Its question is unanswered, and its plan allows no claim from four seeds. Eight signs all alike give p = 0.0078 in the exact sign-flip test; four can give 0.125 at best.

## What stays

[`PLAN_OM_SPK_2.md`](PLAN_OM_SPK_2.md) as sealed: circuit, five conditions, learning rate, measures, claims, limits, verdict sentences, and the passed check. No value of the finished seeds changes anything.

## What changes

| Item | OM-SPK-2 | Proposed lineage OM-SPK-2B |
|---|---|---|
| Seeds | 8019–8026 | 8027–8034, all eight new. The four finished seeds are not pooled with them. 8024–8026 stay unused. |
| Machine dies during a seed | S7, the run ends | That seed starts again from its first trial, at most twice, and only if a restart of the machine after the seed's start is recorded and the seed left no result file. A crash of the program, a kill without a machine restart, or more than 2 hours stays S7. |
| Environment | under `/private/tmp`, emptied by a restart | Python environment, clone and logs under the home folder |
| Going on after a restart | by hand | a launch agent starts the same command at login |
| Backup | each finished seed is pushed | the same |

A repeated seed cannot select a result: seed, code, processor and precision are the same, nothing is printed or saved before a seed ends, and the restart record is kept. Before the run, one build seed is started twice to show that both give identical numbers.

## Machine

This Mac: about 28 minutes per seed, 3.7 hours in all, best overnight with nothing else heavy running. vlix is not suitable while other jobs use its GPU (37 s per trial, about 15 hours per seed).

## Order

HN approves; the runner's seed list and restart rule change in a new sealed plan, with tests; an outside reviewer accepts it; the eight seeds run.
