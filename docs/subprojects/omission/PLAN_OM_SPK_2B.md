# Plan: OM-SPK-2B, the repeat of OM-SPK-2 with new seeds (OPEN-86), 2026-12-26

**Status: written, not started.** [`OM-SPK-2`](OM_SPK_2_RESULT_2026-12-26.md) ended without a claim when the Mac was restarted. HN pressed "Run the repeat" in another session on 2026-12-26; the question named the eight new seeds, this Mac and the wait for the LANSA check, with about 4.7 hours. It did not name the seed numbers or the restart rule. The seeds start after an outside review accepts this file and HN confirms it in the session that runs it.

## What stays

[`PLAN_OM_SPK_2.md`](PLAN_OM_SPK_2.md), sections 1 to 8, holds as written: question, circuit, five conditions, session, measures, claims, tests, stop rules, limits and verdict sentences. Its code runs unchanged (`scripts/run_omission_spk2.py`, `jomission/omission/`). The values of the four finished OM-SPK-2 seeds were known when this was written. They changed nothing here and are not pooled with the new seeds.

## What changes

| Item | OM-SPK-2B |
|---|---|
| Seeds | 8035–8042, all new; four begin with each context. No other programme here uses them. |
| A seed cut off by a restart of the machine | starts again from its first trial, under the rule below. In OM-SPK-2 it ended the run. |
| Records | written whole or not at all, never replaced, and without the machine's name |
| Folders | `results/omission_theory/om_spk2b/`, `results/viz/OM-SPK-2B/`; start records also under `~/.local/share/jomission/om_spk2b/`; clone, environment and logs under the home folder |

## Restart rule

A seed that started and has no result starts again only if all of these hold. Otherwise it is S7 and the run ends.

1. The machine's boot time, read when the run resumes, is later than the seed's last start.
2. The job had not already ended by itself. The start script records when and how each job ends. An end before the restart counts against the seed, unless a signal ended the job in the last 5 minutes before the boot, as a shutdown does.
3. The seed has started fewer than three times.
4. One short session (68 intact trials with learning, build seed 0) gave identical numbers in two separate processes before the run.
5. Plan commit and the versions of Python, JAX and JaxFNE are those of the first start. A resume with other versions is refused until they are restored.

The 2 hours of S7 count from the seed's latest start. The run resumes by hand with the same command; nothing on the Mac starts it by itself. The rule cannot select a result: the repeated seed is the same computation, and nothing about the omitted trials is printed or saved before a seed ends. All starts are kept and reported.

Limit of the rule: if the machine goes down while the start script is unable to write, the reason for the end is not on record. The job's log is read before each resume.

The rule covers the seeds only. A check that is cut off counts as not passed, as before, and repeating it needs HN's word.

## Order

1. Outside review accepts this commit; the full gate passes; HN confirms.
2. LANSA-P21 has ended and nothing else heavy runs. The job goes through the machine's queue.
3. `scripts/run_omission_spk2b.sh repeat <commit> 1800`, twice.
4. `scripts/run_omission_spk2b.sh check <commit> 14400`: build seeds 0 and 1, intact trials only, about 1 hour. If it does not pass, no seed starts and this plan ends.
5. `scripts/run_omission_spk2b.sh run <commit> 43200`: eight seeds, about 28 minutes each. Each finished seed is committed and pushed.
6. `python scripts/run_omission_spk2b.py analyse`, then the result note, final raster, atlas and lineage record.

Tests: `tests/test_omission_spk2b.py`; the circuit is stubbed. No empirical omission data are read, and nothing from this lineage appears on public pages.
