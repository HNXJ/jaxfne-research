# Authority ruling 2026-12-21: Fixation-OGLO single-shot confirmation

Status: late record, written after the run. Additive only. The spec, runner, results and synthesis are unchanged.

## 1. Ruling (verbatim)

Question put to Hamm in chat on 2026-12-21, after the run:

> did you authorize the Fixation-OGLO confirmation run on 2026-12-21: yes, record it, or no, I didn't?

Answer:

> yes

## 2. What it covers

The question named no script or seeds. The one Fixation-OGLO confirmation run of that date in this repository is one execution of `scripts/run_fixation_oglo_prospective_confirm_v1.py` on `OGLO_CONF_SEEDS_8 = [3027..3034]`, under `docs/programme/SPEC_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md` (sealed at `de7dcba5`, results archived at `f13f72bc`). The spec's single-shot rule (its section 4) retired those seeds; a second run is not permitted.

## 3. Why it is recorded late

The spec's status line, sealed at `de7dcba5`, says "owner authorized execution on `OGLO_CONF_SEEDS_8` on 2026-12-21; sealed prior to running", but quotes no ruling. OPEN-88 asked for owner rulings to be recorded before any `OGLO` execution, and none was. This file supplies the missing record. The answer confirms the authorization; it does not state the time it was given.

## 4. Not covered

Each of these still needs its own owner ruling:

- the `G-FIXATION-OGLO` goal unlock;
- empirical omission unblinding;
- any run on `OGLO5_CONF_SEEDS_8`;
- Fixation-GLO `seed 2026`;
- any release, Pages publication or `main` push.

The ruling accepts no scientific result.

Open conflict, not settled by this answer: `manifests/todo.json` marks `G-FIXATION-OGLO` `LOCKED` until an owner 100/100 on `G-FIXATION-GLO`, and `docs/PROGRAMME_COVERAGE_MATRIX.md` section 3 says zero experimental execution, yet OGLO runs exist dated 2026-12-21. The question did not ask about the development-seed runs.
