# Authority rulings 2026-12-21: Fixation-OGLO confirmation and unlock

Status: late record, written after the run. Additive only. The spec, runner, results and synthesis are unchanged.

## 1. First ruling (verbatim): the confirmation run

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

- empirical omission unblinding;
- any run on `OGLO5_CONF_SEEDS_8`;
- Fixation-GLO `seed 2026`;
- any release, Pages publication or `main` push.

Neither ruling accepts a scientific result.

## 5. Second ruling (verbatim): the lock

Hamm was then told that the goal list keeps Fixation-OGLO locked until an owner 100/100 on Fixation-GLO, although its development stages and the confirmation had run on 2026-12-21. Reply, same day:

> i changed the lock; fixation oglo authorized ; fixation glo is 80/100+ but its substrate is good for work to be built on it

Applied as:

- `G-FIXATION-OGLO` moves from `LOCKED` to `OPEN` in `manifests/todo.json`. No lock change was found on `dev`, so it is made with this record.
- An owner 100/100 on `G-FIXATION-GLO` is no longer a precondition for OGLO work. `G-FIXATION-GLO` stands at the owner's 80/100+; its own acceptance (100/100) is unchanged and not met.
- Its substrate may be built on. It stays frozen for OGLO work.
- Inferred: the authorization also covers the development stages already run on 2026-12-21. The reply does not name them.

The holds in section 4 stay: the reply names none of them.
