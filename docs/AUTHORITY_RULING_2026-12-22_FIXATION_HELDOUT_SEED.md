# Authority ruling 2026-12-22: held-out seed for Fixation S1–S8

## 1. Ruling (verbatim)

Put to Hamm in chat on 2026-12-22:

> the planned Fixation `S1–S8` runs were going to use `seed 2026` as their held-out seed, so they need a new one.

Answer:

> use seed 1999 or 1377

## 2. How it is applied (the agent's choice within the ruling)

- **`seed 1377`** is the held-out seed for Fixation `S1–S8`.
- **`seed 1999`** is not chosen, because it has been used once: `scripts/run_fixation_glo_block4_localization.py:156,712` reaches
  1999 as a derived seed for shuffling cross-validation folds in one decoding null (`h_pre_preP4`, development seed 2023, shuffle 14). It
  never seeded a network or a simulation.
- There is no reserve. If `seed 1377` cannot be used, another seed needs a new ruling.
- `seed 2026` stays retired.

A search of the repository at `798f3141` by the writer, and a second one by a non-writer reviewer that also covered derived seeds,
found no use of 1377. A few calls add a salted `hash(...)` to a seed, so their values are not recorded and cannot be excluded.
Ten JSON/JSONL files did not parse and the LFS-stored arrays were not read; the derived-seed check is a static one.

## 3. Not covered

The ruling chooses a seed. It does not authorize a run. Until Hamm authorizes `S1–S8` (`OPEN-83`, `OPEN-85`), `seed 1377` may not be
used, for development, tuning or testing included. The `S1–S8` runner must refuse it until then; no such guard exists yet. All other
holds are unchanged.
