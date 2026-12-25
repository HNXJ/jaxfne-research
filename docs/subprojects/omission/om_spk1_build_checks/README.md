# OM-SPK-1 build checks, 2026-12-25

Scripts (`.py.txt`) and their printed output, as run on the Mac CPU before the pilot. They are records, not maintained code. [`SEAL_OM_SPK_1.md`](../SEAL_OM_SPK_1.md), section 2, quotes them. Build seeds 0 and 1 only; no omission seed (8018–8025) was run.

| Check | Trials | Model |
|---|---|---|
| 1 | intact | first version: rate 5 per second, 8 training blocks |
| 2 | intact | activity only; the readout is computed from it |
| 3 | intact | second version: rate 0.1 per second, 16 training blocks |
| 4 | one `AAAO` after one intact trial, 20 noise draws | fixed random readout, no learning |
