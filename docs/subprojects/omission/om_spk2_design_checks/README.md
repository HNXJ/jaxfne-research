# OM-SPK-2 design checks, 2026-12-25

Scripts (`.py.txt`) and their printed output, as run on the Mac CPU. They are records, not maintained code. [`PLAN_OM_SPK_2.md`](../PLAN_OM_SPK_2.md), section 2, quotes them. Build seeds 0 and 1 only; no omission seed and no learning session was run.

Both scripts record the activity of the untrained circuit in five parts (`blocks`, `mixed1`, `mixed2`, `test1`, `test2`), then compute the averaged learning rule from it (`report`). `eta` in the output is the learning rate per second. `d_A` and `d_B` in the output are the plan's `s_A` and `s_B`: differences of the predicted force, not of the motor impulse. `err` is the squared error over the squared push on intact trials, `[whole trial, slot 4]` for `AAAA`, then `AAAB`, in the last test blocks.

| File | Content |
|---|---|
| `1_constant_rates_wiring0` | done first: constant rates, least squares and random weights, wiring 0. It showed the effect of the block order |
| `2_averaged_rule` | `choose`: 18 rules by intact error only. `show`: predictions on omitted trials for one rule. Wiring 1 repeats both |

In `2_averaged_rule.py.txt` the environment variable `WIRE` picks the wiring.
