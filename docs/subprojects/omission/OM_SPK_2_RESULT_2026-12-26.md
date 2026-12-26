# OM-SPK-2 result: ended early, no claim (OPEN-86), 2026-12-26

Plan: [`PLAN_OM_SPK_2.md`](PLAN_OM_SPK_2.md), sealed at `691b45cc`.

## Verdict

No claim is made: S7, all conditions, seed 8023. This is a result about one model circuit without layers, SST or VIP cells. It says nothing about cortex. In the design with cue and push, no context difference is what good use of the cue produces.

## What ended the run

The Mac was restarted by force at about 15:21 on 2026-12-26, while seed 8023 was running. The system's report gives the power button as the reason (`btn_rst`) and shows no memory pressure. Seed 8023 had then run for about 35 minutes; the finished seeds took 27 to 29. The limit is 2 hours. The report does not say why the button was pressed. Nothing in it points to the model or the runner. Seed 8023 has a start record (20:45:44 UTC) and no result, so it counts as killed, which is S7. Under section 7 the run ends, no seed is replaced or repeated, and the finished seeds are listed without tests. Seeds 8024 to 8026 never started.

During seed 8023 a LANSA analysis was also running on this Mac at low priority (five processes, 3.7 GB together).

## The four finished seeds

Seeds 8019 to 8022 ran for 1639 to 1728 s each and met no stop rule in any condition. The check on build seeds 0 and 1 had passed before them. Every result file was pushed when its seed ended and is identical to the file on the Mac. JAX reports no memory use on a processor.

The values are listed because the plan asks for it. They are not tested, averaged or interpreted here, and they must not be used to shape a new run.

| Condition | Measure | 8019 | 8020 | 8021 | 8022 |
|---|---|---|---|---|---|
| `blocks/cue_and_force` | `c_A` | +0.088 | +0.046 | +0.205 | −0.137 |
|  | `c_B` | +0.565 | +0.550 | +0.282 | +0.633 |
|  | `d_A` | +0.179 | +0.074 | +0.068 | +0.076 |
|  | `d_B` | +0.105 | +0.032 | +0.014 | +0.062 |
|  | `s_A` | +0.372 | +0.354 | +0.356 | +0.320 |
|  | `s_B` | +0.280 | +0.242 | +0.131 | +0.176 |
| `blocks/force_only` | `c_A` | +0.453 | +0.387 | +0.294 | +0.136 |
|  | `c_B` | +0.751 | +0.926 | +0.783 | +0.808 |
|  | `d_A` | +0.208 | +0.156 | +0.086 | +0.120 |
|  | `d_B` | +0.042 | +0.129 | +0.062 | +0.065 |
|  | `s_A` | +0.762 | +0.788 | +0.635 | +0.525 |
|  | `s_B` | +0.443 | +0.525 | +0.442 | +0.419 |
| `blocks/no_memory` | `c_A` | +0.015 | −0.012 | +0.010 | +0.023 |
|  | `c_B` | −0.026 | +0.003 | −0.011 | −0.001 |
|  | `d_A` | −0.014 | −0.011 | −0.012 | −0.006 |
|  | `d_B` | −0.006 | −0.006 | +0.008 | +0.006 |
|  | `s_A` | −0.003 | −0.011 | +0.000 | +0.005 |
|  | `s_B` | −0.009 | +0.002 | −0.002 | +0.017 |
| `mixed/cue_and_force` | `c_A` | +0.042 | +0.007 | +0.108 | −0.125 |
|  | `c_B` | +0.410 | +0.191 | +0.155 | +0.378 |
|  | `d_A` | +0.223 | −0.005 | +0.066 | +0.087 |
|  | `d_B` | +0.050 | −0.013 | −0.009 | +0.061 |
|  | `s_A` | +0.377 | +0.200 | +0.318 | +0.270 |
|  | `s_B` | +0.075 | −0.001 | −0.055 | −0.017 |
| `mixed/force_only` | `c_A` | +0.114 | +0.143 | −0.016 | −0.015 |
|  | `c_B` | +0.367 | +0.305 | +0.324 | +0.303 |
|  | `d_A` | +0.197 | +0.082 | +0.068 | +0.088 |
|  | `d_B` | −0.067 | −0.009 | −0.059 | −0.029 |
|  | `s_A` | +0.503 | +0.429 | +0.348 | +0.253 |
|  | `s_B` | −0.023 | +0.019 | −0.040 | +0.035 |

`s`: difference between contexts; `c`: direction of the prediction, both from the predicted force; `d`: differences of the motor impulse (plan, section 5).

## Limits, over the four seeds

| Condition | E rate (Hz) | PV rate (Hz) | Highest E / PV in 50 ms (Hz) | Command at limit in slot 4, highest | Intact error, whole trial / slot 4, highest | Weight norm at the end |
|---|---|---|---|---|---|---|
| `blocks/cue_and_force` | 8.3–10.4 | 30.9–35.4 | 16.8 / 48.8 | 0.03% | 0.10 / 0.14 | 0.63–0.66 |
| `blocks/force_only` | 6.8–8.6 | 27.6–31.7 | 13.5 / 43.6 | 0.22% | 0.21 / 0.39 | 0.69–0.75 |
| `blocks/no_memory` | 1.8–2.0 | 15.4–16.1 | 4.7 / 24.4 | 0.00% | 0.27 / 0.21 | 0.59–0.60 |
| `mixed/cue_and_force` | 8.3–10.3 | 30.9–35.5 | 16.6 / 48.8 | 0.03% | 0.11 / 0.15 | 0.64–0.68 |
| `mixed/force_only` | 6.8–8.6 | 27.6–31.7 | 13.9 / 44.2 | 0.17% | 0.23 / 0.52 | 0.66–0.71 |

The error limit (0.5) applies to the whole trial in the four conditions with memory, and to slot 4 only after block learning; the slot 4 value after mixed learning cannot be known in advance and has no limit. The weights did not change after training. Error by block is in the result files and in the atlas.

Control block, mean motor impulse along A and B on its six omitted trials:

| Condition | 8019 | 8020 | 8021 | 8022 |
|---|---|---|---|---|
| `blocks/cue_and_force` | −0.150, +0.060 | −0.062, +0.103 | +0.026, +0.062 | −0.065, +0.150 |
| `blocks/force_only` | −0.064, +0.164 | −0.050, +0.213 | −0.021, +0.197 | +0.025, +0.169 |
| `blocks/no_memory` | −0.085, −0.011 | −0.089, −0.003 | −0.094, −0.008 | −0.098, +0.002 |
| `mixed/cue_and_force` | −0.092, +0.058 | −0.051, +0.098 | +0.056, +0.058 | −0.034, +0.141 |
| `mixed/force_only` | +0.026, +0.180 | +0.001, +0.171 | +0.008, +0.173 | −0.001, +0.162 |

## Files

`results/omission_theory/om_spk2/`: `check.json`, `seed8019.json` to `seed8022.json`, start records and `analysis.json` (written by `analyse --ended`). Pictures: `results/viz/OM-SPK-2/raster_final.png` (seed 8022) and `atlas.png`. The wiring picture and the first raster are those of OM-SPK-1; the cell circuit is the same.

A repeat with new seeds is described in [`PROPOSAL_OM_SPK_2B_RERUN_2026-12-26.md`](PROPOSAL_OM_SPK_2B_RERUN_2026-12-26.md). It was committed at `c1648ab8` before these values were read and corrected afterwards; it lists the changes. HN has not approved it.
