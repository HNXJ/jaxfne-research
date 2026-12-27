# OM-SPK-2B result: both claims hold (OPEN-86), 2026-12-27

Plan: [`PLAN_OM_SPK_2B.md`](PLAN_OM_SPK_2B.md), sealed at `0c9d685e`. It repeats [`PLAN_OM_SPK_2.md`](PLAN_OM_SPK_2.md) with eight new seeds; measures, tests and the sentences below were written before the run.

## Verdict

In this circuit, over eight seeds, the prediction on omitted trials depended on the learned context, more than after mixed learning, and pointed to the push that was due in both contexts. Compared with mixed learning, the pointing towards A after `AAAA` changed by +0.194 [+0.047, +0.341] and towards B after `AAAB` by +0.484 [+0.362, +0.606].

This is a result about one model circuit without layers, SST or VIP cells. It says nothing about cortex. In the design with cue and push, no context difference is what good use of the cue produces.

## The tested parts (`blocks/force_only`)

| Part | Claim | Mean [95% interval] | p | Range over seeds |
|---|---|---|---|---|
| `s_A` | 1 | +0.587 [+0.512, +0.663] | 0.008 | +0.436 to +0.756 |
| `s_B` | 1 | +0.453 [+0.416, +0.489] | 0.008 | +0.371 to +0.503 |
| `s_A`, blocks minus mixed | 1 | +0.257 [+0.228, +0.287] | 0.008 | +0.208 to +0.304 |
| `s_B`, blocks minus mixed | 1 | +0.421 [+0.381, +0.460] | 0.008 | +0.323 to +0.472 |
| `c_A` | 2 | +0.219 [+0.115, +0.324] | 0.008 | +0.078 to +0.388 |
| `c_B` | 2 | +0.821 [+0.695, +0.947] | 0.008 | +0.508 to +0.961 |

p is the exact two-sided sign-flip test over eight seeds; 0.008 is the smallest value it can give, and every part has the same sign in all eight. A claim needs every part, so its p is the largest of its parts, 0.008 for both; claim 2 contains claim 1, and as sealed no further correction is made. The intervals are t intervals over the seeds. Values are integrals of the predicted force over slot 4; a full push has 2.5.

The check for a leak found none: without the slow memory, `s_A` is +0.002 [−0.008, +0.012] (p = 0.641) and `s_B` −0.004 [−0.011, +0.002] (p = 0.172).

## What limits the result

**The gain towards A comes mostly from the seeds that learned `AAAA` last.** This was seen after the run and is not tested. Four seeds per column:

| Push only | `AAAA` first, `AAAB` last | `AAAB` first, `AAAA` last |
|---|---|---|
| `c_A` after blocks | +0.115 | +0.323 |
| `c_A` after mixed learning | +0.079 | −0.029 |
| `c_A`, blocks minus mixed | +0.036 | +0.352 |
| `c_B` after blocks | +0.930 | +0.712 |
| `c_B` after mixed learning | +0.316 | +0.358 |
| `c_B`, blocks minus mixed | +0.614 | +0.354 |

With `AAAB` learned last, the gain of `c_A` over mixed learning is +0.133, −0.015, +0.009, +0.017; with `AAAA` last it is +0.363, +0.366, +0.309, +0.370. So `c_A` is positive in every seed, but that the pointing towards A was itself learned is seen only when `AAAA` was learned last, apart from one seed. The design check of the plan (section 2) expected this. Its p over all eight seeds is 0.023; it was not required for the claim. The gain towards B depends on the order as well, but is large in both halves.

**More than half of the difference along A needs no learned context.** Mixed learning gives `s_A` = +0.330, 56% of the +0.587 after blocks. Along B it gives +0.032 of +0.453.

**The control has a limit.** In the test blocks the slow memory of B sits nearer its extremes than during mixed learning. The control removes an effect of the memory only as far as mixed learning has shaped the response to such states (plan, section 4).

**The predictions are partial.** The claims are about the predicted force, not about the size of the motor response (`d_A`, `d_B` below). Mean predicted force along A, B on omitted trials:

| Condition | after `AAAA` | after `AAAB` |
|---|---|---|
| `blocks/cue_and_force` | 0.29, 0.27 | 0.03, 0.44 |
| `blocks/force_only` | 0.63, 0.41 | 0.04, 0.86 |
| `blocks/no_memory` | 0.03, 0.01 | 0.02, 0.01 |
| `mixed/cue_and_force` | 0.31, 0.34 | 0.12, 0.32 |
| `mixed/force_only` | 0.58, 0.55 | 0.25, 0.59 |

After `AAAA` the push due is predicted at 25% of its size, and B, which is not due, at 16%. After `AAAB` the values are 35% for B and 2% for A.

**The intervals cover random draws of one model, not other models.** Between seeds the connections and their weights, the input weights of the cells, the noise, the places of the omitted trials and the order of the mixed trials differ; odd seeds begin with `AAAB`, even ones with `AAAA`. The directions of the two pushes, cell numbers, cell and synapse constants, connection probability, weight ranges, memory time constants, learning rule and session design are the same in all eight. The intervals say nothing about how the result depends on these. The gains of `c_A` over mixed learning fall into two groups by block order, so their t interval is only a rough summary.

**The claims do not cover HN's design with cue and push.** There, described without a claim: `s_A` +0.261 [+0.183, +0.340] and `s_B` +0.176 [+0.142, +0.209], both larger than after mixed learning, but the prediction after `AAAA` is not shown to point to A (`c_A` +0.027 [−0.052, +0.107]).

## The run

Seeds 8035 to 8042 ran one after another on 2026-12-27, 1591 to 1641 s each, on the Mac's processor (JAX 0.11.2, JaxFNE 0.5.19). Every seed started once and the restart rule was not used. Before them the short session gave identical numbers in two processes, and the check on build seeds 0 and 1 passed. No stop rule was met in any condition. The analysis was run once, after the last seed. The measures `s` and `c`, recomputed from the stored single trials with separate code, agree with the stored ones to 4e-6, and the p values of the tested parts are the same.

The four finished seeds of OM-SPK-2 are not pooled with these. They were known when this repeat was planned; nothing was changed because of them.

| Condition | E rate (Hz) | PV rate (Hz) | Highest E / PV in 50 ms (Hz) | Command at limit in slot 4, highest | Intact error, whole trial / slot 4, highest | Weight norm at the end |
|---|---|---|---|---|---|---|
| `blocks/cue_and_force` | 8.3–10.5 | 30.9–35.9 | 17.2 / 51.0 | 0.11% | 0.10 / 0.18 | 0.63–0.66 |
| `blocks/force_only` | 6.7–8.6 | 27.4–31.9 | 12.8 / 41.8 | 0.12% | 0.22 / 0.44 | 0.69–0.75 |
| `blocks/no_memory` | 1.7–2.1 | 15.2–16.3 | 4.7 / 24.8 | 0.00% | 0.27 / 0.20 | 0.57–0.61 |
| `mixed/cue_and_force` | 8.4–10.5 | 31.2–35.9 | 17.2 / 50.2 | 0.11% | 0.10 / 0.19 | 0.63–0.67 |
| `mixed/force_only` | 6.7–8.6 | 27.4–31.9 | 12.7 / 41.2 | 0.12% | 0.25 / 0.58 | 0.66–0.72 |

The error limit is 0.5: for the whole trial in the conditions with memory, and for slot 4 only after block learning. The slot 4 value after mixed learning cannot be known in advance and has no limit. The weights did not change after training. JAX reports no memory use on a processor.

## All measures

Described, except the tested parts above. p values here are not corrected for their number. `s`: difference between contexts; `c`: direction of the prediction, both from the predicted force; `d`: differences of the motor impulse (plan, section 5).

| Condition | Measure | Mean [95% interval] | p | Mean, `AAAA` first | Mean, `AAAB` first | 8035 | 8036 | 8037 | 8038 | 8039 | 8040 | 8041 | 8042 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `blocks/cue_and_force` | `s_A` | +0.261 [+0.183, +0.340] | 0.008 | +0.319 | +0.203 | +0.175 | +0.379 | +0.326 | +0.251 | +0.127 | +0.276 | +0.183 | +0.372 |
| `blocks/cue_and_force` | `s_B` | +0.176 [+0.142, +0.209] | 0.008 | +0.189 | +0.162 | +0.153 | +0.224 | +0.191 | +0.237 | +0.152 | +0.117 | +0.153 | +0.178 |
| `blocks/cue_and_force` | `c_A` | +0.027 [−0.052, +0.107] | 0.453 | −0.023 | +0.078 | +0.055 | +0.067 | +0.069 | +0.005 | +0.198 | −0.038 | −0.011 | −0.126 |
| `blocks/cue_and_force` | `c_B` | +0.409 [+0.260, +0.559] | 0.008 | +0.531 | +0.288 | +0.274 | +0.535 | +0.448 | +0.482 | +0.081 | +0.430 | +0.346 | +0.676 |
| `blocks/cue_and_force` | `d_A` | +0.072 [+0.040, +0.105] | 0.008 | +0.071 | +0.073 | +0.097 | +0.127 | +0.116 | +0.062 | +0.026 | +0.022 | +0.055 | +0.073 |
| `blocks/cue_and_force` | `d_B` | +0.053 [+0.035, +0.070] | 0.008 | +0.051 | +0.055 | +0.059 | +0.072 | +0.028 | +0.042 | +0.083 | +0.024 | +0.050 | +0.065 |
| `blocks/force_only` | `s_A` | +0.587 [+0.512, +0.663] | 0.008 | +0.601 | +0.574 | +0.546 | +0.557 | +0.756 | +0.599 | +0.557 | +0.628 | +0.436 | +0.619 |
| `blocks/force_only` | `s_B` | +0.453 [+0.416, +0.489] | 0.008 | +0.444 | +0.461 | +0.440 | +0.482 | +0.470 | +0.371 | +0.495 | +0.422 | +0.440 | +0.503 |
| `blocks/force_only` | `c_A` | +0.219 [+0.115, +0.324] | 0.008 | +0.115 | +0.323 | +0.211 | +0.105 | +0.388 | +0.078 | +0.326 | +0.116 | +0.369 | +0.161 |
| `blocks/force_only` | `c_B` | +0.821 [+0.695, +0.947] | 0.008 | +0.930 | +0.712 | +0.775 | +0.933 | +0.838 | +0.893 | +0.727 | +0.933 | +0.508 | +0.961 |
| `blocks/force_only` | `d_A` | +0.078 [+0.035, +0.121] | 0.008 | +0.075 | +0.080 | +0.024 | +0.079 | +0.179 | +0.059 | +0.040 | +0.040 | +0.077 | +0.123 |
| `blocks/force_only` | `d_B` | +0.093 [+0.065, +0.120] | 0.008 | +0.094 | +0.092 | +0.070 | +0.133 | +0.110 | +0.082 | +0.065 | +0.041 | +0.122 | +0.118 |
| `blocks/no_memory` | `s_A` | +0.002 [−0.008, +0.012] | 0.641 | −0.001 | +0.005 | +0.003 | +0.014 | −0.013 | −0.006 | +0.022 | −0.004 | +0.006 | −0.007 |
| `blocks/no_memory` | `s_B` | −0.004 [−0.011, +0.002] | 0.172 | −0.001 | −0.008 | −0.008 | −0.004 | −0.014 | +0.009 | −0.012 | −0.001 | +0.004 | −0.007 |
| `blocks/no_memory` | `c_A` | +0.012 [+0.001, +0.023] | 0.047 | +0.006 | +0.019 | +0.025 | +0.017 | +0.003 | +0.006 | +0.022 | −0.012 | +0.026 | +0.012 |
| `blocks/no_memory` | `c_B` | −0.014 [−0.026, −0.003] | 0.031 | −0.007 | −0.022 | −0.031 | −0.007 | −0.029 | −0.002 | −0.012 | +0.007 | −0.017 | −0.026 |
| `blocks/no_memory` | `d_A` | +0.000 [−0.008, +0.009] | 0.938 | +0.002 | −0.001 | −0.016 | +0.009 | +0.000 | +0.012 | +0.011 | −0.003 | −0.001 | −0.010 |
| `blocks/no_memory` | `d_B` | −0.001 [−0.008, +0.006] | 0.719 | +0.003 | −0.005 | −0.009 | +0.007 | −0.010 | +0.008 | −0.009 | −0.001 | +0.010 | −0.001 |
| `mixed/cue_and_force` | `s_A` | +0.189 [+0.108, +0.271] | 0.016 | +0.256 | +0.122 | +0.105 | +0.284 | +0.222 | +0.212 | −0.002 | +0.274 | +0.164 | +0.255 |
| `mixed/cue_and_force` | `s_B` | −0.018 [−0.074, +0.038] | 0.484 | +0.015 | −0.050 | +0.010 | +0.034 | −0.022 | +0.097 | −0.063 | −0.022 | −0.126 | −0.051 |
| `mixed/cue_and_force` | `c_A` | −0.029 [−0.096, +0.037] | 0.359 | −0.003 | −0.056 | +0.021 | +0.040 | −0.060 | +0.047 | −0.026 | +0.029 | −0.157 | −0.130 |
| `mixed/cue_and_force` | `c_B` | +0.201 [+0.101, +0.301] | 0.016 | +0.274 | +0.128 | +0.095 | +0.278 | +0.261 | +0.261 | −0.039 | +0.223 | +0.195 | +0.334 |
| `mixed/cue_and_force` | `d_A` | +0.068 [+0.035, +0.102] | 0.016 | +0.075 | +0.062 | +0.082 | +0.124 | +0.091 | +0.078 | −0.011 | +0.035 | +0.084 | +0.065 |
| `mixed/cue_and_force` | `d_B` | +0.011 [−0.011, +0.033] | 0.281 | +0.008 | +0.014 | +0.043 | +0.021 | −0.021 | +0.010 | +0.045 | −0.017 | −0.012 | +0.019 |
| `mixed/force_only` | `s_A` | +0.330 [+0.247, +0.413] | 0.008 | +0.362 | +0.298 | +0.264 | +0.321 | +0.458 | +0.346 | +0.338 | +0.420 | +0.133 | +0.361 |
| `mixed/force_only` | `s_B` | +0.032 [+0.008, +0.057] | 0.039 | +0.033 | +0.031 | +0.022 | +0.040 | +0.021 | +0.049 | +0.023 | −0.025 | +0.059 | +0.069 |
| `mixed/force_only` | `c_A` | +0.025 [−0.052, +0.103] | 0.500 | +0.079 | −0.029 | −0.152 | −0.028 | +0.022 | +0.093 | +0.017 | +0.107 | −0.001 | +0.145 |
| `mixed/force_only` | `c_B` | +0.337 [+0.263, +0.411] | 0.008 | +0.316 | +0.358 | +0.438 | +0.389 | +0.457 | +0.301 | +0.345 | +0.288 | +0.193 | +0.285 |
| `mixed/force_only` | `d_A` | +0.046 [+0.005, +0.086] | 0.039 | +0.068 | +0.023 | −0.038 | +0.040 | +0.086 | +0.075 | −0.006 | +0.044 | +0.050 | +0.114 |
| `mixed/force_only` | `d_B` | +0.003 [−0.020, +0.026] | 0.750 | +0.004 | +0.002 | −0.011 | +0.013 | +0.002 | +0.016 | −0.033 | −0.032 | +0.049 | +0.020 |
| `cue_and_force, blocks minus mixed` | `s_A` | +0.072 [+0.033, +0.111] | 0.008 | +0.063 | +0.081 | +0.070 | +0.094 | +0.104 | +0.039 | +0.130 | +0.002 | +0.020 | +0.116 |
| `cue_and_force, blocks minus mixed` | `s_B` | +0.193 [+0.151, +0.235] | 0.008 | +0.174 | +0.212 | +0.143 | +0.190 | +0.212 | +0.139 | +0.215 | +0.138 | +0.278 | +0.229 |
| `cue_and_force, blocks minus mixed` | `c_A` | +0.057 [−0.027, +0.141] | 0.180 | −0.019 | +0.133 | +0.034 | +0.028 | +0.129 | −0.042 | +0.225 | −0.067 | +0.146 | +0.004 |
| `cue_and_force, blocks minus mixed` | `c_B` | +0.208 [+0.151, +0.265] | 0.008 | +0.257 | +0.160 | +0.179 | +0.257 | +0.188 | +0.221 | +0.120 | +0.208 | +0.152 | +0.342 |
| `cue_and_force, blocks minus mixed` | `d_A` | +0.004 [−0.015, +0.022] | 0.656 | −0.004 | +0.012 | +0.015 | +0.003 | +0.024 | −0.016 | +0.037 | −0.013 | −0.029 | +0.009 |
| `cue_and_force, blocks minus mixed` | `d_B` | +0.042 [+0.030, +0.054] | 0.008 | +0.043 | +0.041 | +0.016 | +0.051 | +0.049 | +0.032 | +0.037 | +0.042 | +0.062 | +0.046 |
| `force_only, blocks minus mixed` | `s_A` | +0.257 [+0.228, +0.287] | 0.008 | +0.239 | +0.276 | +0.282 | +0.236 | +0.298 | +0.254 | +0.219 | +0.208 | +0.304 | +0.258 |
| `force_only, blocks minus mixed` | `s_B` | +0.421 [+0.381, +0.460] | 0.008 | +0.411 | +0.430 | +0.418 | +0.441 | +0.449 | +0.323 | +0.472 | +0.447 | +0.381 | +0.434 |
| `force_only, blocks minus mixed` | `c_A` | +0.194 [+0.047, +0.341] | 0.023 | +0.036 | +0.352 | +0.363 | +0.133 | +0.366 | −0.015 | +0.309 | +0.009 | +0.370 | +0.017 |
| `force_only, blocks minus mixed` | `c_B` | +0.484 [+0.362, +0.606] | 0.008 | +0.614 | +0.354 | +0.337 | +0.544 | +0.381 | +0.592 | +0.382 | +0.645 | +0.316 | +0.675 |
| `force_only, blocks minus mixed` | `d_A` | +0.032 [+0.002, +0.062] | 0.047 | +0.007 | +0.057 | +0.062 | +0.039 | +0.094 | −0.016 | +0.046 | −0.004 | +0.027 | +0.009 |
| `force_only, blocks minus mixed` | `d_B` | +0.090 [+0.073, +0.106] | 0.008 | +0.090 | +0.090 | +0.081 | +0.121 | +0.108 | +0.065 | +0.097 | +0.074 | +0.073 | +0.098 |

Control block, mean motor impulse along A, B on its six omitted trials:

| Condition | 8035 | 8036 | 8037 | 8038 | 8039 | 8040 | 8041 | 8042 |
|---|---|---|---|---|---|---|---|---|
| `blocks/cue_and_force` | −0.066, +0.053 | −0.030, +0.054 | −0.067, +0.112 | +0.027, +0.105 | −0.005, +0.060 | +0.004, +0.100 | −0.088, +0.115 | −0.041, +0.143 |
| `blocks/force_only` | −0.050, +0.198 | +0.024, +0.210 | +0.031, +0.254 | −0.042, +0.158 | −0.053, +0.183 | −0.024, +0.246 | +0.080, +0.191 | +0.023, +0.246 |
| `blocks/no_memory` | −0.089, −0.007 | −0.106, +0.002 | −0.090, +0.008 | −0.097, +0.003 | −0.098, −0.006 | −0.101, +0.011 | −0.112, +0.011 | −0.089, −0.008 |
| `mixed/cue_and_force` | −0.034, +0.032 | +0.016, +0.060 | −0.024, +0.094 | +0.039, +0.101 | +0.018, +0.042 | +0.018, +0.073 | −0.049, +0.084 | +0.000, +0.119 |
| `mixed/force_only` | −0.032, +0.179 | +0.056, +0.167 | +0.064, +0.214 | +0.005, +0.145 | −0.008, +0.162 | +0.021, +0.193 | +0.092, +0.176 | +0.101, +0.176 |

## Files

`results/omission_theory/om_spk2b/`: `repeat1.json`, `repeat2.json`, `check.json`, start records, `analysis.json` and `seeds_compact.json`. The last holds each seed's summary, the predicted force on every omitted test trial and the SHA-256 of the full seed file; `tests/test_omission_spk2b_result.py` recomputes the claims from it. The full files `seed8035.json` to `seed8042.json` (2.8 MB each, every trial and the readout weights) are not in the history of `dev`; they are kept on the Mac that ran them and on the run branch `_temp_omission_spk2b_run`, like the series of WS-AUTH-2 and later; `analyse` and the atlas script need them. Pictures: `results/viz/OM-SPK-2B/raster_final.png` (seed 8042) and `atlas.png`. The wiring picture and the first raster are those of OM-SPK-1; the cell circuit is the same. No empirical omission data were read.
