# Depth: results

Rules: [SPEC_DEPTH.md](SPEC_DEPTH.md). Earlier results: [RESULTS.md](RESULTS.md).

## Test 10: 14 levels in the small model (2026-12-27, study commit `db407f4b`, jaxfne `9c9d3ca1`)

**By the rule of SPEC_DEPTH.md: supported.** 12 of 12 paired networks pass, none of the 24 paired and unpaired networks has an sd above 1 Hz, and no unpaired network learned the pair. 12 of 12 shows a pass rate above 0.78
(one-sided 95 %) for networks of this small model: 5,184 cells with the learned input of 14 levels. It is a reason to test the setting at size, no evidence about size.

| Over 12 networks | paired | unpaired | untrained | weaker (old inhibition) |
|---|---|---|---|---|
| B, mean of four times (Hz) | 2.93 (2.68 to 3.27; limit 2) | -0.22 to 0.26 | -0.05 to 0.07 | 2.74 (0.97 to 3.88) |
| D, mean of four times (Hz) | -0.24 to 0.26 | -0.10 to 0.29 | -0.07 to 0.02 | -0.16 to 0.22 |
| largest sd of a network (Hz) | 0.59 to 0.71 (limit 1) | 0.63 to 0.75 (limit 1) | 0.22 to 0.33 | 4.27 to 4.65 |
| in-group byte at 32 s | 3.54 to 3.59 | 3.72 to 3.73 | below 0.01 | 3.35 to 3.39 |
| A-B byte at 32 s | 3.50 to 3.59 | 0.07 to 0.10 | below 0.01 | 3.23 to 3.32 |
| C-D byte at 32 s | 0.04 to 0.05 | 0.07 to 0.10 | below 0.01 | 0.04 to 0.05 |

- **The stronger E→PV weight is needed at c = 5, by the rule fixed for this question:** 12 of 12 networks with the old inhibition (0.30 nS, 173 pA) have an sd above 1 Hz.
- **But that burst mostly calms by itself.** Above 1 Hz were 12 of these 12 networks at 1 s, 8 at 8 s, none at 16 s and one at 32 s. While they burst their in-group byte fell by up to 0.10 and their A-B byte by up to 0.22, and after that they were calmer.
  At 16 and 32 s their sd is 0.69 to 1.04 Hz, still above the 0.50 to 0.71 Hz of the paired networks. Their B in the table includes the readouts during the burst, where single values lie between -5.1 and 6.0 Hz, so it is no sign of equal recall.
  So the old inhibition fails the limit at first and then calms at slightly smaller weights. That the smaller weights end the burst is inferred, not tested. This was not predicted.
- **The weights hold.** From 1 to 32 s no in-group, A-B, A→B, C-D or cross mean of a paired or unpaired network moved by 0.001 byte or more.
- **The price stays.** 20 cues to B alone take the A→B byte from about 3.5 to 0.91-1.01, and B to 0.28-0.97 Hz. 60 cues to A alone leave A→B at 3.47 to 3.60 and B at 2.68 to 3.43 Hz, but erase most of the link into the cued group: the mean of
  both directions falls to 2.17-2.28, so B→A is left at about 0.9 byte (derived). Test 11 is about this price.
- **Prediction.** Supported was given 0.80, and "weaker bursts in at least 10 of 12" 0.85; both came true. The network-to-network spread of B is smaller here (sd 0.17 Hz) than in tests 7 and 8 (about 0.5 Hz).
- Before the 48 runs the program repeated the exploratory network of seed 1 exactly at 1 and 8 s.
- Not seen: sd comes from frozen copies at the four times. The learning network is not recorded, so a burst during training or before 1 s would be missed.
- Not tested: a network in which all 14 levels are built, more than one input per cell and level, more than 32 s, noise, several stored pairs. The weight was set by hand for this depth; in the exploratory runs the same setting burst at first at 16 levels.

The verdict and every number above were recomputed from the raw runs by a second reader.

Raw numbers: `data/depth_test10.json.gz` (verdict and all 48 runs).
