# LANSA P26: do the two gradients need the network's own 25 Hz rhythm?

Declared 2026-12-30, before any scored P26 run. Seeds 1501 to 1508, not used before for LANSA; no others are scored.

The maps of P25 showed a narrow band near 25 Hz with its own depth profile. An exploratory repeat of the eight unchanged circuits (`run_lansa_p25_rhythm.py`)
found a rhythm in the middle layer: the spike count of its E cells had about 60 times the power of independent cells at 25 Hz, at both time steps. Nothing in the
model was tuned to produce it. It lies inside the alpha/beta band (10 to 30 Hz), so the paper must say whether the gradients depend on it.

## Choice of the cut

Two unscored trials (seeds 1 and 2) compared four cuts with the unchanged circuit at recalibrated drive. Only the spike spectra and rates were printed; no score of a
gradient was computed or seen. Without the connections from middle E to middle PV cells (6% of all connections) the power of the middle E cells at 20 to 28 Hz fell from
35.5 to 3.0 and from 44.8 to 3.4 times the independent level. Without PV to E connections it also fell, but power at 10 to 18 Hz rose. Without E to E connections the
rhythm grew. Without both E to PV and E to E it fell to 3.8 and 4.2, with the flattest spectrum.

## Runs

| circuit | definition |
|---|---|
| base | unchanged circuit of P22 |
| loop_open | without connections from middle E to middle PV cells (main test) |
| no_middle_e | without connections from middle E cells to middle PV and to middle E cells (second test) |

Simulation, scores, dendrites, probes, operators and the pial reference are those of P25 at 0.2 ms, in jaxfne 0.5.17 on a processor. The drive is calibrated in every circuit by the same
rule, so external input replaces what was removed.

## Rules

Rhythm: power of the spike count of middle E cells at 20 to 28 Hz, divided by the level of independent cells at the same rate.

| id | question | rule |
|---|---|---|
| R1 | Is the rhythm there, and does the cut remove it? | present in base if above 5 in every seed; removed if, in every seed, at least 80% lower than in base and not above 5. If not removed, R2 is not answered for that cut |
| R2 | Are the gradients present without the rhythm? | a gradient counts as present if the 95% t interval of `r_ab` and of `r_gm40` lies above zero with both operators, each gradient on its own; not answered for a gradient that base does not have |
| R3 | Does the cut change a gradient? | `r_ab` and `r_gm40`, cut minus base: "changed" if the 95% intervals exclude zero on the same side with both operators and the Holm-corrected p (four tests: two cuts, two gradients, line source) is below 0.05; "within the limit" if both 90% intervals lie within 0.10; both may hold; else "not settled" |
| R4 | Do the rates match? | every cell group within 10% of base (mean over seeds); others are named |

Reported without a rule: `ssim_100`; the scores against V1 alone; `r_ab` computed without 20 to 28 Hz; the spectra of all cell groups; the highest value between 10 and 30 Hz in
each E group, because a weaker or slower rhythm can remain; field power at 20 to 28 Hz over its flanks (10 to 15 and 35 to 45 Hz) in each layer; the scores of the same currents
without cross-power between cells; and the drive.

If a gradient is not shown without the rhythm, the paper says that this gradient depends on the middle-layer loop that makes the rhythm, does not claim that it is independent of a rhythm, and
its title, abstract and conclusions are changed to fit.
No seed is repeated, dropped or added after its scores are seen, and every verdict is reported.

Limits: the cut also removes the feedback that these connections give apart from the rhythm, so a change does not single out the rhythm as its cause. Presence of a gradient after
the cut shows that the rhythm is not needed for it. Weaker, broader rhythms remain (below 20 Hz; in the trials up to 10 times
the independent level without E to PV connections), and other loops are not tested. `no_middle_e` also removes a current that the electrode sees, that of middle E cells onto middle E cells, and
replaces it by external input, which is not part of the computed field; `loop_open` does not, because PV cells do not contribute to the field.

An outside reviewer read this plan and the code before any scored run; the threshold of 5 in "removed", the condition on base in R2, the wording on what absence means and the added reports follow from that.

Correction, 2026-12-30, after the runs: at 25 Hz the mean power of the middle E cells in P25 was 71 (0.2 ms) and 68 (0.05 ms) times the independent level, not "about 60" (that was the value at 24 and 26 Hz). No rule used it.
