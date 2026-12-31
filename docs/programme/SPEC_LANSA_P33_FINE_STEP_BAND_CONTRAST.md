# LANSA P33: the difference between the bands at 0.05 ms and with the external input in the field

Status: draft, not yet declared. No scored run may start before this line says "declared" with a date. Seeds 2401 to 2408, not used before; no others are scored. The smoke run uses seed 2499.

Two independent reviewers of the paper named the same gap. The difference between the alpha/beta and the gamma depth profile (P30 to P32) and the removal of the 25 Hz rhythm (P26, P31) were simulated only at a step of 0.2 ms; and the field leaves out the synaptic currents of the external input,
which are large, independent between cells and could hide the difference. Both are tested here on new seeds.

## Runs

| circuit | step | definition |
|---|---|---|
| base | 0.05 ms | unchanged circuit of P22 |
| loop_open, no_middle_e | 0.05 ms | the two cuts of P26, which remove the 25 Hz rhythm |
| base_coarse | 0.2 ms | base of the same seed, for the paired change with the step |

Simulation (5 s, first second discarded), calibration at the step of the run, delays (multiples of 0.2 ms at both steps), dendrites, probes, electrode models and scores as in P25, P30 and P31. Six views: media uniform and csf, references none, pia and shank.

| field | meaning |
|---|---|
| network | the recorded currents of the connections between cells, as in all earlier series |
| full | the same with the recorded current of the external input, all of it on the basal dendrites |
| full_apical | the same, but in superficial and deep cells half of the external input acts on the apical part, at 0.70 to 0.90 of the cable; both halves carry the same recorded current of the cell (base only) |
| same, full_same | both with one distribution of dendrites and one soma size in all layers (base only) |
| external | the current of the external input alone, basal (base only) |

The simulated cells are points, so the place of the external input changes the field only, not the spikes. Its place in the tissue is not known; `full` and `full_apical` are two cases, and neither is preferred.

`noise` and `shared` of P31 are computed from rates and connections and have no time step; they are not repeated.

## Rules

"Present": the 95% t intervals of `contrast` and of `slope` lie above zero with both electrode models, by view (P30). "Small": the 95% interval of `slope` lies within a third of the template's slope of zero with both models (P31). Readings of a change, with a limit of 0.10 (`contrast` in units of correlation, `slope` in
log10 units per thickness), as V2 of P30: "changed" (95% interval on the same side of zero with both models), "within the limit" (90% interval inside, both models), both, or "not settled".

| id | question | rule |
|---|---|---|
| Z1 | Is the difference there at 0.05 ms? | base, `network`, `full` and `full_apical`, by view: "present" or "not shown" |
| Z2 | Does the step change it? | base minus base_coarse, `contrast` and `slope` of `network`, by view: reading |
| Z3 | Does the external input change it? | base, `full` minus `network` and `full_apical` minus `network`, `contrast` and `slope`, by view: reading |
| Z4 | Do dendrites that differ between layers contribute in the network? | same minus network, and full_same minus full, `slope`, by view where the unchanged field is present, else "not answered": "lowered" if the 95% interval lies below zero with both models and Holm p < 0.05 (12 tests, p the larger of the two models), else "not shown"; and "small" or "not small" for what is left |
| Z5 | Is the difference there without the 25 Hz rhythm? | the rhythm is "present" if the 20 to 28 Hz spike power of middle E cells of base is above 5 times that of independent cells in every seed; a cut "reduces" it if this power is at least 80% lower in every seed and the 95% interval of its mean lies below 5. Then, by view where base is present: "present" or "not shown" for `network` and `full`, and the reading of cut minus base; else "not answered" |

A test whose two models differ in the sign of the mean counts in its Holm family with p = 1. The 95% intervals behind "changed" in Z2, Z3 and Z5 are not corrected for their number; the paper says so.

The rule for "reduces" differs from "removes" in P26 and P31, where every single seed had to stay below 5. In P31 one seed of each cut reached 5.2 and 5.4 and the question stayed open. The rule here asks about the mean and is easier to meet; the paper says that it was changed after P31, writes "reduced to below the limit on average", not "removed", gives the values of all seeds and names each seed above 5.

Reported without a rule: all scores of P31, `external`, the change of `full` with the step, rates, external input, the mean spike spectra of all 12 groups, and for all E cells the highest power between 10 and 30 Hz. Each group whose mean rate differs by more than 10% between base and base_coarse or between a cut and base is listed; if there is one, the paper says that this comparison also holds a difference in rate.

What the paper will say:

- Z1 "present" in a view: the difference is there at the finer step. "Not shown" for `network` in a view where P30 to P32 had it: the statement for that view is withdrawn from the main text and both results are given. "Not shown" for `full` or `full_apical` where `network` is present: the paper says that the difference is present in the field of the recurrent currents and is not shown in that view once the external input acts there. The reverse case is written with the same words. If only one of the two is present, the paper says that it depends on where the external input acts.
- Z2, Z3 and Z5 by their readings, with the interval. "Not settled" is written as such.
- Z4: "contributes to" needs "lowered", for `network` and for `full` separately. With "small" as with "not small" the paper gives what is left next to the unchanged field. `same` has one distribution of dendrites and one soma size, so the statement is about both. "Not shown": for that view the paper keeps the statement about dendrites only for independent cells (P32).
- Z5: the statement is about this rhythm; the slower synchrony that is left is given with its size. Each cut is read by itself. If the rhythm is not present in base, or the cut does not reduce it by the rule, the question stays open for that cut. "Not shown" for a cut is written as "not shown without these connections"; dependence on them is stated only if the change of the slope is "changed" (also "changed and within the limit") and below zero.
- A statement without a named view needs all six views. The title names no view. It stays only if, in all six views, Z1 is "present" for `network`, `full` and `full_apical` and Z4 is "lowered" for `network` and for `full`, and if no cut that reduces the rhythm has, in any view, `network` or `full` "not shown" with a slope that is "changed" (also within the limit) and below zero. If one of these fails, title and abstract change and name what failed.

No seed is repeated, dropped or added after its scores are seen.

Limits: 0.05 ms is four times finer, not converged by proof; delays keep their 0.2 ms grid; single precision. The external input is independent between cells by construction, which need not hold for real input; a shared input could raise or lower the difference, and this is not tested. The two steps differ in more than precision: a conductance is held constant over each step, so at 0.05 ms the charge of an AMPA input is 3.6% smaller (PV 0.9 to 1.9%, VIP 0.9%, SST 0.5%) and the calibration makes up for it with more external input; the ephaptic current follows one step later; and the external spikes are drawn anew, so base minus base_coarse also holds the noise of two draws. In `full_apical` the two halves are in phase; two independent inputs would give another field. The cut no_middle_e also takes a current out of the field, and more external input takes its place, which only `full` contains. The other limits are those of P26, P30 and P31.
