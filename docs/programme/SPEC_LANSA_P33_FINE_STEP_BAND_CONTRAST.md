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
| full | the same with the recorded current of the external input, which acts on the basal dendrites |
| same, full_same | both with one distribution of dendrites and one soma size in all layers (base only) |
| external | the current of the external input alone (base only) |

`noise` and `shared` of P31 are computed from rates and connections and have no time step; they are not repeated.

## Rules

"Present": the 95% t intervals of `contrast` and of `slope` lie above zero with both electrode models, by view (P30). "Small": the 95% interval of `slope` lies within a third of the template's slope of zero with both models (P31). Readings of a change, with a limit of 0.10 (`contrast` in units of correlation, `slope` in
log10 units per thickness), as V2 of P30: "changed" (95% interval on one side of zero, both models), "within the limit" (90% interval inside, both models), both, or "not settled".

| id | question | rule |
|---|---|---|
| Z1 | Is the difference there at 0.05 ms? | base, `network` and `full`, by view: "present" or "not shown" |
| Z2 | Does the step change it? | base minus base_coarse, `contrast` and `slope` of `network`, by view: reading |
| Z3 | Does the external input change it? | base, `full` minus `network`, `contrast` and `slope`, by view: reading |
| Z4 | Do dendrites that differ between layers contribute in the network? | same minus network, and full_same minus full, `slope`, by view where the unchanged field is present, else "not answered": "lowered" if the 95% interval lies below zero with both models and Holm p < 0.05 (12 tests, p the larger of the two models), else "not shown"; and "small" or "not small" for what is left |
| Z5 | Is the difference there without the 25 Hz rhythm? | the rhythm is "present" if the 20 to 28 Hz spike power of middle E cells of base is above 5 times that of independent cells in every seed; a cut "removes" it if this power is at least 80% lower in every seed and the 95% interval of its mean lies below 5. Then, by view where base is present: "present" or "not shown" for `network` and `full`, and the reading of cut minus base; else "not answered" |

A test whose two models differ in sign counts in its Holm family with p = 1.

The rule for "removes" differs from P26 and P31, where every single seed had to stay below 5. In P31 one seed of each cut reached 5.2 and 5.4 and the question stayed open. The rule here asks about the mean and is easier to meet; the paper says that it was changed after P31, and gives the values of all seeds.

Reported without a rule: all scores of P31, `external`, rates, external input, and for all E cells the highest spike power between 10 and 30 Hz.

What the paper will say:

- Z1 "present" in a view: the difference is there at the finer step. "Not shown" for `network` in a view where P30 to P32 had it: the statement for that view is withdrawn from the main text and both results are given. The same holds for `full`: the paper then says that the difference is a property of the recurrent currents and is not shown in the whole field there.
- Z2, Z3 and Z5 by their readings, with the interval. "Not settled" is written as such.
- Z4: "contributes to" needs "lowered", for `network` and for `full` separately.
- Z5: the statement is about this rhythm; the slower synchrony that is left is given with its size. If the cut does not remove the rhythm by the rule, the question stays open.
- A statement without a named view needs all six views. The title stays if Z1 is "present" in all six views for `network` and in csf/none and uniform/pia for `full`; if not, it changes.

No seed is repeated, dropped or added after its scores are seen.

Limits: 0.05 ms is four times finer, not converged by proof; delays keep their 0.2 ms grid; single precision. The external input is independent between cells by construction, so `full` is a lower bound for the difference if the real input is shared, as far as the shared part resembles the recurrent one. The other limits are those of P30 and P31.
