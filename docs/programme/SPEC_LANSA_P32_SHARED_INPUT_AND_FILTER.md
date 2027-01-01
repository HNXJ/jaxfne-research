# LANSA P32: do shared spikes and the filter of the dendrites make the difference between the bands?

Declared 2026-12-30, after P31 and an exploratory look at its first three wirings, and before any scored P32 run. Seeds 2201 to 2208, not used before for LANSA; no others are scored.

P31: independent Poisson cells that act through the connections of the network (`shared`) give the difference between the alpha/beta and the gamma depth profile (slope 0.18 to 0.26 log10 units per thickness; template 0.31); the same input without
shared targets does not. Exploratory (`scripts/explore_lansa_p31_shared_input.py`, wirings 2101 to 2103, `shared` only): with a source of its own for every connection the slope is -0.03 to 0.05; with one distribution of dendrites in all layers 0.01 to 0.04;
without delays, with one synaptic time course, with targets redrawn within their layer, with inputs that lost their layer or with equal cell numbers it stays (0.09 to 0.35).

## Why something must filter

With independent Poisson cells $j$ of rate $\nu_j$ and fixed driving forces, as in `shared`, $P(z,\omega)=\sum_j \nu_j |\sum_i w_{ij} e^{-i\omega d_{ij}} s_{ij}(\omega) h_{ij}(z,\omega)|^2$, where $d$ is the delay, $s$ the synaptic time course and $h$ the potential of the
target's cable per unit input. In a medium that does not depend on frequency, $h$ depends on frequency only through the capacitance of the membrane. If $h$ does not depend on $\omega$, all $s$ are equal and all $d$ are equal, then
$P(z,\omega)=|s(\omega)|^2 A(z)$ and the difference between the bands is the same at every depth, for any wiring, any cell numbers and any dendrites. So the difference must come from dendritic filtering (F), unequal time courses (T) or unequal delays (D), or, in the
network, from what `shared` leaves out: correlated spikes, spike trains that are not Poisson and driving forces that vary. This series removes them one at a time and together.

## Runs

The base circuit of P22 at 0.2 ms, simulated once per seed, as in P31. Cable variants change only the computed field, not the spikes or the synaptic currents.

| cables | definition |
|---|---|
| own | the dendrites of the model |
| frozen | the same dendrites, with their transmembrane currents at 35 Hz used at every frequency: no filtering across the bands, but dipoles of the size they have between the bands |
| static | the same with the currents at 0 Hz, that is without capacitance; longer dipoles in deep cells. Reported without a rule |
| same | one distribution of dendrites and one soma size in all layers (`same_dendrites` of P30) |

| source of power | wiring | cables |
|---|---|---|
| network | the simulated currents | own, frozen, static, same |
| shared | all eight combinations of F (own or frozen), T (time courses of the model, or 6 ms with the same mean power gain over 10 to 100 Hz for each connection) and D (delays of the model, or none) | own, frozen |
| shared | full wiring | static, same |
| shared | `own_cell`: every connection has a source of its own | own |
| shared | `split2`, `split4`, `split8`: the E cells that a cell reaches (24 on average) divided at random among 2, 4 or 8 independent sources at the same rate | own |

Rates for `shared` are those of the simulation. Media uniform and csf, references none, pia and shank (six views), line and point source, scores as in P30 and P31.

## Rules

"Present" and "small" as in P31 (small: the 95% interval of `slope` within a third of the template's slope of zero, both electrode models). "Lowered": the 95% interval of the paired change of `slope` lies below zero with both electrode models and the
Holm-corrected p (all 30 tests of Y1 to Y3 together, line source) is below 0.05. Y4 is not corrected. A row is "not answered" in a view where its unchanged source (network or shared, own cables) is not present.

| id | question | rule, by view |
|---|---|---|
| Y1 | Are shared spikes needed? | shared: `own_cell` minus full, "lowered" or "not shown"; `own_cell` "small" or "not small" |
| Y2 | Is the filter of the dendrites needed? | frozen minus own, for `shared` and for the network: "lowered" or "not shown"; frozen "small" or "not small" |
| Y3 | Must dendrites differ between layers? | same minus own, for `shared` and for the network: "lowered" or "not shown"; same "small" or "not small" |
| Y4 | Is the filter enough? | shared with F alone (one time course, no delays): "present" or "not shown", and "small" or "not small" |

Reported without a rule: all combinations of F, T and D, the splits, network minus shared, all other scores, rates and drive.

What the paper will say:

- Y1 "lowered" and "small": with independent spikes, nothing of relevant size is left unless a spike reaches several cells. This is said of independent spikes only. "Lowered" and not small: shared spikes give part of it, with its size.
- Y2 and Y3 in the same way, for `shared` and for the network separately. Only if Y2 is "lowered" for both in a view does the paper say that the filter of the dendrites contributes in the network there.
- "The filter of dendrites that differ between layers, together with shared spikes, makes the difference" is written for a view, and for a source (`shared` or network), only if its rows of Y1 (always `shared`), Y2 and Y3 are "lowered" and "small" and Y4 is "present" and not "small". Where a row is "lowered" but not "small", the paper says "contributes to", with the size that is left.
- "Not shown" is not read as absence: the change is given with its interval. Only a change whose 90% interval lies within 0.10 (as in P30) is called smaller than that.
- A statement without a named view needs all six views.
- The exploratory analysis is named as what led to this test. The rows Y1 and Y3 for `shared` were seen there on other wirings, and Y3 for the network can be read from P30; Y2 and Y4 were not computed before. The exploration used equal charge for its single time course.

No seed is repeated, dropped or added after its scores are seen.

Limits: as in P31. Passive, unbranched cables with one membrane time constant (20 ms); E cells as the only sources of the field; 5,000 cells, so a spike reaches fewer targets than in cortex; the split arms show how the size depends on that number within the model only.
Frozen and static cables are controls, not biological states. In `same`, cables still end at the pia, so superficial ones are cut shorter; the lengths after the cut are stored. The currents of the external input are left out of every field.
