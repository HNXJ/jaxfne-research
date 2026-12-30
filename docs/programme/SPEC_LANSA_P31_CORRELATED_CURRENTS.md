# LANSA P31: does the difference between the bands come from correlated currents, and does it need the 25 Hz rhythm?

Declared 2026-12-30, after P30 and before any scored P31 run. Seeds 2101 to 2108, not used before for LANSA; no others are scored.

P30 found the difference between the alpha/beta and the gamma depth profile in the network in all six views (slope 0.16 to 0.35 log10 units per thickness; template 0.31), and did not show it in the power of the same currents
without cross-power between cells (slope -0.02 to 0.05). An exploratory look at stored maps with the pial reference (`scripts/explore_lansa_p26_band_contrast.py`) gave: uncoupled noise at the rates of the network -0.04 and 0.01;
the network without its 25 Hz rhythm 0.39 and 0.38 (0.30 and 0.29 with it); and 0.25 and 0.21 after the inputs to E cells lost their layer, which reverses gamma. If this holds, the motif has two parts: a depth profile that all frequencies share,
and a difference between the bands that recurrent connections make. That would be a main statement of the paper, so it is tested here on new seeds and in all six views.

## Runs

| circuit | definition |
|---|---|
| base | unchanged circuit of P22 |
| loop_open, no_middle_e | the two cuts of P26, which remove the 25 Hz rhythm |
| both_kept, layer_lost | the pair of P24 and P25: inputs to E cells rewired with their layer and distance kept, or with their layer lost |

0.2 ms; simulation, calibration, dendrites, probes and electrode models as before; views and scores (`contrast`, `slope`, `tilt`, `r_ab`, `r_gm40`) as in P30: media uniform and csf, references none, pia and shank.

| source of power | meaning |
|---|---|
| network | power of the summed currents of all E cells |
| layers | power of each layer's summed currents, added over the layers: cross-power within a layer kept, between layers left out |
| self | power of single cells, added: no cross-power |
| noise | uncoupled Poisson input with the input numbers and firing rates of `base` (equation 2 of the paper), same cells and cables |
| shared | the same independent Poisson cells, but acting through the connections of `base`: one spike reaches all targets of its cell, with each connection's weight and delay. The power adds over presynaptic cells, not over connections. This is the common input that the wiring gives with independent spikes |

## Rules

"Present" as in P30: the 95% t intervals of `contrast` and of `slope` lie above zero with both electrode models, by view. "Small": the 95% interval of `slope` lies within a third of the template's slope of zero, on both sides, with both electrode models.

| id | question | rule |
|---|---|---|
| W1 | Is the difference there without the rhythm? | R1 of P26 decides whether the rhythm is there in base and removed by a cut. If so, and if the difference is present in base in that view: `present` or `not shown` for each cut, else "not answered". Also the change, cut minus base, of `contrast` and `slope`, read as V2 of P30 (within 0.10, changed, not settled) |
| W2 | Do uncoupled inputs, shared connections or single cells give it? | `noise`, `shared` and `self` of base, by view: "present" or "not shown", and "small" or "not small" |
| W3 | Does correlation between cells add it? | base, network minus `noise`, minus `shared` and minus `self`, `slope`, by view: "added" if the 95% interval is above zero with both electrode models and the Holm-corrected p (18 tests, line source) is below 0.05 |
| W4 | Does the loss of the layer change it? | layer_lost minus both_kept, by view: `contrast` and `slope` read as V2 of P30; `tilt` as V4 of P30 (steeper or flatter, Holm over six views); layer_lost itself "present" or "not shown" |
| W5 | Is it there without cross-power between layers? | `layers` of base: "present" or "not shown", by view. Network minus `layers` is given without a rule |

Reported without a rule: all scores of every circuit and source, `contrast` and `slope` of the alpha/beta band without 20 to 28 Hz, spike power at 20 to 28 Hz of middle E cells, the highest spike power of each group of E cells from 10 to 30 Hz (the spectra of all 12 groups are stored), rates and drive. The 95% intervals behind "changed" in W1 and W4 are not corrected for their number; the paper says so.

What the paper will say:

- W1, present in a view for both cuts: the difference does not need this rhythm there. Not shown for a cut: the difference is "not shown without these connections"; it is said to depend on them only if the change, cut minus base, is "changed" and below zero. The title and the abstract then say so. The rule is about this rhythm; other
  collective activity remains (in P26 middle E cells kept up to 13 times the power of independent cells between 10 and 30 Hz), and the paper says that with the values of this series. Not answered: no statement for that view. The change, cut minus base, is reported with its reading;
  "changed and within the limit" is written as a change smaller than 0.10.
- W2 and W3 by view. Only where base is present, noise, shared and self are all "small" and W3 is "added" for all three does the paper say that the difference comes from the activity of the coupled network beyond common input. If shared is "present" and not small, the paper says that
  the pattern of connections gives part of the difference already with independent spikes, with its size; if noise is, that unequal sources do; if self is, that the power of single cells in the network does, whose currents already carry the effect of recurrence.
  "Not shown" and not small: the size is given with its sign and nothing is said about the origin in that view. "Present and small" is reported as such, not as absent. "Small" with W3 "not shown": no statement about the origin.
- W4: the loss of the layer is said to act on the shared profile and to change the difference by less than 0.10 only where `contrast` and `slope` are both within the limit and `tilt` is steeper or flatter. Else each result is stated by itself.
- W5, present: the difference is there without cross-power between layers in that view, with its size against the network. Nothing is said about how much is enough. Not shown: not claimed.
- A statement without a named view is made only if all six views agree.
- Finite size (5,000 cells), the two bands, log power, passive cables and E cells as the only sources of the field are limits of every statement here.
- P30 and the exploratory analysis are named as what led to this test.

No seed is repeated, dropped or added after its scores are seen.

Limits: as in P28 and P30. `noise` and `shared` use fixed driving forces; `noise` uses the mean input numbers of a layer, `shared` the connections themselves. Both use the mean rate of a group for each of its cells, Poisson spikes and a synaptic filter at 1 ms steps. Network minus `shared` therefore holds, besides correlated spiking,
varying driving forces, unequal rates within a group, spike trains that are not Poisson (refractory period, adaptation) and the effect of the external drive on the membrane. The paper names these and writes "activity of the coupled network beyond common input", not "synchrony". `self` keeps the recorded currents, whose spectra already carry the effect of recurrence on single cells, so network minus `self` isolates cross-power and network minus `noise` the whole effect
of the simulation. The current of the external input is left out of every field.
