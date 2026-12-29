# LANSA P24: do the inputs of excitatory cells matter by their layer or by their distance?

Declared 2026-12-28, before any scored P24 run. HN, 2026-12-28: "run the scrambled inputs split, layer vs distance".
Seeds 1301 to 1308, not used before in this repository, are run on that word; no others.

P23 permuted the sources of all synapses onto excitatory cells. The superficial gamma gradient reversed (`r_gm40` change
-0.78 line, -0.72 point). That permutation lost the layer of each input and its horizontal distance together. P24 separates them.

The circuit, drive calibration, simulation and scores are those of P23 (its base arm, 5 s simulated, pial reference, seven probes, line
and softened point source). P5 to P23 keep their records.

## Arms

Sources are swapped between pairs of synapses of one receptor onto excitatory cells. Every target keeps its number of inputs per
receptor, every source its number of outputs per receptor; weights and delays stay with the synapse. No swap makes a cell its own
input or gives a target the same source twice.

| arm | layer of each input | horizontal distance of each input |
|---|---|---|
| base | as built | as built |
| both_kept | kept: a target keeps its inputs per layer | kept: each synapse stays in its 0.05 mm ring |
| layer_lost | free | kept |
| distance_lost | kept | free |
| both_lost | free | free |

both_kept is the control: only the identity of the source and its exact depth within the layer are lost. both_lost repeats the P23
arm in new seeds. Inputs onto inhibitory cells are unchanged in every arm.

Mixing was checked on the wiring of seed 1, without simulation. Inputs from the target's own layer: 78% in base, both_kept and
distance_lost, 43% in layer_lost, 40% in both_lost. Mean horizontal distance: 0.23 mm in base, 0.24 mm in both_kept and layer_lost, 0.68 mm in the other two.

Limits set by the design:
- Receptors tied to a layer (PV onto deep cells, superficial excitatory onto deep tufts) keep that layer in every arm, as in P23.
- PV cells are few, so with rings kept their inputs mix less across layers: 70% stay in the own layer in layer_lost, 60% in both_lost.
- "Distance" is horizontal. Depth within a layer is lost in every arm, so its effect falls in the control.
- Delays stay with the synapse and no longer match the new distance.

## Contrasts, per score (`r_gm40`, `r_ab`), paired over 8 seeds

| contrast | meaning |
|---|---|
| identity = both_kept - base | what the rewiring does by itself |
| layer = layer_lost - both_kept | effect of losing the layer |
| distance = distance_lost - both_kept | effect of losing the distance |
| both = both_lost - both_kept | effect of losing both |
| layer_minus_distance = layer_lost - distance_lost | which loss changes the score more |
| interaction = both_lost + both_kept - layer_lost - distance_lost | whether the two losses add |

Verdicts use the P23 rule and limit (0.10), with Holm over the six contrasts within one score: "matters", "does not matter (within the
limit)", "no reliable effect; not settled". The question is about `r_gm40`; `r_ab` is secondary.

- **Layer, distance or both** carries the P23 effect if its own contrast matters with a negative sign for `r_gm40`.
- One is called the larger only if layer_minus_distance matters and the loss it favours is itself one that matters.
- If identity matters, the rewiring itself changes the motif; the other contrasts still stand, because they compare with both_kept.
- If both does not matter, P23 did not repeat, and the split is not interpreted.
- The score is a correlation, bounded by -1 and 1. An interaction is therefore about the score and need not be one in the circuit.

## Firing rates

Drive is calibrated in each arm to the same rate targets. Mean rates of all 12 cell groups are reported for every arm. If the mean over seeds of a
group differs from base by more than 10%, the arm is named as unmatched in every report, and a contrast that uses it is
described as wiring and rates together. Its verdict is still reported. No seed is repeated or dropped for this.

## Running

Nothing is changed after the first scored seed. Seeds run one at a time on HN's Mac under a 32 GB limit; a finished seed is saved and not
repeated; a stopped seed is started again from the same code. A trial on seed 1 (1 s analysed, one calibration step) checks only that
the code runs and is not scored. Rasters of all five arms at seed 1301 are the lineage's V1; V0 is that of the unchanged circuit (P5, Figure 3).
