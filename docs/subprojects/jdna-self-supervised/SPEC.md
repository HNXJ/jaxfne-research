# Self-supervised prediction in JDNA-grown circuits: specification

Status: stage 0 fixed before its run. Stages 1 to 3 are a plan; each gets its own fixed rules before it runs.

## Question

A JDNA genome grows into a spiking circuit that stores which groups were cued together (`docs/subprojects/jdna-contest`; larger circuits in the jaxfne lane `learning_scale`). Can such a circuit, given only an unlabelled stream and a local plasticity rule, learn to predict what comes next? "Self-supervised" here means that the only teaching signal is the circuit's own later input: no label, no reward, no error sent from outside.

## Why the present rules may not do it

Take a transition i → j, with x_i the trace of the source. Write J for the joint frequency of the transition.

| Rule | Change at a target spike | Change at a source spike | Resting weight, up to a constant |
|---|---|---|---|
| pair (kernel default) | + a₊ x_i | - a₋ x_j | none; grows with J until it meets the bound |
| target-gated (`instar_rate`, branch `_temp_jdna_gated_rule`) | + a x_i - h w | none | P(i came before, given j): backward |
| source-gated (new here) | + a x_i | - h w | P(j comes next, given i): forward |

Prediction needs the forward probability. The target-gated rule is the one that keeps weights at rest in jaxfne test 8, but by this derivation it stores the backward one. That agrees with a price recorded there: cues to B alone erase A→B, while cues to A alone leave it. A paired protocol cannot separate the three, because with pairs both probabilities are 1.

## The stream that separates them

Each trial shows two items, one directly after the other. Six transitions, equally frequent (J = 1/6):

- convergent: A→D, B→D, C→D. Forward 1, backward 1/3.
- divergent: E→F, E→G, E→H. Forward 1/3, backward 1.

**Estimand:** R = mean weight of the convergent links / mean weight of the divergent links. Expected: pair 1, target-gated 1/3, source-gated 3.

## Stage 0: check of the derivation (`code/rule_check.py`)

Forced Poisson spikes in 8 groups of 10 cells; the weights do not act on the cells. 1 ms steps, item 50 ms at 100 Hz, gap 200 ms, trace 20 ms, a = h = 0.02, gate 0.2, cap 1, 1,200 trials, seeds 1 to 10. Weights are fractions of the bound and start at 0.

Limits, for every seed:

| Rule | Limit on R |
|---|---|
| pair | 0.8 to 1.25 |
| target-gated | ≤ 0.5 |
| source-gated | ≥ 2 |

**Control.** The second items are permuted over trials. Then S, the mean of w(A, B, C → D) minus w(E → D), must lie within ± 0.1 for both gated rules, and in the ordered stream it must exceed 0.1. R is no control statistic: permuting keeps the item frequencies, and D is three times as frequent as F, so R stays near 3 for the source-gated rule with no order left to learn.

**Decision.** All limits met: derivation confirmed. Any limit missed: not confirmed, and stage 1 waits for the reason. No number is changed after the run.

**What it cannot show.** Nothing about a network: spikes are forced, there is no recurrence and no inhibition. It tests the algebra with gate, cap and bursts included.

## Plan after stage 0

1. **Grown network.** The same stream in a small JDNA circuit (about 5,000 cells), three rules, new seeds. The network now acts on its own spikes. Rivals: recurrence overwrites the difference; the source-gated rule bursts. The rule lives in this subproject as a subclass; the jaxfne kernel is not edited. V0 schematic and V1 raster first (`manifests/visualization_contract.json`).
2. **Does the prediction appear in activity?** Activity of the coming group during the first item, before the second starts, ranked by forward probability. No item is withheld, so no omission outcome enters the design (omission firewall, `AGENTS.md`).
3. **Cortical form.** E, PV, SST and VIP cells in two regions joined by the top tree level (`region_levels`), with the higher region predicting the input of the lower one. Question: does feedback add prediction beyond the local recurrent links, at matched synapse number?

## Exemption

Stage 0 builds no model, so the visualization contract does not apply to it.
