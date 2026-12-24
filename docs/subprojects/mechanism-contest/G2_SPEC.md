# Gate G2: can the hidden change be found at all?

Fixed on 2026-12-23, before any training or test circuit was simulated, and corrected the same day after an independent review, again before any was simulated. Draft criteria, not signed by the owner.

**Question.** Given recordings of one circuit before and after one hidden change, does a solver without a language model name the change better than chance, for each mechanism?

**Seen before this was written.** Two pilots of 48 and 96 random circuits (activity and run time), and ten development circuits (`dev`, 80 pairs) for the regime and the direction of the effects. In these, changing the delay moved none of the inspected rate statistics visibly. I expect the delay to fail.

## Design

- **Circuits**: `code/circuits.py`, 320 excitatory and 80 inhibitory AdEx cells, connection probability 0.2, Poisson drive, jaxfne `simulate_adex` at 0.1 ms. Centre values in `code/g2_run.py` (`BASE`); each parameter of each circuit is drawn uniformly within 15 % of them and is unknown to the solver.
- **Pair**: the same wiring and parameters, one of them changed, new noise. Recorded: 100 excitatory and 25 inhibitory cells, 10 s at rest, then 12 trials of 250 ms steps of 75 pA into E and into I, each followed by a 250 ms pause.
- **Classes**: no change, and the seven mechanisms of section 3 of the [design](DESIGN.md).
- **Training**: 160 base circuits, each with one unchanged and seven changed partners (1,280 pairs), sizes from 1.1 to 1.6 times, up or down.
- **Test**: 640 pairs, each from its own base circuit: 80 unchanged, and 40 per mechanism at each of the sizes 1.2 and 1.4 (half multiplied, half divided).
- **Solver**: the statistics of `code/features.py`; multinomial logistic regression or a small neural network, chosen with its penalty by log loss in five-fold cross-validation over training circuits. The test is scored once; the script refuses an incomplete set and an existing result file.
- **Sham**: 280 pairs laid out and labelled like the test pairs of size 1.4, in which nothing is changed.

## Criteria

At size 1.4, unless stated. Intervals are 95 % Wilson intervals.

| | Criterion |
|---|---|
| C1 | Share of right answers over the seven mechanisms at least 0.60 (chance is 0.125) |
| C2 | For each mechanism, the lower bound of its recall is above 0.25; with 40 pairs that is 16 right answers |
| C3 | At most 25 % of the unchanged pairs are called changed |
| C4 | Control: with the changes shuffled between test pairs, the share of right answers is below 0.20. It fails if the state before the change reveals the label |
| C5 | Control: in the sham pairs, the nominal label is named in less than 20 %. It fails if the layout of the simulation reveals the label |

**Merging.** A mechanism that fails C2 joins the other mechanism that takes most of its errors, if that is at least half of them. Mechanisms are visited in the order of the code, and a group has at most two members. C1 and C2 are then computed again for the groups. A group that still fails C2 is removed.

**Verdict.** *Pass*: C1 to C5 without merging. *Provisional*: C3 to C5 hold, at least five groups meet C2, and C1 holds over the pairs of these groups, where naming a removed mechanism counts as wrong. The list was then chosen on the test pairs, which flatters it: a mechanism with a true recall of 0.40 is kept in about half of such tests and then shows about 0.45. The list is therefore frozen, the solver is refitted to it, and C1 to C3 must hold on a **confirmation set** with new seeds: 40 pairs of size 1.4 per group and 80 unchanged. *Fail*: anything else; the design changes and a new test set is needed.

**Power.** If the true recall of every mechanism is 0.50, all seven meet C2 together with a probability of 0.57; at 0.55 it is 0.87. Failing C2 is weak evidence that a mechanism cannot be found; it shows that this solver does not find it reliably with these recordings. A true false-alarm rate of 0.30 passes C3 in about one test of five.

**Reported without a criterion**: the same at size 1.2; Brier scores with the floor of the best constant answer for the same pairs; the share of sham pairs called changed; the solver without the current steps, compared on the same pairs by an exact McNemar test; the confusion matrix.

A pass shows that the answer is in the recordings of these simulated circuits. It says nothing about real tissue.
