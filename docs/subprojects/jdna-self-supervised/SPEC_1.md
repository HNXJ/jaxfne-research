# Stage 1: the stream in a grown recurrent circuit

> **Withdrawn on 2027-01-01 before any run, after an outside review.** The source-gated rule stores P(target next, given source) times the target's spikes per cue, so its result depends on firing rates that this plan holds equal; and this stream cannot show which successor of one item is the likelier. A new plan replaces this file. Nothing below was tested on seeds 111 to 122.

Written before any run on seeds 111 to 122. Development runs on seeds 1 and 101 to 103 chose the setting and shaped the limits; they are listed below.

## Question and claim

Stage 0b showed on forced spikes that the target-gated rule stores P(source came before, given target) and the source-gated rule P(target comes next, given source). **Does this survive when the circuit is recurrent, learns everywhere at once, and acts on its own spikes?**

Rivals: recurrence and background firing blur the two probabilities; the learned excitation makes the circuit restless; the weights do not stay once the stream ends.

**Already done?** No record on any branch of this repository or of jaxfne tests forward against backward probability. `jdna-learning-scale` trains one cued pair, where both are 1.

## Circuit (`code/genome.json`)

One area, no layers: 64 modules of 72 E and 9 PV cells, 5,184 cells. Eight consecutive modules form a group; the names A to H are permuted by the seed. Every E cell has 4 learned inputs from its module and on average one from each other group. The cells, the PV loop and the currents are those of genome H of `jdna-learning-scale`. The simulator (`code/stream.c`) is that study's small model with the source-gated rule and eight groups added; without cues it agrees with jaxfne's own simulator over 100 ms (`code/test_stream.py`).

Stream as in stage 0: 1,200 trials, two items of 50 ms, 200 ms gap. Cue +400 pA to the E cells of one group. Gated rules: h = 0.02, gate 0.2, weights drawn to 2.35 nS times the capped trace; trace 50 ms.

## Development runs (exploratory)

- At +200 pA and the kernel's trace of 20 ms the order hardly showed above background firing. Of 12 settings on seed 101, +400 pA and 50 ms was chosen **after seeing R**. At 20 ms and +400 pA the direction was the same (R 0.59 and 4.94).
- Three seeds, full length: target-gated R 0.54 in all three, source-gated R 5.76 to 6.00. Both quiet, and both kept their weights for 30 s.
- **Background firing adds to every weight.** For the source-gated rule this term grows with cues of the target / cues of the source. Weight = c x P + background then fits the 32 links of a network with R² 0.98 to 0.99; with the other rule's probability R² was 0.00 for the source-gated and about -1.4 for the target-gated rule.
- **A prediction that failed:** ordered minus permuted should give R = 3 for the source-gated rule; it gave 4.2 to 7.0. The description above is therefore incomplete, and this ratio is not a limit.
- **The untrained circuit has a common 20 Hz rhythm** in all groups (`results/V1_raster_initial.png`). The sd below uses 50 ms bins, one cycle, and is blind to it; the sd in 5 ms bins is reported beside it.

## Measures and limits

One network is one seed. Each runs the ordered stream and the permuted one (second items shuffled over trials). Links are means over the second half of the stream. A network passes if it meets all of these:

| Limit | Target-gated | Source-gated |
|---|---|---|
| direction: R, ordered stream | ≤ 0.75 | ≥ 2 |
| own probability: R² of c x P + background over 32 links, P from counted transitions | ≥ 0.9, c > 0 | the same |
| not the other: R² with the other rule's probability and background | ≤ 0.5 | the same |
| order: X(ordered) - X(permuted) | ≥ 1 nS | the same |
| quiet: sd of the group rates in 50 ms bins, after training and after 30 s of rest, both streams | ≤ 1 Hz | the same |
| rate: E rate in the same readouts | ≤ 1.5 x before | the same |
| held: X after 30 s without cues, plasticity on / X after training | 0.8 to 1.25 | the same |

X = w(A, B, C → D) - w(A, B, C → F, G, H) - w(E → D) + w(E → F, G, H), means. It is 0 for weights that depend only on the source or only on the target.

**Decision**, for each rule on its own, 12 networks: no failure, supported; 1 or 2, undetermined; 3 or more, refuted. A missing run: no verdict. 12 of 12 shows a pass rate above 0.78 (one-sided 95 %). Nothing is tuned or extended after the runs.

**Reported only.** The pair rule on the ordered stream. In development its R was 0.97, its E rate doubled, and its sd was 2.9 to 4.6 Hz.

## What each outcome means

- Both supported: in this circuit the place of the gate decides whether the links store the past or the future of an item.
- Source-gated refuted by "quiet", "rate" or "held": the rule reads the right quantity but does not make a stable circuit.
- Either refuted by "own probability" or "not the other": the algebra of stage 0 does not carry over to a recurrent circuit.

## What this cannot show

- **Prediction.** Weights are measured, not activity. Whether D becomes active during A is stage 2.
- **An advantage over counting.** The table of counted transitions holds the probabilities exactly; the circuit can at best match it. R² measures how closely.
- Other cue strengths, traces, timings, sizes or longer sequences; noise; a cortex. One genome, whose size is not varied.
- The limits were set on three networks of the same genome, so a pass shows that the development result repeats, not that it is general.

**Prediction.** Target-gated supported 0.85, source-gated supported 0.75. The likeliest misses are "held" and "quiet" for the source-gated rule (development: X at rest / trained 1.10 to 1.15, largest sd 0.91 Hz).

**Cost.** 60 runs of about 6 min on one core each.
