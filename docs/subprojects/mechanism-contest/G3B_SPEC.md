# Harder tasks: the resting rates carry no information on the answer

Frozen on 2026-12-26, after critiques of drafts 1 and 2 and three runs of stage 1, and before any pair of stage 2 was simulated. Reason and first idea: [G3_RESULT.md](G3_RESULT.md). No agent runs belong to this document. Result: [G3B_RESULT.md](G3B_RESULT.md).

**Question.** When the resting rates of excitatory and inhibitory cells say nothing about which parameter changed, can a solver trained on labelled pairs still tell? If this solver cannot, such tasks are not given to agents.

## Pairs

As in [G2B_SPEC.md](G2B_SPEC.md): same circuits, jitter, wiring, recording (10 s of rest, 12 trials), six mechanisms and "none". New:

1. The background input has two rates, one for excitatory cells (`ext_hz`) and one for inhibitory cells (`ext_i_hz`). In state A they are equal, drawn as before.
2. For every pair, "none" included, two log factors are drawn: d_E uniform in ±0.20 and d_I uniform in ±0.15, independent of the answer and of each other. In the stored training pairs the mean shifts at size 1.2 are 0.06 to 0.27 (E) and 0.01 to 0.13 (I).
3. The mechanism is changed. Then the two inputs of state B are adjusted until the expected resting rates of the recorded cells are exp(d_E) and exp(d_I) times those of state A.
4. **Adjustment.** The same number of steps for every pair, with no early stop. Each step estimates the rates from a run at rest with noise used for nothing else, and moves the logarithms of the inputs by 0.6 of the way that a linear fit asks for, with a limit on the step. The fit uses all earlier runs of the same circuit; its prior is the mean Jacobian of ten unchanged circuits (first run of stage 1). The code that adjusts receives circuits and targets, never the answer.
5. A last run with new noise confirms the result. A pair that misses a target by more than 5 %, or gives no finite rate, or whose inputs leave 0.25 to 4 times those of state A, is dropped. Drops, and the accepted d_E and d_I, are reported by answer and size.
6. The recordings of A and B use new noise and the same warm-up.

## What is expected, stated beforehand

Holding the rates moves the information into the inputs: whoever knew the inputs could undo the adjustment. A solver X that is given the true inputs should therefore do about as well as the rates did in the first pilot (0.56 at size 1.2, 0.85 at 1.4). An agent does not see the inputs, but their traces in the variability of the spikes and in the responses to current are in the data. A pass therefore means: *the mechanism can be named although a change of background input hides it in the resting rates*. It does not mean that the solver ignores the input.

## Stage 1: is the adjustment feasible?

Circuits with seeds used for nothing else, each with "none" and the six mechanisms at the largest size of the training set. Reported: the mean Jacobian and its spread between circuits, the error after each step, the drops, and the range of the inputs. If more than 10 % are dropped, the adjustment or the sizes are changed here and stage 1 is repeated with new circuits. After it, the numbers in this document are frozen.

**First run** (`results/g3b_stage1_seed1.json`, 2026-12-25): five full steps, one random direction per change. 3 of 70 pairs dropped (4 %), below the limit, with a median final error of 0.7 % (E) and 0.6 % (I). All three were increases of `w_ee`: those circuits respond more steeply than the fixed matrix assumes, and full steps swung from side to side. Drops of one answer only would carry information, so the adjustment is changed although the limit was met: seven half steps. The second run uses eight new circuits and both directions of every change (104 pairs), and the matrix of the first.

**Second run** (`results/g3b_stage1_run2.txt`, 2026-12-26): 5 of 104 pairs dropped (5 %): 2 increases of `w_ee`, 2 decreases of `w_ie`, 1 increase of `w_ei`. In two circuits with strong excitation the excitatory rate still swung by more than a factor of 3; the other three were settling and had not arrived. One matrix does not fit steep and flat circuits at once, so every circuit now gets its own fit, chosen among 27 variants on artificial circuits, and the largest size is 1.45 instead of 1.5. The third run uses eight new circuits.

**Third run** (`results/g3b_stage1_run3.txt`, 2026-12-26): 6 of 104 pairs dropped (6 %), below the limit of 10 %. The largest final error fell from 63 % to 11 %, and the median is 0.7 % (E) and 0.6 % (I). By answer: 2 increases of `w_ee`, 1 change of `w_ei` in each direction, 2 decreases of `tau_i_ms`. Three of the six had an inhibitory input below 0.4 times that of state A, a limit without a reason of its own; it is now 0.25 to 4. Two missed the tolerance by less than 2 % in a circuit that fires at 2 Hz, and one missed by 11 %. No further run: these are the largest sizes, and criterion H1 judges the drops of stage 2. Whether circuits stay asynchronous was not measured in stage 1; the synchrony of state B is reported with stage 2.

## Stage 2: data sets and solvers

Training: 160 base circuits with one pair of each of the seven answers, sizes log-uniform from 1.1 to 1.45. Test: 40 pairs per mechanism at each of the sizes 1.2 and 1.4, and 120 of "none", every pair from its own circuit. New seeds; the test set is scored once, after the solvers have been fixed on the training set.

The network and the choice of its penalty are those of the second G2 run. It is trained on:

| Name | Statistics |
|---|---|
| R | the two resting rates in state A and their change |
| V | all mean rates: R, and the rates after each onset and offset of current |
| F | all statistics |
| X | R and the true change of the two inputs, which no contestant sees |

## Criteria

| | Criterion | If it fails |
|---|---|---|
| H1 | In the training and in the test set, at most 5 % of the pairs dropped, and at most 10 % of the pairs of any one answer | the adjustment does not work; no conclusion on the tasks |
| H2 | R on the 1,120 training pairs, equal numbers per answer, by cross-validation with whole circuits left out: the upper 95 % Wilson bound of the share right is below 0.19 (chance 0.143). A circuit with a dropped pair is left out with all its seven pairs. Control: the same solver on the unadjusted training pairs of G2 is right in more than 0.40 | the resting rates still give the answer away: construction error |
| H3 | F: the lower 95 % bound of the share right over the six mechanisms at size 1.4 is above 0.40 | this solver cannot name the mechanism; the tasks are not given to agents |
| H4 | F on the unchanged test pairs: the upper 95 % bound of the share called changed is below 0.25 | a change of input alone is taken for a change of the circuit |

*Pass*: all four. Always reported, without a threshold: F at size 1.2; the recall of every mechanism; F minus V, which says whether anything beyond mean rates is needed; F beside X; and the share of variance of the true inputs that the statistics of F predict on the test pairs.

H2 is met up to 187 right of 1,120 (0.167): a true 0.143 passes in about 99 %, a true 0.17 in about 41 %, a true 0.19 in about 3 %. R on the test pairs is reported too. With 240 pairs, H3 needs 111 right: a true 0.50 passes in about 89 %, a true 0.45 in about 37 %. H2 sees the resting rates only; what the inputs give away is measured by X and reported, not limited, because it is part of what the data contain.

**What a pass allows**: a plan for a second pilot, with its acceptable range fixed from the scores of F, put to HN. **What it does not show**: that an agent without training can solve the tasks, that the mechanism can be told apart from any other change of input, or that anything of this holds in animals.

## Notes after the freeze

2026-12-26, while the training pairs were being simulated and before any pair was scored, after a review by someone other than the writer. No criterion, threshold, solver or data set changed.

- The errors of stage 1 are differences of log rates: "63 %" is 0.626, a rate 87 % too high, and "11 %" is -0.106, a rate 10 % too low.
- The power stated for H2 assumes that no pair is dropped. Each drop removes a whole circuit; with 5 % independent drops about 780 of the 1,120 pairs remain, the limit is then about 0.162, and a true 0.143 passes less often. The number of pairs is reported beside H2.
- The scoring code now also writes the drops and accepted shifts by answer and size, F minus V, and the versions of the code at scoring time (the pairs are simulated with the code of commit `d6fe54d4`). If H1 fails it writes "no conclusion", as the table says, and not "fail".
