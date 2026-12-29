# Learning at scale: does a circuit grown from a small genome still learn when it is large?

A JDNA (genome) is a short JSON text that a compiler grows into a circuit of spiking cells; every added level doubles the circuit. The genomes of the
[first contest](../jdna-contest/README.md) learn a pair of groups at 1,296 cells and lose reliable recall in larger networks. This study asks why, and what
learning rule keeps a large network both quiet and able to recall. All results are simulations; nothing here is a model of a brain.

**Main result (2026-12-26).** With a learning rule that has a resting weight, a genome of 448 bytes grows a network of 331,776 cells and 6.2 million synapses that
learns the pair A-B, recalls it with 2.65 to 2.93 Hz, stays quiet, and holds its weights for 32 s with plasticity on. None of the three paired networks and two unpaired controls failed under
rules fixed before the runs. One of the three passes a limit by only 0.07 Hz, because the baseline before learning was noisy; a secondary reading with a new baseline agrees.

**Four times larger (2026-12-28).** With a stronger weight from excitatory to inhibitory cells, set by hand for this depth, a genome of 451 bytes grows a network of 1.3 million cells and 27 million synapses, 18 million of them plastic, that does the same: B 2.93 to 2.95 Hz in 3 of 3 paired networks,
all quiet, weights unchanged for 32 s; the one unpaired control was quiet and did not learn the pair. With the old inhibition one network of this size burst at first and then calmed.

**A billion plastic synapses (2026-12-29).** With 57 learned inputs per cell and level, each 1/57 as strong, and a different current for each inhibitory cell, a genome of 505 bytes grows a network of the same 1.3 million cells with 1.01 billion plastic synapses. It learns the pair and recalls it with 2.61 to 2.63 Hz
in 3 of 3 paired networks, all quiet, weights unchanged for 32 s, with a peak of 5.4 GB of GPU memory allocated by JAX; the one unpaired control was quiet and did not learn the pair. One network without the different currents burst strongly. The network has more synapses than the one before, not more memory: it stores one pair, and cues to single groups
would erase it.

**In the small model only (2026-12-27).** The small model has 5,184 cells that carry the learned input of a deeper network.

- *Depth.* At 14 levels the old inhibition lets the network burst at first. With a stronger weight from excitatory to inhibitory cells 12 of 12 networks stay quiet and recall.
- *Many inputs.* A billion plastic synapses at 14 levels need 57 learned inputs per cell and level. With 57, each 1/57 as strong, with a different current for each inhibitory cell and a ceiling of 5.5 bytes instead of 5, 12 of 12 networks stay quiet and recall. The margin to bursts
  is thin, and the cells of the small model share far more input than those of a full network would.
- *Memory.* Under the rule of the main result, cues to single groups erase the pair. A second version changes a synapse at full speed only after at least two recent spikes of
  its source cell, and has a ceiling of 4 bytes instead of 5. It keeps 86 to 87 % of the link after 400 single cues in 12 of 12 networks (one input per level; as it stands it did not carry over to 55 inputs in two exploratory networks). That is slower forgetting, not permanent memory, and the test cannot
  say which of the two changes does the work.

**What is not shown.** Each of the three results at size rests on one genome and three paired networks. The second version of the rule has not been tested at size. Noisy input,
more than 32 s without cues and more than 400 single cues were not tested. A second stored pair was read once, without a limit set for it (test 11). The rule is of a known type (instar).

| Step | Verdict by its own rule |
|---|---|
| Stage 1: why recall fails with size | the number of learned inputs per cell, one per level, drives a common rhythm near 4 Hz: supported |
| Stage 2: screen of candidate genomes | none eligible |
| Three learned levels only | supported on development seeds |
| Tests 1 to 3: one link alone; no loop; inhibition added to frozen copies | undetermined; passed; undetermined |
| Test 4: learning with fixed local inhibition | refuted, 0 of 3 |
| Test 5: the same with long gaps between cues | recall supported; the cause of the failure of test 4 stays open |
| Test 6: 8 s more of plasticity | undetermined; at the inhibition used in training all three networks burst |
| Test 7: the new rule, small model | undetermined, 4 of 6 |
| Test 8: again with a better baseline, new seeds | supported, 12 of 12 |
| Test 9: the new rule at 331,776 cells | supported, 3 of 3 paired, no failure in 2 unpaired controls |
| Test 10: 14 levels with stronger inhibition, small model | supported, 12 of 12 |
| Test 11: a stored pair under 400 single cues, small model | supported, 12 of 12 |
| Test 12: all 14 levels built, 1,327,104 cells | supported, 3 of 3 paired, no failure in 1 unpaired control |
| Test 13: 57 learned inputs per cell and level, small model | supported, 12 of 12, with a thin margin to bursts |
| Test 14: the same with all 14 levels built, 1.01 billion plastic synapses | supported, 3 of 3 paired, no failure in 1 unpaired control |

## Files

- [RESULTS.md](RESULTS.md): every result up to test 9 with its limits. [SPEC.md](SPEC.md): questions, predictions and rules, each written before its runs.
- [RESULTS_DEPTH.md](RESULTS_DEPTH.md) and [SPEC_DEPTH.md](SPEC_DEPTH.md): the same for tests 10 to 14.
- [exploratory/](exploratory/README.md): the scans that chose the settings of tests 10 to 13. They test nothing.
- [slides/learning_so_far.pdf](slides/learning_so_far.pdf): 17 slides that explain the study from the start up to test 9.
- `genomes/`, `data/` (raw numbers), and the programs (`*.py`, `surrogate.c`).
- [PROVENANCE.md](PROVENANCE.md): where the files come from, which commit fixed which rules, and how to run them here.
