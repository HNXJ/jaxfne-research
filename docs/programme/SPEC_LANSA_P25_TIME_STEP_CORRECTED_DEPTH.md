# LANSA P25: do the 1.75 mm results hold at a smaller time step?

Declared 2026-12-29, before any scored P25 run. Seeds 1401 to 1408, not used before in this repository; no others are scored.

P21 found that mean rates of the uncut 1.0 mm column fall by up to 14% when the time step goes from 0.2 to 0.05 ms with the drive held.
The 1.75 mm network of P21 to P24 was never run at a smaller step. P25 runs its main contrasts at 0.05 ms, with the drive calibrated at that step, and
stores the depth-frequency maps, which the earlier series did not keep.

Circuit, dendrites, simulation length, scores, probes and operators are those of P22 (5 s, first 1 s discarded, pial reference, seven probes, line and
softened point source). P5 to P24 keep their records.

## Runs

Each circuit is run at 0.2 and at 0.05 ms in every seed. Wiring, positions, dendrites and delays in ms are the same at both steps. The
drive is calibrated separately at each step by the same rule (8 updates of 1.5 s) to the same rate targets. The random input draws differ between steps, so
a paired difference between steps includes the variation between input draws.

| circuit | definition |
|---|---|
| base | P22 base |
| one_type | P22: PV, SST and VIP cells alike in time course, input sites and membrane |
| kinetics_charge | P22: one inhibitory time course at equal charge |
| mouse | P22: mouse cell counts |
| both_kept, layer_lost | P24: inputs of excitatory cells rewired with the layer kept or lost |

`same_dendrites` is the base circuit seen through uniform dendrites; it needs no run of its own.

## Rules

Effects, on `r_gm40`: same_dendrites, one_type, kinetics_charge and mouse minus base, and layer_lost minus both_kept.

| id | question | rule |
|---|---|---|
| T1 | Do the rates match? | base: mean rate of every cell group at 0.05 ms within 10% of that at 0.2 ms. Other circuits: every group outside 10% is named |
| T2 | Are both gradients present at 0.05 ms? | base: 95% t interval of `r_ab` and `r_gm40` above zero with both operators |
| T3 | Do the base scores depend on the step? | `r_ab`, `r_gm40`, `ssim_100`, 0.05 minus 0.2 ms: "within the limit" if the 90% interval lies within 0.10 with both operators; "differs" if the 95% interval excludes zero on the same side with both; else "not settled" |
| T4 | Does each effect hold at 0.05 ms? | "holds" if the 95% interval at 0.05 ms is below zero with both operators and the Holm-corrected p (five effects, line source) is below 0.05; else "not shown" |
| T5 | Does the size of each effect depend on the step? | effect at 0.05 minus effect at 0.2 ms, read as in T3 |
| T6 | Does the PV-SST product keep its signs at 0.05 ms? | base, line source: share of superficial power above zero in theta and below zero in alpha/beta (95% intervals) |

A result that is both "within the limit" and "differs" is reported as both. T4 is the main question. No seed is repeated, dropped or added after its scores are seen, and
every verdict is reported, whichever way it falls. If an effect is not shown at 0.05 ms, the paper says so beside that effect.

The scores against V1 alone (`r_ab_V1`, `r_gm40_V1`, `ssim_V1`) are reported for every effect without a rule: earlier series showed that V1's gamma
profile does not follow the template, so the effects need not carry over.

The ephaptic term uses the currents of the step before, and a synaptic jump is held for one step, so the ephaptic delay and the charge of a synapse
(about 4% for 2 ms AMPA) shrink with the step. Both belong to what is tested. Limits: 0.05 ms is a smaller step, not the limit of zero step; convergence order is not estimated. Other rows of P22 and P23 are not repeated.

## Maps

For each circuit and step the network map (pial reference, both operators, mean over probes, each frequency divided by its maximum over depth) is
stored per seed, with the map of uncoupled noise at the rates of the base circuit. The means over seeds are for display; no rule uses them.

## Running

jaxfne 0.5.17 on a processor, as in P21 to P24, but on a Linux workstation; those series ran on a Mac. Both steps run on the same system. The base circuit
at 0.2 ms is therefore also a repeat of P22 in new seeds on a second system: its scores are reported next to those of P22, without a rule. A trial on seed 1 (one calibration step, 1 s analysed) checks only that the code runs. A finished seed is
saved and not repeated. Nothing is changed after the first scored seed: a digest of the code is
stored with each seed, and seeds with different digests are not collected.
