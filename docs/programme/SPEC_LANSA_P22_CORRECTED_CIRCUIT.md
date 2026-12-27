# LANSA P22: circuit features, mouse counts and the PV-SST interaction in the corrected geometry

Declared 2026-12-27, before any P22 run. HN, 2026-12-27, on whether LANSA v6.1 is good enough to publish: "if not, work on
it". The network results on circuit features (P8), mouse counts (P19) and the PV-SST interaction (P17b, P17c) exist
only in a 1.0 mm cortex whose dendrites pass the brain surface. P22 repeats them where the paper's other network
results stand: cortex 1.75 mm thick, dendrites ended at the pia (arm B of P21).

Seeds 1101 to 1108, not used before in this repository. Each seed draws its own wiring, cell positions, input noise **and
dendrites** (lengths, diameters, input sites; P21 shared one draw). Local wiring (0.20 mm), drive calibrated per arm with 8
iterations to the same rate targets, 5 s simulated, first 1 s dropped, 0.2 ms step, JaxFNE 0.5.17, HN's Mac on the
processor. No parameter is fitted to a spectrum. P5 to P21 keep their records.

| arm | change, one at a time |
|---|---|
| base | none (P21 arm B) |
| same_dendrites | one dendrite distribution in all layers (P8 `M_flat`); same currents as base, only the observation changes |
| pv_across | PV cells project across layers (P8 `PV_cross`) |
| kinetics_charge | one synaptic time course, charge kept (P8 `K_flat_charge`) |
| kinetics_peak | one synaptic time course, peak kept (P8 `K_flat_peak`) |
| delays_shuffled | delays permuted within and between layers, drive of base (P8 `Del_shuffled_strat`) |
| no_pv_sst | mutual inhibition between superficial PV and SST cells cut (P17c `I2`) |
| mouse | mouse V1 cell counts (P19) |

Operators, references, seven probes and scores are those of P21. Main view: published cable lengths, pial reference.
Second view, reported only: lengths x 1.75. Each arm also gives the passive control at its own rates.

PV-SST share: superficial power (-0.55 to -0.15) from the product of PV and SST/VIP currents, over total power, per probe,
then averaged. Spiking phase: cosine of the S_PV by S_SST cross-spectrum, as P17b.

Intervals are 95% t intervals over the 8 seeds, paired where arms are compared.

| id | question | rule |
|---|---|---|
| C1 | Does recurrence improve the match to V1? (exploratory in P21) | base, `ssim_V1`, network minus passive: improves if the interval is above zero with both operators |
| C2 | Do both gradients repeat with free dendrites? | base: intervals of `r_ab` and `r_gm40` above zero with both operators |
| C3 | Which features change the map? | `ssim_100`, arm minus base, line source, five arms from same_dendrites to delays_shuffled; two-sided paired t, Holm over five; "changes the map" if p < 0.05. The point source is reported beside it. |
| C4 | Do mouse counts reverse gamma? | mouse: interval of `r_gm40` below zero with both operators |
| C5 | Does the PV-SST interaction repeat? | base, line source: share in theta above zero and in alpha/beta below zero |
| C6 | Does mutual inhibition carry it? | no_pv_sst minus base: theta share below zero **and** spiking theta cosine above zero. If only one holds: partly. |
| C7 | Is superficial theta present? | base: interval of `d_theta` above zero with both operators |

Seven questions on one set of seeds; only C3 is corrected inside itself, so each is read as a description of this model.
A failed rule is reported as failed. Nothing is changed after the first scored seed; a run that stops is started again from
the same seed and code.

Not repeated: slow feedback from other areas (P14), the h-current (P16), ephaptic coupling and in-degree scaling (P8).
V0 is that of the unchanged circuit (P5, Figure 3); the base arm of seed 1101 gives the raster of this lineage.
