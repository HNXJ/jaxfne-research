# LANSA P22: validation of the LANSA components in the corrected geometry

Declared 2026-12-27, before any P22 run. HN, 2026-12-27, on whether LANSA v6.1 is good enough to publish: "if not, work on
it". The network results on circuit features (P8), mouse counts (P19) and the PV-SST interaction (P17b, P17c) exist
only in a 1.0 mm cortex whose dendrites pass the brain surface. P22 repeats them where the paper's other network
results stand: cortex 1.75 mm thick, dendrites ended at the pia (arm B of P21).

The LANSA account is that laminar **cell density**, **neuron type** and **dendritic morphology** are the components that
make the motif (HN, 2026-12-27). So far density was removed only in the uncoupled model and with mouse counts, morphology
only in the uncut geometry, and neuron type only through its kinetics. P22 therefore first removes each component on its
own and all of them in combination (2 x 2 x 2), in the network and in uncoupled noise. The result can go against the account.

Seeds 1101 to 1108, not used before in this repository. Each seed draws its own wiring, cell positions, input noise **and
dendrites** (lengths, diameters, input sites; P21 shared one draw). Local wiring (0.20 mm), drive calibrated per arm with 8
iterations to the same rate targets, 5 s simulated, first 1 s dropped, 0.2 ms step, JaxFNE 0.5.17, HN's Mac on the
processor. No parameter is fitted to a spectrum. P5 to P21 keep their records.

| arm | change |
|---|---|
| base | none (P21 arm B) |
| density_flat | every cell type at the same density at all depths, column totals per type kept; the number of inputs per cell follows. The narrow gaps between the model's layers stay empty. This is a moderate change: per mm of depth, excitatory cells fall by about 27% in the middle layer and rise by about 22% (superficial) and 13% (deep). |
| one_type | PV, SST and VIP cells made alike: one inhibitory time course (6 ms) at equal charge, inputs spread over the same stretch of dendrite (0 to 0.95), the PV membrane for all. The change of input site is part of this removal. Who connects to whom and the rate targets stay. |
| density_flat_one_type | both |
| ..._same_dendrites | each of the four above seen through one dendrite distribution in all layers; completes the 2 x 2 x 2 |
| same_dendrites | one dendrite distribution in all layers (P8 `M_flat`); same currents as base, only the observation changes |
| pv_across | PV cells project across layers (P8 `PV_cross`). Their vertical reach stays 0.15 mm, so in the deeper cortex this adds few edges (about 6% of PV edges) and a small effect is expected. |
| kinetics_charge | one synaptic time course, charge kept (P8 `K_flat_charge`) |
| kinetics_peak | one synaptic time course, peak kept (P8 `K_flat_peak`) |
| delays_shuffled | delays permuted within and between layers, drive of base (P8 `Del_shuffled_strat`) |
| no_pv_sst | mutual inhibition between superficial PV and SST cells cut (P17c `I2`) |
| mouse | mouse V1 cell counts (P19) |

Operators, references, seven probes and scores are those of P21. View: published cable lengths, pial reference
(P21 already gives scaled lengths). Each arm also gives the passive control at its own rates.

PV-SST share: superficial power (-0.55 to -0.15) from the product of PV and SST/VIP currents, over total power, per probe,
then averaged. Spiking phase: cosine of the S_PV by S_SST cross-spectrum, as P17b.

Intervals are 95% t intervals over the 8 seeds, paired where arms are compared.

| id | question | rule |
|---|---|---|
| C0 | Which components does the motif need? | Remove one (density_flat, one_type, same_dendrites). Each gradient (`r_ab`, `r_gm40`) is read alone, for the network and for uncoupled noise. It must be present in base (interval above zero with both operators), else "not present in base". **Needed**: with both operators its interval is no longer above zero and its paired change from base is below zero. **Strengthens**: the change is below zero with both, but it is not lost with both. Otherwise not shown. Control, per source: with all three removed at least one gradient present in base must come out as "needed", that is lost and below base. If not, the three are not jointly necessary in this model; layer-specific connections, rate targets, excitatory input sites and layer thickness remain and would have to carry the rest. |
| C1 | Does recurrence improve the match to V1? (exploratory in P21) | base, `ssim_V1`, network minus passive: improves if the interval is above zero with both operators |
| C2 | Do both gradients repeat with free dendrites? | base: intervals of `r_ab` and `r_gm40` above zero with both operators |
| C3 | Which features change the map? | `ssim_100`, arm minus base, line source, five arms from same_dendrites to delays_shuffled; two-sided paired t, Holm over five; "changes the map" if p < 0.05. The point source is reported beside it. |
| C4 | Do mouse counts reverse gamma? | base gamma present as in C0; mouse: interval of `r_gm40` below zero with both operators |
| C5 | Does the PV-SST interaction repeat? | base, line source: share in theta above zero and in alpha/beta below zero |
| C6 | Does mutual inhibition carry it? | only if the base theta share of C5 is above zero. no_pv_sst minus base: theta share below zero **and** spiking theta cosine above zero. If only one holds: partly. |
| C7 | Is superficial theta present? | base: interval of `d_theta` above zero with both operators |

Eight questions on one set of seeds; only C3 is corrected inside itself, so each is read as a description of this model.
A failed rule is reported as failed. Nothing is changed after the first scored seed; a run that stops is started again from
the same seed and code.

Seen before sealing: a trial of three arms on seed 1, which is not scored. Network, line source, base / density_flat_one_type /
no_pv_sst: `r_ab` 0.886 / 0.886 / 0.885, `r_gm40` 0.564 / 0.501 / 0.517. Removing density and type together changed little there.
No rule or parameter was changed after it, except the wording of the control when base has no gradient.

Not repeated: slow feedback from other areas (P14), the h-current (P16), ephaptic coupling and in-degree scaling (P8).
V0 is that of the unchanged circuit (P5, Figure 3); the base arm of seed 1101 gives the raster of this lineage.
