# LANSA P23: which further factors change the motif, by how much, and which do not

Declared 2026-12-28, before any scored P23 run. HN gave the go-ahead for these runs on 2026-12-28.
HN, 2026-12-28, asked for a list of what matters and what does not, each with its size and confidence, naming cell
location along x, the extent of the cortex, the amount of connectivity and the cell ratio. P22 covers density, cell type,
morphology, kinetics, delays and mouse counts; P21 covers thickness and the reach of the wiring. P23 adds the rest.

Seeds 1201 to 1208, not used before in this repository. Everything not listed is the base arm of P22: 5,000 cells in three
layer groups (2/3, 4, 5/6), cortex 1.75 mm thick, disk of radius 0.80 mm, dendrites ended at the pia, local wiring
(0.20 mm), drive calibrated per arm with 8 iterations to the same rate targets, 5 s simulated, first 1 s dropped, 0.2 ms
step, JaxFNE 0.5.17, HN's Mac on the processor. No parameter is fitted to a spectrum. P5 to P22 keep their records.

| arm | change | own simulation |
|---|---|---|
| base | none | yes |
| half_connections | half of the synapses, drawn at random, each twice as strong | yes |
| half_strength | all recurrent synapses, each half as strong; external drive weights stay | yes |
| half_inhibitory, double_inhibitory | inhibitory cells of every type and layer times 0.5 or 2; excitatory cells fill each layer to its old total. Connection probabilities stay, so inputs per cell follow the counts | yes |
| pv_inputs_shuffled | sources permuted among all synapses of one receptor onto PV cells: numbers of inputs and outputs, weights and delays stay; which cell connects to which, and distance, are lost. Receptors tied to a layer (PV onto deep cells, superficial excitatory onto deep tufts) keep that layer; the others mix layers. A few synapses (about 1 in 7,000) end up on their own source cell | yes |
| e_inputs_shuffled | the same for excitatory cells | yes |
| lateral_shuffled | lateral positions (x, y) permuted among the excitatory cells of each layer when the field is computed | no, currents of base |
| depth_shuffled | depths permuted the same way | no |
| half_radius | only the tissue within 0.40 mm of the centre contributes to the field | no |
| wide_sheet | 18 further disks around the column, to 3.8 mm (not checked for convergence beyond that); copies of its currents, taken as uncorrelated with it, so powers add | no |

The four arms without their own simulation test the measurement, not the dynamics: the wiring keeps the original positions.
wide_sheet stands in for an unbounded cortex; activity correlated between distant tissue is not modeled. In half_radius the outer
probes, at 0.30 mm, lie 0.10 mm from the edge, so that arm mixes tissue extent with distance to the edge.

Scores: `r_ab` and `r_gm40` of the network, pial reference, seven probes, line and softened point source, as P22.

For each arm and score, paired with base over the 8 seeds: mean change, 95% and 90% t intervals, and the share of variance
that the arm explains in the arm and base runs together (seed and residual are the rest). This share depends on the size of
the change made and on the seeds; it is not a share of variance in cortex.

| verdict, per score | rule |
|---|---|
| matters | line source: paired t, Holm over the ten arms, p < 0.05; and both 95% intervals (line, point) on the same side of zero |
| does not matter (within the limit) | otherwise, if both 90% intervals lie inside -0.10 to +0.10 (two one-sided tests at 5% per source) |
| no reliable effect; not settled | otherwise |

The limit of 0.10 is about a fifth of the gamma score of the unchanged network (0.41 to 0.50) and smaller than every effect P22 found
for morphology, cell type and charge-matched kinetics on gamma (0.16 to 0.45). A first draft used 0.05; a review before any run showed that with
the spreads of P22 (paired SD mostly 0.07 to 0.15 for `r_gm40`) eight seeds could rarely meet it even for no effect. Each arm also reports the
smallest limit it does meet (the largest end of its two 90% intervals, in size), so a reader can apply another one. Only the second verdict
supports "does not matter", and only up to the limit. A change that matters but is smaller than 0.10 is reported with its size. The equivalence tests
are not corrected across arms; the Holm step covers the ten arms within one score, not the two scores together.

Nothing is changed after the first scored seed. Seeds run one at a time under a 32 GB limit; a finished seed is saved and not
repeated; a run that stops is started again from the same seed and code. The run stops if memory passes the limit.
A trial on seed 1 (1 s analyzed, one calibration step, not scored) checked that the code runs. The limit and the wording were changed on the
review, not on its scores. Line source, `r_ab` / `r_gm40`: base 0.915 / 0.373, lateral_shuffled 0.911 / 0.334, depth_shuffled 0.915 / 0.261,
half_radius 0.902 / 0.463, wide_sheet 0.940 / 0.307, e_inputs_shuffled 0.964 / -0.180, double_inhibitory 0.848 / 0.524. Peak memory 2.9 GB.

V0 is that of the unchanged circuit (P5, Figure 3); the base arm of seed 1201 gives the raster of this lineage.
