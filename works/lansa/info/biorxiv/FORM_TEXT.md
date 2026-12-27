# Text for the bioRxiv form (LANSA v6.2)

Taken from the v6.2 manuscript, which HN has not read yet. Fields only HN can give are in [`README.md`](README.md).

## Category and type

Neuroscience; New Results; licence CC BY.

## Title

Spectrolaminar Emergence in Cortical Columns from Architecture and Collective Covariance

## Abstract (plain text, wording of the PDF)

Across macaque cortex, alpha/beta power (10–30 Hz) is strongest in deep layers and gamma power (40–100 Hz) in superficial layers. This motif is often read as a sign of separate laminar oscillators. We asked how much of it arises without recurrent coupling, in a model column of 5,000 neurons with macaque cell counts, mouse connectivity and passive dendrites. Uncoupled synaptic noise, seen through a softened point-source operator with a pial reference, gave the deep alpha/beta profile in every geometry tested. It also gave the superficial gamma profile, except in most geometries of a 1.0 mm cortex with dendrites ended at the pia. Under a finite line-source operator the sign of the passive alpha/beta profile varied with cable geometry and depth scale. With dendrites ended at the pia and a 1.75 mm cortex, the recurrent network with local wiring kept both gradients under both operators (five seeds); at 1.0 mm it lost superficial gamma. In an exploratory comparison with uncoupled noise, it strengthened alpha/beta, weakened gamma, and did not improve the match to an 11-area template. The model did not reproduce the superficial theta seen in recordings. The two gradients alone therefore do not identify a recurrent or oscillatory mechanism.

The bioRxiv form's abstract is replaced by the PDF's, so change both together.

## Data and code (from Methods, the reference list and supplementary Note S6)

- Simulation engine: JaxFNE 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P21`), https://github.com/HNXJ/jaxfne, concept DOI https://doi.org/10.5281/zenodo.21448155
- Receipts, analysis code and Lean proofs: https://github.com/HNXJ/jaxfne-research, commit `7860390edbb3`; MIT licence; archive DOI to be added by HN
- Empirical template: Mendoza-Halliday et al. (2024), https://doi.org/10.1038/s41593-023-01554-7
- Connectivity and mouse V1 counts: Billeh et al. (2020), https://doi.org/10.1016/j.neuron.2020.01.040
- Macaque cell counts: Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009

## New data from animals or people

The manuscript reports simulations and analysis of published data. It reports no new recordings.
