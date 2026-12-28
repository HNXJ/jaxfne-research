# Text for the bioRxiv form (LANSA v6.2)

Taken from the v6.2 manuscript, which HN has not read yet. Fields only HN can give are in [`README.md`](README.md).

## Category and type

Neuroscience; New Results; licence CC BY.

## Title

Spectrolaminar Emergence in Cortical Columns from Architecture and Collective Covariance

## Abstract (plain text, wording of the PDF)

Cortical field potentials often show a spectrolaminar motif: alpha/beta power (10–30 Hz) is strongest in deep layers and gamma power (40–150 Hz) in superficial layers. It is often attributed to laminar oscillators. We test whether laminar cell density, dendritic morphology and synaptic kinetics can produce it without an oscillatory objective, and how recurrence reshapes it. In a 5,000-neuron column with macaque densities and mouse connectivity, uncoupled noise gave both gradients under a softened point source, but alpha/beta depended on geometry under a line source. Superficial PV and SST currents formed opposite dipoles that added to theta and subtracted from alpha/beta. We then repeated the network with dendrites ended at the pia, a 1.75 mm cortex and eight new seeds. Both gradients, the reversal of gamma by mouse cell counts and the PV–SST interaction held, and recurrence improved the match to V1. Alpha/beta survived the removal of layered density, neuron type and layered morphology. Gamma weakened when type or morphology alone was removed, but not when density or all three were. These components shape the motif but are not jointly necessary in this model. Spectral matches stay modest, and superficial theta was not reproduced. Machine-checked theorems cover the underlying spectral identities.

The bioRxiv form's abstract is replaced by the PDF's, so change both together.

## Data and code (from Methods, the reference list and supplementary Note S6)

- Simulation engine: JaxFNE 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P22`), https://github.com/HNXJ/jaxfne, concept DOI https://doi.org/10.5281/zenodo.21448155
- Receipts, analysis code and Lean proofs: https://github.com/HNXJ/jaxfne-research, commit `d4b8331cf895`; MIT licence; archive DOI to be added by HN
- Empirical template: Mendoza-Halliday et al. (2024), https://doi.org/10.1038/s41593-023-01554-7
- Connectivity and mouse V1 counts: Billeh et al. (2020), https://doi.org/10.1016/j.neuron.2020.01.040
- Macaque cell counts: Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009

## New data from animals or people

The manuscript reports simulations and analysis of published data. It reports no new recordings.
