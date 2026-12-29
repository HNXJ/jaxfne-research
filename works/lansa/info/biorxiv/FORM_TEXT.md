# Text for the bioRxiv form (LANSA v6.2)

Taken from the v6.2 manuscript, which HN has not read yet. Fields only HN can give are in [`README.md`](README.md).

## Category and type

Neuroscience; New Results; licence CC BY.

## Title

Spectrolaminar Emergence in Cortical Columns from Architecture and Collective Covariance

## Abstract (plain text, wording of the PDF)

Cortical field potentials show a spectrolaminar (SL) motif: alpha/beta power (10–30 Hz) is strongest in deep layers and gamma power (40–150 Hz) in superficial layers. It is often attributed to oscillators, but whether it requires them is unclear. We simulated a 5,000-neuron column with macaque densities and mouse connectivity, without an oscillatory objective. Uncoupled noise gave both gradients under a softened point source with a pial reference in all but one geometric setting; under a line source, alpha/beta depended on geometry. Superficial parvalbumin (PV) and somatostatin (SST) currents formed opposite dipoles whose interaction added to theta and subtracted from alpha/beta. In a 1.75 mm cortex with dendrites ended at the pia, the recurrent network kept both gradients. Uniform dendritic morphology and identical inhibitory interneuron subclasses each strongly reduced gamma, and mouse cell counts or permuted inputs to excitatory cells reversed it, whereas uniform cell density had no reliable effect on gamma. Alpha/beta stayed positive throughout. Both gradients remained with density, subclass and morphology all uniform. Relative to uncoupled noise, recurrence improved the match to V1 but not the 11-area template. Spectral matches were modest, and superficial theta was not reproduced. Laminar gradients thus depend on anatomy and recording geometry and do not alone identify an oscillator.

The bioRxiv form's abstract is replaced by the PDF's, so change both together.

## Data and code (from Methods, the reference list and supplementary Note S6)

- Simulation engine: JaxFNE 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P22`), https://github.com/HNXJ/jaxfne, concept DOI https://doi.org/10.5281/zenodo.21448155
- Receipts, analysis code and Lean proofs: https://github.com/HNXJ/jaxfne-research, commit `d4b8331cf895`; MIT licence; archive DOI to be added by HN
- Empirical template: data file of Mulvey et al., https://doi.org/10.1101/2024.03.27.587084; recordings of most areas in Mendoza-Halliday et al. (2024), https://doi.org/10.1038/s41593-023-01554-7
- Connectivity and mouse V1 counts: Billeh et al. (2020), https://doi.org/10.1016/j.neuron.2020.01.040
- Macaque cell counts: Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009

## New data from animals or people

The manuscript reports simulations and analysis of published data. It reports no new recordings.
