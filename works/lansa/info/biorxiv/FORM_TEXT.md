# Text for the bioRxiv form (LANSA)

Taken from the manuscript that HN approved as the working version on 2026-12-31. Fields only HN can give are in [`README.md`](README.md).

## Category and type

Neuroscience; New Results; licence CC BY.

## Title

Shared synaptic input and layer-specific dendrites separate laminar alpha/beta from gamma power without a dedicated oscillator in a model cortical column

## Abstract (plain text, wording of the PDF)

Cortical field potentials show a spectrolaminar motif: alpha/beta power (10–30 Hz) is strongest in deep layers and gamma power in superficial layers. It is often attributed to oscillators, but whether they are needed is unclear. We simulated a 5,000-neuron column with macaque cell counts and mouse connectivity, matched to firing rates only, and separated the motif into a depth profile shared by all frequencies and a difference between the bands. The shared profile changed with the reference, the brain surface and cell numbers. The difference was present in all six combinations of reference and brain surface (slope 0.17 to 0.32 $\log_{10}$ units per cortical thickness; mean of 11 macaque areas 0.31). It was near zero in uncoupled noise, but independent Poisson cells acting through the same connections produced a similar one (0.20 to 0.26), which needed shared spikes and dendrites that differ between layers. Mouse cell counts, or mixing the layers of excitatory cells' inputs, reversed the gamma gradient. With a pial reference, both gradients remained when the network's own 25 Hz rhythm was removed. The match was partial: V1 departs from the 11-area gamma profile, and superficial theta was missing. Laminar gradients do not by themselves identify an oscillator.

The bioRxiv form's abstract is replaced by the PDF's, so change both together.

## Data and code (from Methods, the reference list and Supplementary Note S7)

- Simulation engine: JaxFNE 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`, `P21`–`P32`), https://github.com/HNXJ/jaxfne, concept DOI https://doi.org/10.5281/zenodo.21448155
- Receipts, analysis code and Lean proofs: https://github.com/HNXJ/jaxfne-research, the commit of the archive; MIT licence; archive DOI to be added by HN
- Empirical template: data file of Mulvey et al., https://doi.org/10.1101/2024.03.27.587084; recordings of most areas in Mendoza-Halliday et al. (2024), https://doi.org/10.1038/s41593-023-01554-7
- Connectivity and mouse V1 counts: Billeh et al. (2020), https://doi.org/10.1016/j.neuron.2020.01.040
- Macaque cell counts: Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009

## New data from animals or people

The manuscript reports simulations and analysis of published data. It reports no new recordings.
