# Text for the bioRxiv form (LANSA v6.1)

Taken from the v6.1 manuscript. Fields only HN can give are in [`README.md`](README.md).

## Category and type

Neuroscience; New Results; licence CC BY.

## Title

Spectrolaminar Emergence in Cortical Columns from Architecture and Collective Covariance

## Abstract (plain text, wording of the PDF)

Cortical local field potentials (LFPs) exhibit a canonical spectrolaminar motif—deep-layer alpha/beta (α/β, 10–30 Hz) dominance paired with superficial/middle-layer gamma (γ, 40–150 Hz) dominance—often attributed to specialized laminar oscillators. We test an alternative hypothesis: spectrolaminar organization emerges substantially from heterogeneous laminar cell densities, dendritic morphology, and temporal current kinetics without oscillatory training objectives, while recurrent covariance and compartmental phase interference reshape this intrinsic spectral structure. Across a 5,000-neuron macaque–Allen V1 column, uncoupled spatial point processes (Campbell baseline, SSIM100 = +0.425; 94.8% of 250 physiological draws preserve joint positive template correlations, though only 4.8% satisfy raw unnormalized double-band dominance) and passive synaptic shot noise (SSIM100 = +0.384 under 0.10 mm point-source softening) capture major motif polarity; however, under near-field finite line-source projection (0.030 mm cutoff), passive shot noise reverses α/β polarity (rαβ ≈ −0.134), proving passive sufficiency is operator-dependent and recurrent covariance is required to preserve α/β polarity (rαβ = +0.919, rγ40 = +0.246; Δrαβ = −0.059 vs. softened point-source, nominal 95% CI [−0.121, +0.003]). Extending to superficial θ (4–8 Hz) versus α/β inversion (JaxFNE 0.5.17, n = 5), standalone somatic point-AdEx Ih theta resonance is falsified (Δ = −0.0922 [−0.1576, −0.0268] vs. resistance-matched control). Instead, exact six-pair cross-spectral dissection reveals that perisomatic PV and apical SST currents (85.8%–92.3% of channel-4 power) form a frequency-invariant opposite extracellular dipole (cos K ≈ −0.73) whose spiking and current phase flips from anti-phase in θ (constructive: +38.1% LSA_Pia, +34.6% unipolar) to in-phase in α/β (destructive: −60.7% LSA_Pia, −13.2% unipolar), partially mediated by reciprocal PV↔SST mutual inhibition (ablation removes 40% of constructive θ interference, −0.1524 from +0.3806; frozen joint verdict NULL_OR_INCONCLUSIVE). Swapping only the 12-population counts to deep-heavy Mouse Allen V1 (S/D = 0.67× vs. Macaque 1.39×) preserves deep α/β polarity (+0.813) and the PV–SST dipole crossover while inverting γ polarity (rγ40 = −0.612), directly testing the architectural density-gradient prediction. Twenty-eight machine-checked Lean 4.28.0 theorems (T1–T14) certify the spectral, crossover, sample-rank, and Hermitian operator interference laws.

If the form refuses the length, shorten it in the PDF as well: bioRxiv replaces the form's abstract with the PDF's. The bioRxiv submission guide and the parts of its FAQ read on 2026-12-25 name no abstract limit.

## Data and code (from Methods 12, refs. 29 and 30, Note S6)

- Simulation engine: JaxFNE 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`), https://github.com/HNXJ/jaxfne, concept DOI https://doi.org/10.5281/zenodo.21448155
- Receipts, analysis code and Lean proofs: https://github.com/HNXJ/jaxfne-research, commit `284b28e402f7`; MIT licence; archive DOI to be added by HN
- Empirical template: Mendoza-Halliday et al. (2024), https://doi.org/10.1038/s41593-023-01554-7
- Connectivity and mouse V1 counts: Billeh et al. (2020), https://doi.org/10.1016/j.neuron.2020.01.040
- Macaque cell counts: Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009

## New data from animals or people

The manuscript reports simulations and analysis of published data. It reports no new recordings.
