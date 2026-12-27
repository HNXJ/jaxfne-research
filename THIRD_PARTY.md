# What the MIT licence covers

The [MIT licence](LICENSE) covers the code in this repository, the Lean proofs, and the simulation results that code produced. It does not cover the material below.

## Manuscripts and figures

The files under `paper/` are not under MIT. The LANSA preprint will be posted under CC BY; no other manuscript here has a licence yet. Figs. 1 and 5A of the LANSA manuscript, Figs. S1 and S2 of its supplement and the template panels of Figs. S15, S17 and S22 show the recordings of the first row below.

## Data and tables from other groups

| File | Source | Terms |
|---|---|---|
| `docs/laminar_motif/data/lansa_lfp_Y.json` | Relative LFP power in 11 macaque areas, from `spectrolaminar_data.mat` in [aidanmulvey-17/LANSA](https://github.com/aidanmulvey-17/LANSA) (Mulvey et al., [bioRxiv](https://doi.org/10.1101/2024.03.27.587084)). Until 2026-10-16 its README named [Mendoza-Halliday et al. (2024)](https://doi.org/10.1038/s41593-023-01554-7) as the source; the current one names none. | No licence is stated in that repository. |
| `results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json` (`proto`) | Mean of the same maps | Same |
| `docs/laminar_motif/data/lansa_density_X.json` | Cell densities in 11 macaque areas, from `LANSA_processed_cyto.mat` in the same repository | Same |
| `results/anatomy/chen2023_summary.json`, `results/anatomy/macaque_population_tensor.json`, `results/anatomy/discrepancy_and_prospective_analysis.json`, `docs/laminar_motif/data/open38/COMPOSITION_F001_2026-11-16.md`, `site-src/pages/chen2023-anatomy.html`, and the tables quoted from them in `docs/anatomy/` | [Chen et al. (2023)](https://doi.org/10.1016/j.cell.2023.06.009) | Article tables: CC BY 4.0. Values marked `portal` or `f001`: from the authors' data portal, whose terms are not known; the matching [dataset](https://doi.org/10.12412/BSDC.1685411291.30001) is CC BY-NC-ND 4.0. |
| `docs/laminar_motif/data/allen_v1_blocks.json` | Derived from [the Allen Institute's mouse V1 model](https://github.com/AllenInstitute/oscillations-biorealistic-mouse-v1-model) | BSD 3-Clause, notice below |
| `results/propofol/` (empirical targets and calibrations) | [Bastos et al. (2021)](https://doi.org/10.7554/eLife.60824) data repository | Article CC BY 4.0; no licence is stated in the data repository. |

Published values quoted in documents and code keep the terms of the works they cite.

## BSD 3-Clause notice for `allen_v1_blocks.json`

Copyright (c) 2026, Allen Institute

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
