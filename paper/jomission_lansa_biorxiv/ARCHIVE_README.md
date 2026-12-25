# LANSA v6.1: code and results

Code, stored results, Lean proofs and manuscript source for "Spectrolaminar Emergence in Cortical Columns from Architecture and Collective Covariance", version 6.1. Taken from https://github.com/HNXJ/jaxfne-research at commit `{COMMIT}`.

| Folder | Holds |
|---|---|
| `scripts/`, `jomission/` | the scripts of the simulations and analyses `P0`–`P19`, the figure builders, and the modules they import |
| `results/lansa_divergence/` | stored results of the simulations |
| `formal/lansa_lean/` | Lean 4.28.0 proofs, `T1`–`T14` |
| `paper/jomission_lansa_v6_1/` | manuscript v6.1 (LaTeX, figures, PDFs) |
| `docs/programme/`, `docs/laminar_motif/` | plans written before the runs, and the mouse V1 connection table |
| `SHA256SUMS` | checksum of every file |

The simulations ran in [JaxFNE](https://doi.org/10.5281/zenodo.21448155) 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`). The scripts have since moved to 0.5.19: those of `P11`–`P19` check for that version, named in `manifests/`, and stop with any other. No run was repeated from this archive.

`jomission` is the package of the whole project, so some of its modules also serve other studies (omission, fixation). They are here because the LANSA scripts import them. `scripts/run_scz_h0_h3_healthy_gamma.py` is here for the same reason. Some records keep the file paths of the machines that made them.

## Left out

These tables come from other groups under terms that do not clearly allow passing them on. Nearly all simulation scripts read `lansa_lfp_Y.json` when they start, so they do not run until it is added; some also need the macaque counts. With the files put back, every script here can be imported and the version check passes (tested 2026-12-25 with JaxFNE 0.5.19).

| File | Where to get it |
|---|---|
| `docs/laminar_motif/data/lansa_lfp_Y.json` | run `scripts/import_lansa_lfp.py` on `spectrolaminar_data.mat` from https://github.com/aidanmulvey-17/LANSA (needs the next file) |
| `docs/laminar_motif/data/lansa_density_X.json` | run `scripts/import_lansa_density.py` on `LANSA_processed_cyto.mat` from the same repository |
| `results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json` | holds a mean of the same recordings; not needed by the scripts here |
| `results/anatomy/chen2023_summary.json`, `results/anatomy/macaque_population_tensor.json` | derived from Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009, and its data portal |

`scripts/build_lansa_v6_1.py` corrected v6.1 from version 6, which is in the GitHub repository and not here.

`P0`, `P1`, `P1b` and `P2` do not run to the end from this archive. `P0` takes stock of older files (reference runs and figures of version 2.12), and the other three record checksums of plans that also cover unrelated studies. Those files are in the GitHub repository. The scripts are here because later ones import them.

## Licence

Code, proofs and simulation results: MIT (`LICENSE`). Manuscript and figures: CC BY 4.0, except the recordings shown in Figs. S1 and S2, whose terms are not stated by their source. Other groups' material: `THIRD_PARTY.md`.
