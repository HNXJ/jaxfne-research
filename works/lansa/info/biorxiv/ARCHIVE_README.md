# LANSA: code and results

Code, stored results, Lean proofs and manuscript source for "Shared synaptic input and layer-specific dendrites separate laminar alpha/beta from gamma power without a dedicated oscillator in a model cortical column". Taken from https://github.com/HNXJ/jaxfne-research at commit `{COMMIT}`.

| Folder | Holds |
|---|---|
| `scripts/`, `jomission/` | the scripts of the simulations and analyses `P0`–`P32`, the figure builders, and the modules they import |
| `results/lansa_divergence/` | stored results of the simulations |
| `formal/lansa_lean/` | Lean 4.28.0 proofs, `T1`–`T14` |
| `works/lansa/paper/` | manuscript (LaTeX, figures, PDFs) |
| `docs/programme/`, `docs/laminar_motif/` | plans written before the runs, and the mouse V1 connection table |
| `SHA256SUMS` | checksum of every file |

The simulations ran in [JaxFNE](https://doi.org/10.5281/zenodo.21448155) 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`, `P21`–`P32`). The scripts have since moved to 0.5.19: those of `P11`–`P19` check for that version, named in `manifests/`, and stop with any other. No run was repeated from this archive.

`jomission` is the package of the whole project, so some of its modules also serve other studies (omission, fixation). They are here because the LANSA scripts import them. `scripts/run_scz_h0_h3_healthy_gamma.py` is here for the same reason. Some records keep the file paths of the machines that made them.

## Left out

These tables come from other groups under terms that do not clearly allow passing them on. Nearly all simulation scripts read `lansa_lfp_Y.json` when they start, so they do not run until it is added; some also need the macaque counts. With the files put back, every script here can be imported and the version check passes (tested 2026-12-25 with JaxFNE 0.5.19).

| File | Where to get it |
|---|---|
| `docs/laminar_motif/data/lansa_lfp_Y.json` | run `scripts/import_lansa_lfp.py` on `spectrolaminar_data.mat` from https://github.com/aidanmulvey-17/LANSA (needs the next file) |
| `docs/laminar_motif/data/lansa_density_X.json` | run `scripts/import_lansa_density.py` on `LANSA_processed_cyto.mat` from the same repository |
| `results/lansa_nulls/forward_lfp_route_a/evidence_packet_data.json` | holds a mean of the same recordings; not needed by the scripts here |
| `results/anatomy/chen2023_summary.json`, `results/anatomy/macaque_population_tensor.json` | derived from Chen et al. (2023), https://doi.org/10.1016/j.cell.2023.06.009, and its data portal |

## What does not run as it is

The archive records what was run; it is not a package that repeats every run. The files named here are in the GitHub repository unless stated otherwise.

| Script | Why |
|---|---|
| `run_lansa_p0_*`, `P0` | takes stock of older files: reference runs in `results/laminar_e2/` and figures of version 2.12 |
| `run_lansa_p1_*`, `run_lansa_p1b_*`, `run_lansa_p2_*`, `run_lansa_phase8_p0_p3_*` | record the checksum of a plan that also covers unrelated studies and is not here |
| `run_lansa_p8_scientific_closure.py` | asks git for the commit after its runs and, outside a git checkout, stops before it saves anything; run `git init` and `git commit --allow-empty -m archive` in this folder first |
| `run_lansa_p9_campbell_anatomy.py`, `build_lansa_v6_p17_figures.py` | save figures into folders of older versions; create `paper/_archive/jomission_lansa_v5/figures/` and `paper/jomission_lansa_v6/figures/` first |
| `P14`, `P16`, `P17a`, `P17b`, `P17c`, `P18`, `P19` | start their runs through a queue program of our GPU machine that is in neither place. `--seed N` (`P14`, `P16`, `P17b`, `P17c`, `P19`) or `--worker` (`P17a`, `P18`) starts one run without it; `P14` needs `--calibrate-ext` once before that. `P14`, `P16`, `P17b`, `P17c` and `P19` keep unfinished work in a folder set by `CKPT_DIR`, which has to be changed |
| `P22`–`P32` | record the git commit and stop outside a git checkout; same remedy as for `P8` |
| `explore_lansa_p26_band_contrast.py`, `explore_lansa_p31_shared_input.py`, `run_lansa_p25_rhythm.py collect` | read maps or spike spectra of single simulations (`p26/seed*_maps.npz`, `p31_shared/seed*_maps.npz`, `p25_rhythm/seed*.npz`) that are not here; the simulations of the same number make them again |
| `build_lansa_archive.py`, `build_lansa_biorxiv_upload.py` | made this archive and the upload PDF; need the repository |
| `extract_chen2023_anatomy.py` | reads the tables of Chen et al. from folders on our machine; set others with `--source-dir` and `--portal-csv` |

This list comes from reading the code, not from running it, so it may miss something.

## Licence

Code, proofs and simulation results: MIT (`LICENSE`). Manuscript and figures: CC BY 4.0, except the recordings shown in Figs. S1 and S2 of the supplement and in Figs. 4, 6 and 7 of the manuscript, whose terms are not stated by their source. Other groups' material: `THIRD_PARTY.md`.
