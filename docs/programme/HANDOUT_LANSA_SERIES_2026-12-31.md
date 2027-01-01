# Handout: LANSA P33 and the corrected density and efficacy series (2026-12-31)

State of two simulation series and what comes next. No scores of either series have been looked at.

## Where things are

| what | place | state |
|---|---|---|
| LANSA paper, working version | `dev`, merged at `335b565a` | approved by HN as a working version; not approved for submission, upload or release |
| P33 plan, code, tests | `_temp_scz_m4` at `3e03412c` | declared 2026-12-31; 15 tests passed; read by two outside reviewers |
| P33 finished seeds | this branch, `results/lansa_divergence/p33/` | unreviewed raw results, pushed as they finish |
| M4 plan, code, tests | `_temp_scz_m4` | draft 2, **not declared**; 25 tests passed; read by two outside reviewers, and the version after the second reading was not read again |

Nothing of P33 or M4 is on `dev`.

## P33: the band difference at 0.05 ms

Plan: `docs/programme/SPEC_LANSA_P33_FINE_STEP_BAND_CONTRAST.md`. Seeds 2401 to 2408, all at commit `3e03412c` with jaxfne 0.5.17 on the CPU. A seed takes about 1 h 45 min, 2 CPUs and 4.3 GB.

To do, in order:

1. Let all eight seeds finish. None may be repeated, dropped or added after its scores are seen. A seed that stopped without a result file may be started again: `python scripts/run_lansa_p33_fine_step_band_contrast.py seed N`, at `3e03412c`.
2. `python scripts/run_lansa_p33_fine_step_band_contrast.py collect`. It refuses seeds from different versions of the code.
3. Register the new result files in `manifests/lineage_registry.json`.
4. Recompute the main numbers with code that does not import the script.
5. Apply the section "What the paper will say" as written, including the title rule.

## M4: density and efficacy of superficial PV cells

Plan: `docs/programme/SPEC_SCZ_M4_DENSITY_EFFICACY_CORRECTED.md`. The trial with the unscored seed 2399 is about rates and run time only. The goal is a difference of at most 5% in the rates of E and PV cells.

| circuit | largest rate error in the scored stretch |
|---|---:|
| `N1_g05` | 3% |
| `N1_g2` | 2% |
| `N05_g2` | 1.7% |
| `pan_N05_g2` | 1.5% |
| `drive_half` | 1.6% |
| `sst_half` | 1.3% |
| `N05_g05` | 2.0% |
| `N05_g1` | 1.8% |

All circuits are matched, with no input at zero or at its upper limit. The full trial was stopped by a time limit for background jobs after three circuits, not by an error; the other circuits were calibrated and run without the field. The spike measures ran on simulated spikes of two circuits (`N1_g1`, `N05_g1`). The last lines of `run_seed`, which write the files, have not run yet.

To do, in order:

1. The calibration needs no change. Have the plan and code read once more, since the version after the second reading was not read again.
2. Change the status line to "declared" with a date, commit, and run seeds 2301 to 2310 from a frozen clone. A circuit takes about 28 minutes on 2 CPUs, a seed a little over 4 hours; a job queue that stops jobs after two hours needs a longer limit, or every seed is lost. Peak memory was not measured; the trial was at 4.4 GB when last seen.
3. `collect`, independent recomputation, then the new text of `works/lansa-scz/paper/main.tex`. The title rule is in the plan.

## Before anything enters `dev`

- Project check and tier-0 tests pass, and someone who did not write it reviews the change.
- HN sees every change of the LANSA text first. The approved files are pinned in `tests/test_lansa_biorxiv_package.py::PINNED`; new text needs a new pin.
- 33 older LANSA tests fail on `dev` and did so before this work. They need sorting; none may be retired without HN.

## Small corrections of the LANSA text, for the same revision as P33

- Supplement: title does not match the main text; Tables S27 to S34 are small; code names (PROTO, O1_LSA, O3_Point) in Figures S11 and S13; legend overlap in S7B and S11A; captions S1, S4, S13; the main Methods point to Note S6 for the reduction of the mouse table, which is in Note S8; full SHA-256 in Note S6.
- Numbers that are in no table: PV and SST shares at 0.05 ms; the intervals of the P29 shank reference without fluid and of the exploratory part of P32.
- Limits: P27 to P32 were run at 0.2 ms only, updated with P33.
- Abstract: say that the slope range is for the line source and from one series.
- Figures: units on 6E and 7B to D; name the dashed line in 7D; "Network" touches the axis in 12D; red and green in 4E to H and 6C; n, colors and labels in captions 5, 6, 7 and 12; panel letters in caption 3.
- Methods: float32, the 0.2 ms grid of delays, truncation bounds, the discrete form of Equation 6.
- Introduction: earlier work on dendritic filtering (Lindén 2010, Łęski 2013). Discussion: predictions that can be tested.
- References: header comment of `refs.bib`, style of two entries. Availability: license and versioned DOI of JaxFNE.
