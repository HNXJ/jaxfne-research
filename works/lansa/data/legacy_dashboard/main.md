# Manuscript plan: jomission-LANSA (flow-article, 2026-11-10)

Stage (jarness `rules/reference/manuscript-stages.md`): 10, before the methodological lock (Hamm 2026-11-19,
provisional; no advancement authorized). The abstract edits made in the 2026-11-19 review round are kept as they
are. Author fields hold codes only until stage 13.

Venue: bioRxiv preprint, New Results, Neuroscience; computational neuroscience reader (cortical circuits, LFP).
Layout after Herrera et al. 2026 (bioRxiv 10.64898/2026.11.04.763717, landing page read 2026-11-10: one-paragraph
abstract of about 190 words, context -> approach -> findings -> implication; competing-interest statement and funders
declared; full text not read). bioRxiv sets no word limit; targets used here: abstract <= 250 words, one paragraph;
sections Introduction, Results (declarative headings), Discussion, Methods, Data and Code availability,
Acknowledgements, Author contributions, Competing interests, Funding, AI-use statement, References, Supplement;
continuous line numbers. Declarations and the author list are [MISSING] until the owner supplies them.

Title (calibrated to the evidence; owner's working title "Laminar-cellular architecture sets the spectrolaminar
motif..." is not supported by a passing run and is kept as the question, not the claim):
"Testing Cell-Type Density as a Circuit Mechanism of Primate Spectrolaminar Oscillations" (owner's wording
2026-11-10, framed as a test because no run passed and the mechanism is not causally identified).

Message: a three-unit AdEx E/PV/SOM column, built from LANSA depth densities and the validated CAMINOS module,
places alpha-beta deep but leaves relative gamma weak between -0.2 and 0; size, in-degree, SOM kinetics and
per-unit weights do not close the gap, and readout controls show that depth geometry alone can mimic a fit.

## Key claims and evidence

| # | Claim | Evidence | Counter / limit |
|---|---|---|---|
| C1 | The CAMINOS module reproduces the JaxFNE reference (f 34.0 Hz, lag 7.16 ms, rates in margin) | results/laminar_e0/e0_result.json (5 seeds, PASS) | pipeline equality, not a test of the motif |
| C2 | Raising SST/PV lowers peak frequency (46 -> 27 Hz over rho 0.25-2; slope -6.27 Hz/oct; exact one-sided p = 7.2e-5, Monte Carlo 1/10,001) | results/laminar_e1/e1_result.json | verdict INCONCLUSIVE: rho 4 does not oscillate (c3 undefined) |
| C3 | No E2 run passes the six-part scorer; T1 confirmation 0/3 (sealed rule 3/3) -> T1 FAIL | FINDINGS §2, 2b-2d; results/laminar_e2_confirm_rerun_01891ac/t1_confirm_*_s{4,5,6}_T12_verdict.json (clean, primary; original dirty-tree verdicts in results/laminar_e2 are historical) | thresholds reachable: ceilings 0.854/0.693 (readout_ceiling.json) |
| C4 | Deep alpha-beta for the reference on its selection seeds (in-sample r_ab 0.83-0.86 at n4000); lost by the T1 winner (0.32-0.47 selection, 0.24-0.34 fresh seeds in the clean rerun 01891ac; original dirty-tree 0.35-0.47, not reproduced); r_gm < 0.6 in every T1 and ladder run | FINDINGS §2 table, §2b-2c; sstd verdicts | r_ab trades with r_gm along kd |
| C5 | Mid-depth gamma is weak: relative gamma at -0.2..0 is 0.18-0.31 (12 runs, clean rerun for the fresh seeds) vs 0.85 observed | data/mid_gamma_clean_01891ac.json (scripts/e2_mid_gamma.py); original data/mid_gamma.json (historical, 0.19-0.31); per-unit power §2b | missing generator is INFERRED; INFERRED |
| C6 | Middle-unit weights trade gamma against alpha-beta (1 seed) | FINDINGS §2d table | hand-chosen, needs sealed confirmation |
| C7 | Depth placement alone reaches r_proto 0.72, but a spectral-shift null is not rejected (p = (3+1)/21 on r_proto; 12 of 20 shifted draws had no passing placement) | FINDINGS §7, depth_placement.json | a negative control, not support |
| C8 | Event delivery: bitwise-equal outputs on one T1 run and three T8 reference runs | Methods, event-driven delivery; FINDINGS §5 | one seed, one layout |
| C9 | The RWS readout rests on the linear volume-conductor solution with unvalidated weights and an assumed separable depth kernel; mid-depth deficit holds at sigma 0.10-0.25 (0.44-0.62 at 0.25); cross terms 0-12%, normalizing max at S | Methods derivation; data/readout_sensitivity_clean_01891ac.json (scripts/e2_readout_sensitivity.py, 12 runs); historical dirty-tree data/readout_sensitivity.json | r_gm is sigma-dependent; full scorer not rerun per sigma |
| C10 | Readout capacity (no simulation), sigma 0.15: max r with the observed gamma band-mean profile 0.853 (full C), 0.657 (no cross terms; S+M, no D) -> r_gm >= 0.6 reachable without coherence; attribution of the r_gm failure to its spectra is inconclusive, since the observation model does not exclude inter-unit coherence; mid-depth level ceiling 0.853 at one frequency, at an optimum with S-M coherence 1.00 and D near antiphase (about -0.98; optimum not unique); r-maximizing profiles have mid 0.49 (auto) and 0.72 (full); leave-one-area-out (n 11): held-out r 0.81 +- 0.05 full (11/11 >= 0.6), 0.62 +- 0.09 auto (7/11), template 0.93 (data/readout_capacity_loao.json) | data/readout_capacity.json (scripts/e2_readout_capacity.py; self-recovery r >= 0.99999, negative r 0.07-0.14, order asserts) | limits of the observation model; source attribution inconclusive; an L2 fit (r 0.45) understated capacity and was corrected 2026-11-10 |
| C12 | T8 (sealed, confirmatory screen, n 3 seeds, uncorrected): primary r_ab, ref minus control: density flat +0.004 (no consistent difference), density S<->D +0.13, SOM/PV flat +1.56, reversed +1.58 (ref higher); density arms r_gm -0.83/-0.85, r_proto -0.37/-0.44; mid-depth gamma lower in all controls; crossing 2/3 ref, 0/3 every control; each control map is dominated by one unit at most frequencies (ratio arms S, density arms D), so no band-specific mechanism is identified for either input (critic round 1, 2026-11-10: wording narrowed from "ratio sets alpha-beta, density shapes gamma") | data/t8_summary.json (scripts/e2_t8_summary.py), data/t8_engine_check.json (22/22 equal x 3 seeds), results/viz/t8/V3_t8_atlas.png | arms change sizes, in-degrees and rates with the named rule; dominant unit not the highest-rate one; launcher ran 15 at once (results bitwise equal for ref); V1 drawn after one verdict was read |
| C11 | Joint constraint, sigma 0.15: max r with mid within 0.02 of 0.848 is 0.845 with cross terms (S 46%, M 49%, D 5%, coherent), infeasible without (diagonal mid ceiling 0.665, grid-checked); 0.946 infeasible at 0.15. Circuit vs optimum: circuit gamma S 63-79%, M 15-19%, Re coherence -0.06..0.34; r_gm/r_proto equal verdict files | data/readout_joint_clean_01891ac.json (scripts/e2_readout_joint.py); historical dirty-tree data/readout_joint.json | numerical solution at the lower feasibility edge, not a proven global maximum; known-answer recovery (4 synthetic targets r >= 0.9999, m = 1.2 infeasible) and rank-one grid 0.8450 vs optimizer 0.8452 (data/readout_joint_check.json, scripts/e2_readout_joint_check.py, review 4); observation-model property; LOAO is cross-area generalization of a fitted observation model, below the template baseline 0.93 |

Counter-evidence: Mackey et al. 2026 (Nat Neurosci) dispute the motif's ubiquity; our target is the 11-area
LANSA mean and V1, so the claim is conditional on that map.

## Sections

- Abstract (271 words, stripped-LaTeX count; the 250-word target is not met; the owner kept 271 words on 2026-12-01 and restored that cap on 2026-12-04; review 4 narrative form): question, model with assumed density-to-connectivity rule, C1-C2, C5 (relative), C3-C4 (fresh-seed loss), C12, C10 conditional on the three-source readout, C7, implication.
- Introduction: laminar LFP literature (Maier 2010, Xing 2012, Buffalo 2011, van Kerkoerle 2014, Haegens 2015,
  Bastos 2015, 2020); motif and dispute; densities (LANSA); cells to rhythms (Tremblay, Borgers, Cardin, Sohal, Veit,
  CAMINOS, AdEx); currents to field (Buzsaki 2012, Einevoll 2013); Billeh/Herrera; gap; question; C12 in the summary.
- Results (review 4 order: reference, failure, interventions, readout identifiability): R1 data and circuit (Fig 1);
  R2 module (C1, C2); R3 reference stack, relative mid-depth deficit and its three accounts, kernel width (Figs 2-3);
  R4 size, T1 (trade-off first, baseline/selection/confirmation) and weights (Fig 4 scatter, Fig 5); R5 T8 (Fig 6
  first, opposing one-unit dominance; decision rule in Methods); R6 readout: capacity, joint numerical solution, circuit
  vs optimum, cross-area generalization, geometry, CSD (Fig 7). Event delivery (C8) moved to Methods.
- Discussion (2654 words, stripped-LaTeX count; review 4 had cut 1459 to 941): what is shown; T8 opposing dominance; what is missing (relative deficit,
  M coupling, rate-matched M-gamma prediction, 49% target vs 15-19% in the circuit); readout conditional; limits led by stationary vs peri-stimulus.
- Back matter: Data and Code availability, Acknowledgements, Author contributions, Competing interests, Funding,
  AI use: all [MISSING] except the parts sourced here (JaxFNE DOI 10.5281/zenodo.21448155 from its CITATION.cff).
- Methods: existing text, connectivity filled, scorer, readout capacity (parameterization, objectives, optimizer, checks; moved from Results), T1 seal, T8 rule, weight modifier, event delivery with layouts and SHA.
- Supplement: per-model blocks, ladder maps, T1 atlases (Fig S4, moved from main text), sealed-not-run table, records table (code, seals, data, run records by identifier; no paths in the text).

## Figures

| Fig | Message | Source |
|---|---|---|
| 1 | Data and model as built (no simulation) | results/viz/schema/t1_kd1p41_n4000_s1_T8_schema.png |
| 2 | Reference run: architecture/raster/spectra/maps | results/viz/paper_w3/..._block.png |
| 3 | Scorer view of the T1 axis-1 winner | spectrolaminar/runs/t1_kd1p41_n4000_s1_T8.png |
| 4 | No run reaches both band correlations; gains in r_gm cost r_ab; 96 points, 93 distinct verdict values | results/viz/paper_w7/band_scatter.png (scripts/e2_band_scatter.py) |
| 5 | Weight trade-off: most-even and best-r_proto runs | spectrolaminar/runs/e2x_*.png |
| 6 | Controls: each construction input, changed alone, lets one unit dominate the map | results/viz/t8/V3_t8_atlas.png (scripts/e2_t8_atlas.py) |
| 7 | Readout controls: probe geometry summary; CSD (redrawn at 6.8 in, 7 pt) | paper_w5/probe_summary.png; paper_w4/..._csd.png (scripts/e2_csd.py) |
| S | seeds, ladder maps, T1 atlases, per-run panels | paper_w6/seed_diff.png, laminar_e2/*_motif.png |
