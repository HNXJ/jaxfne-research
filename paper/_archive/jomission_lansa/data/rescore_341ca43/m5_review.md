# M5 independent skeptical review: LANSA manuscript

Scope: `/tmp/claude-1000/-mnt-d-jomission/f444cf63-3499-4b62-8fb3-022e4b659be3/scratchpad/score_341ca43/paper/jomission_lansa/` (main.tex, sections/, tables/, data/), checked against the repository at `.../scratchpad/score_341ca43/` (results/, docs/laminar_motif/, manifests). Rubric: `quality_rubric.md` (M5: no open major finding).

Verdict: DEFECT. Open majors: 6.

## Majors (block acceptance as written)

| # | Gate / criterion | Finding | Evidence | Needed to close |
|---|---|---|---|---|
| A1 | M4, C4 | Data access for the LANSA input is missing. The text reads "[MISSING: how the LANSA files were obtained and their access terms.]". The source file's hash is recorded only in `docs/laminar_motif/data/lansa_density_X.json` (`source.sha256`, `LANSA_processed_cyto.mat`), not in the text. Archive location, DOI and access terms for the repository files and the jomission release are also `[MISSING]`. Handoff reports distribution rights as UNKNOWN (owner decision). | `sections/backmatter.tex` lines 2 and 5 | State the acquisition route and terms for LANSA, the .mat hash, and the archive/DOI for code and records. Redistribution need not be resolved to close this, only stated. |
| A2 | M4 | The E1b positive control (gate 3, "reproduces all 15 E1 calls on the saved counts") reads count arrays at `D:\tmp\_temp_o51_a1\...\e1_rho*_seed*_counts.npy`. No E1 count array is in `results/laminar_e1/` (0 `.npy` files) or in the 281-file hash manifest. The text gives neither a location nor an unavailability statement. | `results/laminar_e1b/e1b_result.json` (`gate3_positive_control.rows`); `data/sources_sha256.txt` (no `laminar_e1/*.npy` entries) | Add the 15 count arrays (or their hashes and location) to the record, or state that they are unavailable and that gate 3 cannot be rerun. |
| A3 | H2, M2 | E0 is reported PASS, and the Methods say "PASS needs all five seed means inside their margins; a rate-matched Poisson raster scored by the same analysis must not oscillate." The sealed E0 item 4 also requires a known-answer test. No result for either control is in `results/laminar_e0/` or `docs/laminar_motif/`. The only Poisson check found is an API call-form check (OPEN51 addendum, line 41), which does not test oscillation. | `docs/laminar_motif/E0_SEAL.md` line 33; `results/laminar_e0/e0_result.json` (no null field); `docs/laminar_motif/E0_PROVENANCE_ADDENDUM_1.md` line 41 | Run and report the Poisson null and the known-answer test, or withdraw the PASS label and state the gate as partly completed. |
| A4 | C2, C4 | The four T8 control arms have an UNKNOWN execution route ("the delivery mode of the four control arms is UNKNOWN in this checkout"). The reference arms ran with event delivery, and equality between routes was shown only on the reference layout (22/22 arrays). The Methods say equality "was not shown" for other layouts, and a different layout differed in 21 of 22 arrays. Yet the Results present T8 as "pre-registered" with "the pre-registered primary outcome" r_ab, and the Discussion concludes "the reference map is fragile to either construction input" and that r_ab "is not band-specific". Those conclusions depend on a construction contrast confounded with an unrecorded software path. | Methods, "Event-driven delivery" and T8 paragraphs; Results T8 section; Discussion para 2 | Rerun the four arms on a recorded route equal to the reference, or restate T8 conclusions as unconfirmed for the route. Remove "pre-registered primary outcome" for arms whose route is unknown. |
| A5 | C4 | Software is not pinned to code for the headline runs. The reference run's record reads `jaxfne_source sha: not recorded` (Table S4 header). The T8 reference cites JaxFNE commit 351f6048 (not in the jomission clone; the JaxFNE repository was not available to this review, so UNKNOWN, not absent). The tag e0160dfc has no event guard (per the text). The T1 reference level mixes 0.5.8 (seeds 2, 3) and 0.5.9 (seed 1). The Methods state that "exact-version reproducibility is required for each run". | `tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex` (Run table, Notes); Methods "Software" paragraph | Record the JaxFNE commit (or archive hash) for every run family the claims rest on, or restate the affected claims as unreproducible from the record. |
| A6 | M3 (H3 arithmetic) | "Twenty-seven of the run records carry a dirty-working-tree flag" with a breakdown (15 T8, 3 confirmation, 4 deep-decay, 2 all-unit decay, 2 weight runs, engine check). Recount: JSON records in `results/` with `"git_dirty": true` number 14: `t8_ref` ×3, `t1_confirm` ×3, `t1_sstd21` ×2, `t1_sstd7p5` ×2, `t1_sst42` ×2, `o38s_ref_n4000_s1_T8` and `o38s_nc_n4000_s1_T8` ×2. The 15 T8 details files carry dirty True in `viz/t8/*_details.md` (sampled). The weight-run records (`e2x_*`) carry no `git_dirty` field, and the engine-check record has none. The two flagged O38 records are not in the stated breakdown. The count of 27 does not trace to a file list. | `results/laminar_e2/*.json` (grep `"git_dirty"`); `results/viz/t8/*_details.md`; Methods paragraph after Software | List the 27 records by file path with their flag values, and correct the breakdown (O38 records, weight-run status). |

## Minors (fix before submission; do not alone block acceptance)

| # | Criterion | Finding |
|---|---|---|
| m1 | M2 | Abstract: "E1 is inconclusive: no seed oscillated at ratio 4." The sealed E1 rule (`docs/laminar_motif/E1_SEAL.md`) has the excess rule only. The 2 Hz edge clause that the code applies is disclosed in Methods but not in the seal. Under the sealed rule seed 3 (excess 4.78) oscillates at ρ = 4. The verdict stays INCONCLUSIVE. The abstract should state the rule. |
| m2 | C2 | Results: the ρ = 4 peaks (21, 22, 21 Hz) "lie within the 2 Hz edge zone, which flags all three." Seeds 1 and 2 fail on excess (3.04, 3.26), not on the edge (`results/laminar_e1b/e1b_result.json`, E1 per-seed). Say so. |
| m3 | C2 | "Pre-registered" (Results T8 heading) and "exploratory" (Methods, Results T8 paragraph) describe the same arms. Harmonize: pre-registered seal S7 for the design, exploratory for the route and version. |
| m4 | C2 | E1b arm B is reported PASS. Its band (10–80 Hz) and arms were chosen after re-reading seeds 1–3 (disclosed in Abstract and Methods). The Abstract wording "passed its criteria" should carry the post-hoc qualifier in the same sentence. |
| m5 | C2 | Introduction states that the Herrera et al. 2026 model "has been reported to reproduce the motif." The full text was not read (Discussion says so, "according to its abstract"). Carry the abstract-only qualifier into the Introduction. |
| m6 | C2 | Discussion (para on readout): the proxy "whose form is the RWS construction." Methods say the parameters' origin in that construction "is unresolved" and the paper was not checked. Align the two statements. |
| m7 | C6 | Several figure captions do not name their producer or run record: schema (C19 not cited), scorer (R7/C2), weights (R8), readout (C8/C23), T1 atlas (C25/R7), reference block (C20). |
| m8 | M1 | Build (latexmk, pdfLaTeX, scratch output dir `.../rescore_341ca43/build/`): 0 errors; no undefined references or citations in the final pass; all 25 cite keys resolve in refs.bib. Three `Underfull \hbox` warnings remain (badness 1009, 1629, 3343; source lines 186–194, 189–190, 296–299). Under a literal reading of M1 ("0 LaTeX warnings") these are defects. Page count not checked (handoff says 36). |
| m9 | C6, administrative | Placeholders remain in the rendered text: author line, acknowledgements, CRediT, competing interests, funding, AI-tools statement (`backmatter.tex`). Author metadata is out of rubric scope until stage 13. Competing interests, funding and AI-use statements are journal-required; they are not in rubric scope but must be done before submission. |
| m10 | C1 (table format) | E0 table, criterion column: "±6.1 / 1.2 / 8.2%" mixes relative and absolute units and gives no reference values. The Methods give 1.106, 11.37, 7.05 with relative margins 6.1, 1.2, 8.2%. Put reference and margin per row. |
| m11 | C2 | Discussion "What is missing": E1 peaks "26–47 Hz" and E1b "24–26 Hz" are described as "below the scored band." They lie between the alpha-beta band (10–30 Hz) and the gamma band (50–150 Hz); "below" holds only for gamma. |
| m12 | C4 | The jomission commit for each record is given, but for the E1b and T1 runs the record field `jaxfne_source sha` is not in the run JSON (supplement notes). Same gap as A5, lower weight. |

## Numbers and claims checked and found consistent

Each line names the source checked. No discrepancy found unless listed above.

- E0 means and margins: `results/laminar_e0/e0_result.json` (f_pk 34.0; lag 7.16; rates 1.080, 11.281, 6.776; references 33.8, 7.04, 1.106, 11.37, 7.05; limits 1 Hz, 0.34 ms, 6.1, 1.2, 8.2%).
- E1 per-seed peaks, slope (−6.6, −5.9, −6.3; mean −6.27), t-interval [−7.14, −5.39] (recomputed), c3 undefined, c4 p = 0: `results/laminar_e1/e1_result.json`.
- E1b arm A (mean slope −6.2, t-CI [−7.75, −4.65] recomputed, seed 7 drop 21 Hz) and arm B (slopes −4.3, −3.9, −4.7; drops 17, 15, 19; t-CI [−5.29, −3.31]; ρ = 4 peaks 24, 26, 24 Hz; N_inh 938–3750): `results/laminar_e1b/e1b_result.json`. Permutation null p = 0.2149 (gate 4).
- T1 confirmation seeds 4–6: r_proto 0.377, 0.365, 0.377; r_ab 0.47, 0.35, 0.37; r_gm 0.46, 0.48, 0.50; smooth-null p95 0.3801; crossing on seed 6 only: `results/laminar_e2/t1_confirm_*_T12_verdict.json`.
- Reference seeds 1–3 (N = 4000): r_ab 0.839, 0.857, 0.827; r_gm 0.400, 0.137, 0.407; r_proto 0.376, 0.211, 0.396; crossing 2/3; mid-depth gamma 0.258, 0.264, 0.231 (0.23–0.26): `results/laminar_e2/readout_ceiling.json`, ladder verdicts, `paper/.../data/mid_gamma.json`.
- Mid-depth relative gamma, 12 runs: 0.186–0.308 (0.19–0.31 as stated); S share over −0.6 to −0.3: 0.655–0.662.
- Finite-size ladder (Table): r_ab means 0.15, 0.63, 0.84; r_gm means 0.48, 0.46, 0.31; peak means S 8, 31, 43 Hz; M/D peaks 11/12 Hz at N = 4000 (`results/laminar_e2/lfs_rule.json`).
- Kernel-width table (σ 0.10–0.25): all ranges and counts (r_gm ≥ 0.6: 0, 0, 9, 11; both ≥ 0.6: 0, 0, 2, 4; mid-depth ranges) recomputed from `data/readout_sensitivity.json`.
- Capacity: one covariance 0.853 with cross terms, 0.657 without (58/42 power split), single-M 0.615, σ = 0.10 and 0.20 values: `data/readout_capacity.json`.
- Joint optimum: r = 0.845, mid 0.828, shares 46/49/5%, coherences ±1, grid check: `data/readout_joint.json` (map_mid_full at σ = 0.15).
- Circuit power shares: reference S 0.63–0.71, M 0.18–0.19, D 0.11–0.18; T1 confirmation S 0.74–0.78, M 0.17–0.19, D 0.05–0.08: `data/readout_joint.json` (`circuit`).
- Leave-one-area-out (σ = 0.15): full 0.809 ± 0.051, 11/11 ≥ 0.6; auto 0.624 ± 0.088, 7/11; template 0.933 ± 0.057; σ = 0.10, 0.20, 0.25 also consistent within rounding: `data/readout_capacity_loao.json`.
- Depth placement: selected r_proto 0.720 at (−0.25, −0.05, 0.20), 59 of 1,330 placements pass both bands; eight other ladder runs r_gm 0.64–0.84, r_ab ≥ 0.6 on one (0.610); incoherent shift null best 0.725 with 70 placements; shift draws 12 no-pass, 8 pass, 3 exceed → p = 4/21 = 0.19; conditional 4/9 = 0.44; unit orders S–D–M 0.740, D–S–M 0.692, three null orders: `results/laminar_e2/depth_placement.json`.
- T8 (all arms, seeds 1–3): reference r_ab 0.841, r_gm 0.315, r_proto 0.328, mid 0.251, crossing 2/3; density flat r_ab 0.837, r_gm −0.829, r_proto −0.368, mid 0.195; density permuted r_ab 0.708, r_gm −0.852, r_proto −0.439, mid 0.044; SST/PV flat r_ab −0.720, r_gm 0.508, r_proto 0.174, mid 0.211; SST/PV reversed r_ab −0.739, r_gm 0.492, r_proto 0.146, mid 0.093. Paired descriptive labels and bounds (r_ab 0.13, 1.56, 1.58; r_gm bounds 0.1778, 0.1731 etc.; mid-depth bound 0.046 for flat density) recomputed from `data/t8_summary.json` `comparisons`: all match the text, with the label rule applied as stated. Labels are descriptive (n = 3).
- Supplement Table S1 counts: N_E + N_PV + N_SST per module sum to 6870, 4356, 3025 and total 14,251; ρ = 0.25, 1, 2 match N_SST / N_PV.
- LANSA-derived profile (median over 11 areas, `docs/laminar_motif/data/lansa_density_X.json`): PV peak at −0.10, normalized 0.28 at +0.30; NG peak at −0.5; CB peak at −0.55. Matches Results and Fig. 1 caption.
- File hashes: all 281 entries of `data/sources_sha256.txt` verify (`sha256sum -c`, 281 OK) against the scratch copy of the repository.
- Cited commits: 35 jomission commit hashes named in the records table and text resolve in the clone (`git cat-file -e`), including 5992eb7 (selection run); 351f6048 and e0160dfc (JaxFNE) do not (see A5).

## Not checked

- Figures: no visual inspection of the PNGs (C6 items unscored by this review).
- Table records R3 (PV/SST rates at N = 4000), R11 (T8 per-arm details), and the R-series Table S1–S4 details beyond the reference run.
- Journal text figures and page layout of the compiled PDF (only the log was checked).
- JaxFNE commits (A5 remains UNKNOWN until the JaxFNE repository is available).

## Scores by gate (as read here)

- M1: PASS on errors and references; m8 is a literal-reading defect.
- M2: PASS in the main claims; m1, m2, m4 need calibration.
- M3: DEFECT on A6 (the dirty-run count); numbers otherwise traced.
- M4: DEFECT on A1 and A2 (LANSA access, and E1 gate-3 inputs).
- M5: DEFECT (6 open majors).
