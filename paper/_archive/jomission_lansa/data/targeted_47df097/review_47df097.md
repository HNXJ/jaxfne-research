VERDICT: REVISE

Scope: diff 1a81a2e..47df097, paper/jomission_lansa. Read only; no manuscript file edited. Checks run in scratch copies outside the repo. Writer logs: data/rescore_39ddfed/repairs/*_style_log.json.

## Findings (ranked)

| id | file:line | class | evidence | fix |
|---|---|---|---|---|
| F1 | results.tex:396-397; abstract.tex:2; discussion.tex:76 | PROPOSITION_CHANGED (cross-section conflict) | results:396 now reads "the attribution of the circuit's r_gm ... to its source spectra, rather than to inter-unit coherence, is INCONCLUSIVE: this observation model does not exclude inter-unit coherence." abstract:2 still reads "which we infer implicates the circuit's source spectra". discussion:76 still reads "the readout control implicates model spectra". results:397 "This conclusion is conditional..." now refers to a withdrawn conclusion. | Make abstract and discussion match the INCONCLUSIVE wording; reword results:397 to "This attribution is conditional on ...". |
| F2 | discussion.tex:78 | PROPOSITION_CHANGED (factual error; pre-existing; kept by repair e) | Candidate: "At lateral offsets 0 and 0.25 the kernels are identical at 0 deg and at 30 deg, differ at 60 deg". Code: scripts/e2_probe_geometry.py contacts() sets z_k = s_k cos(theta), and kernel() uses z, so the depth factor changes with tilt. Replication (21 bins, sigma 0.15, extent 0.5, unit depths -0.4/0/0.3): max abs(K0 - K30) = 0.317 at offsets 0 and 0.25; max abs(K0 - K60) = 0.621. Identity holds across offsets at fixed tilt (diff 0). Data: results/viz/paper_w5 r_proto at N=1000 is 0.334 at 0 deg and 0.183 at 30 deg. results.tex:484 states the correct form. | "At each tilt, offsets 0 and 0.25 give identical kernels (lateral factor 1 for abs(x) <= 0.5); kernels at 0, 30 and 60 deg differ; at 90 deg the depths collapse." |
| F3 | results.tex:396; abstract.tex:2; backmatter.tex:5; discussion (C5 hunk) | process: committed edits not in writer log | Three log entries mark changes REJECTED because "an uncommitted edit by another agent" already held the text: results L398 (INCONCLUSIVE), abstract (spectral-shift null), backmatter ("(commit 341ca43)" removed). All three are in 47df097, so the candidate commits another agent's working-tree edits and the log does not record them as repairs. The C5 repair (e) in discussion (at any depth -> at M; offset restriction; r_proto at 0 and 60 deg only) has no discussion-log entry. | Log each committed hunk with its source and reason, or revert it to the writer's text. Map every diff hunk to one FIXED entry before re-review. Do not commit other agents' edits (CLAUDE.md section 5). |
| F4 | introduction.tex:16 | PROPOSITION_CHANGED (modal to realized; strength up) | "found that the motif could be predicted from these laminar cellular" -> "was predicted from these laminar cellular". The log calls it "same claim, no added certainty". "could be" is a capability hedge; "was" asserts the prediction happened. | Restore "could be predicted", or "was reported to be predictable" with the citation. |
| F5 | results.tex:59; abstract.tex:2 | evidence attribution | "seed 3, with excess 4.78, oscillates only on a 10--80 Hz band, as the E1b seal records." docs/laminar_motif/E1B_SEAL.md:7-10 records the 20--80 Hz call (all three flagged at the 20 Hz edge) and excess 3.04, 3.26, 4.78. It does not state a 10--80 Hz oscillation. This is derived: 21 Hz is more than 2 Hz inside the 10 Hz edge and 4.78 >= 4, so the E1b rule classifies seed 3 as oscillating. | "...oscillates on a 10--80 Hz band under the E1b rule (derived from the seal's 21 Hz peak and excess 4.78; not stated in the seal)." Same fix in the abstract. |
| F6 | results.tex:64-65 | label error (pre-existing; same sentence touched) | "two seeds have peak excess 3.4 and 3.7 ... and the third, with excess 4.5". results/laminar_e1b/e1b_result.json arm_A: seeds 6, 7, 8 have excess at rho=4 of 3.42, 4.53, 3.68. The 4.5 seed is seed 7, second in order. | "seed 7, with excess 4.5". |
| F7 | results.tex:310 | WORDING (numbers verified) | "nominal $n = 4000$, with 5,785 (S), 3,668 (M) and 2,547 (D) E cells per unit". Values match results/laminar_e2/sw_n4000_dens_k1_kd1_sst15_s1_T8.json and lfs_n4000_s2_T8.json "sizes" (E 5785/3668/2547; E+PV+SOM 6870/4356/3025, matching Table S1 text). Mean 4000 is correct, but "nominal n = 4000, with ..." reads as the per-unit count. The log KEPT entry (L312) says these numbers were already in the before-text; 1a81a2e read "N = 4000 E cells per unit (14,251 cells in total, panel D)". | "mean 4000 E cells per unit (5,785 S, 3,668 M, 2,547 D)". Correct the log entry. |
| F8 | methods.tex:326 | term (not repaired) | "The shift null uses ..." while the rest of the paper says "spectral-shift null". Log entry NOT_REPAIRED, flagged for a term pass. | Rename to spectral-shift null. |

## Proposition check (changed sentences)

- WORDING_ONLY: abstract:2 split of "E1 is inconclusive:"; abstract "frequency-shift" -> "spectral-shift null" (term); introduction:24 "somatostatin, or SST, cells"; discussion:13 removal of "The negative result is specific." (scope kept by the next sentence); discussion:25 verdict clauses restructured (verdict labels unchanged, checked against e1b_result.json: arm A INCONCLUSIVE, arm B PASS); results:50 "No signature ... is reported" (same content); results:118-119 "appeared" -> "occurred"; results:405 "found" and punctuation; supplement caption rewording and "Colour" -> "Color".
- NARROWED (OK): abstract:2 "Local field potentials across primate cortex" -> "in the LANSA data, the 11-area mean and V1" (V1 is among the 11 LANSA areas; Fig. 1 observed = mean of 11 areas and V1); results:405 "is out of reach at 0.15" -> "is not reached in the searches run at 0.15" (scope of search); results:400 "needs S and M fully coherent" -> "has S and M fully coherent" (removes necessity claim); discussion:27 "at any depth" -> "at M" (unlogged; see F3); results:134 "we infer that ... reflects" -> "is INCONCLUSIVE" (correct direction, but see F1).
- ADDED, supported: abstract "On fresh seeds 4--6 it passed on none, so the pre-registered test fails" (see numbers); discussion:7 "the pre-registered test on those seeds fails" (SEAL_T1.md:25-26: pass = all 3 seeds; a fail is reported as a fail).
- PROPOSITION_CHANGED: F2 (discussion:78), F4 (introduction:16). Others in this class: none found.

## Numbers (added or removed tokens and recomputed values)

Token diff (added/removed, scripted; false positive "256" = SHA-256):
- Added: 5,785 / 3,668 / 2,547 (results:310; verified, F7); 11, 4, 6 (abstract: 11 areas, seeds 4--6; verified); 0.25, 0, 30, 60 (discussion:78; tilt/offset; see F2); commit 8244f89, blob ba26d3c, density JSON SHA-256 (backmatter; verified below).
- Removed: "(commit 341ca43)" (backmatter; still in methods:335-336 "tracked at commit 341ca43"); no other numeric change.

Verified against stored records:
- T1 fresh seeds 4--6 (results/laminar_e2/t1_confirm_*_verdict.json): r_proto 0.3768, 0.3652, 0.3772 -> 0.377, 0.365, 0.377; r_ab 0.466, 0.354, 0.370 -> 0.47, 0.35, 0.37; r_gm 0.464, 0.480, 0.498 -> 0.46, 0.48, 0.50; smooth_p95 0.3801; pass false in all three. Matches.
- E1b (results/laminar_e1b/e1b_result.json): arm A slopes -6.7, -5.5, -6.4, mean -6.2; 95% t-CI recomputed [-7.75, -4.65] (t=4.303, df=2): matches. Arm B slopes -4.3, -3.9, -4.7; CI recomputed [-5.29, -3.31]; drop 17 (15, 17, 19), CI [12.0, 22.0]: matches. Arm B rho=4 peaks 24, 26, 24 Hz. Gate 4 p=0.2149. Verdicts INCONCLUSIVE (A) and PASS (B): match.
- E1 rho=4 (results/laminar_e1/e1_rho4_seed*.json): peaks 21, 22, 21 Hz; excess 3.04, 3.26, 4.78: match.
- E0 (results/laminar_e0/e0_result.json): f_pk 34.0 vs 33.8 (limit 1.0); lag 7.16 vs 7.04 (limit 0.34); rate E 1.08, PV 11.28: match.
- Probe paragraph (results/viz/paper_w5 per-run rows, seeds 1--3, means recomputed): r_proto at offset 0: 0 deg 0.334/0.387/0.328, 30 deg 0.183/0.261/0.217, 60 deg 0.311/0.357/0.223 (N=1000/2000/4000): match. Offset 0.25 at 60 deg 0.331/0.387/0.284: match. Offset 0.5 at 60 deg 0.430/0.480: match; seed range 0.409--0.444 matches. M_arc at N=1000: 0.55 (0 deg), 0.62 (30 deg): match.
- Offset-0 and offset-0.25 rows are identical at each tilt in the JSON (confirms the "identical at a given tilt" claim in results:484; not the discussion claim, F2).
- Placement count: C(21,3) = 1330 (21 depth values, z_S<z_M<z_D): match. Shift p = 4/21 = 0.19; SE sqrt(p(1-p)/20) = 0.088; sensitivity 4/9 = 0.44: match.
- Window counts: 8 s - 2 s - 6 ms = 5.994 s -> 5 windows; 12 s - 2 s - 6 ms -> 9 windows: match methods:74.
- Probe geometry sets: 36 cells = 4 tilts x 3 offsets x 3 N: match.
- Density JSON (backmatter): tracked at 8244f89, blob ba26d3c; sha256 of the file = 7daccf31a2a83c887eb2e63c54c2fec58180f027a032ab6ed38ed7c04ae0708d, which equals the manuscript's split hash; the .mat SHA-256 is recorded inside the JSON; the .mat is not tracked in this repository: match.
- Provenance (code_provenance.tsv, rows C1--C40): all 40 commits exist; each is an ancestor of local HEAD 47df097 on _temp_lansa_pree_c1; git rev-parse commit:path equals the listed blob for all 40; each commit is the last change to its path. Verified against local HEAD only, not the remote.
- V1 is in the LANSA area list (docs/laminar_motif/data/lansa_density_X.json "areas").

Not re-derived: weight-run figures (r_ab 0.92, 0.53, 0.50, 0.78; M/S ratio 0.25); 59 of 1,330 placements; 0.720 and 0.724 placement values; the 281-file manifest check (sha256sum -c) was not re-run; the 0.853 / 0.848 optimum.

## Writer log (REJECTED and KEPT, per file)

Sampled one or more REJECTED and KEPT entries per file:
- abstract: REJECTED term entry is inaccurate (F3). KEPT PV/SST abbreviation flagged for owner: reasonable.
- backmatter: REJECTED "(commit 341ca43)" reason is accurate but reveals a committed foreign edit (F3). REJECTED repetition entries (different objects): reasonable.
- introduction: REJECTED "can meet the gamma depth criterion" (not a banned verb, ruling 5): reasonable.
- discussion: REJECTED five "consistent with" (only allowed hedge; no same-strength verb): reasonable. KEPT contrast clauses: reasonable.
- methods: REJECTED "(k+1)/(n+1)" (math, outside rule 3): reasonable. REJECTED "(9.9-fold; rec N1 S5)" (record macro): reasonable.
- results: REJECTED L398 (foreign edit, F3); other REJECTED "we infer" repetitions (single opener per paragraph): reasonable.
- supplement: REJECTED caption repetition (captions must stand alone): reasonable.
- NOT_REPAIRED items are logged with reasons; the cross-section "descriptive, uncorrected" restatement is left for an owner decision: reasonable.

## LaTeX build

Candidate 47df097, scratch copy (git archive), latexmk -pdf -interaction=nonstopmode -f main.tex, rc 0: 0 errors, 0 overfull boxes, 31 underfull (1a81a2e: 0, 0, 43), 0 unresolved "??" in text, 39 pages (1a81a2e: 38). Log: /home/hamm/.cache/claude-tmp/build_47df097/paper/jomission_lansa/build.log. Text grew from about 21,800 to 22,400 words (pdftotext): not a defect, noted.

## Open issues

| id | status |
|---|---|
| F1 | must fix before accept |
| F2 | must fix before accept (factual) |
| F3 | must fix before accept (provenance of committed edits) |
| F4, F5 | fix before accept (propositional/attribution) |
| F6, F7, F8 | fix in the same pass (low) |
| 281-file manifest re-check; weight-run and placement numbers | not verified here |

Cannot ACCEPT while F1 and F2 stand: they put a claim in the paper that the stored data and the code contradict or that the repaired sections disagree on.
