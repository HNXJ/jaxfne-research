# Review of rescore at 341ca43 (read-only)

Raw outputs: recompute_stdout.txt, chk_out.txt, sha_out.txt, chk.py, chk2.py in this directory.

## 1. Rule audit (reducer vs rubric 6f0e51c)
Rubric fixes: gates M1-M5, weights C1..C8 = 25/20/15/15/10/5/5/5, per-item PASS fraction, caps 49 (any gate DEFECT) / 89 (any UNKNOWN), coverage = weight whose items were all checked.
Reducer matches: weights (WEIGHT dict), cap logic (DEFECT checked first, then UNKNOWN), M3 scope zones (abstract, results, discussion, table, caption; zone vocabulary in batches has exactly these names plus methods, supplement, introduction, backmatter, front-matter), score = weight*PASS/len(items).
Departures (none is in the rubric text; the rubric does not define them):
| # | Departure | Changes score? |
|---|---|---|
| D1 | Rubric lists no item names for C2-C8; reducer fixes ITEMS (C2 3, C3 4, C4 4, C5 5, C6 12 figs, C7 11 sections, C8 7 sections). | No (scorers used the same keys; all 14 crit files map, see 3) |
| D2 | C1 = 3 groups (text, table, caption), equal thirds. "text" = every zone except table/caption (includes methods, supplement, backmatter, front-matter). Rubric: "text, every results and supplement table, captions". Methods/discussion tables are counted in the table group. | Raw only; cap 49 binds anyway |
| D3 | Row combination (PASS+PASS, DEFECT+non-PASS = DEFECT, PASS vs DEFECT/NA = DISPUTED = 0) and item combination are decision rules, absent from rubric. DEFECT+UNKNOWN = DEFECT (N1466). | Raw only (see F2) |
| D4 | M1 and M4 are taken from gates JSON, not computed. M4 DEFECT rests on owner ruling 9415, stricter than the rubric text ("hash-verifiable or text states unavailable"; text marks [UNVERIFIED]/[MISSING]). | No: M1, M3, M5 are DEFECT independently |
| D5 | Coverage: DISPUTED items count as unchecked; C1 coverage needs no group UNKNOWN. Result 0 of 100. | Reported number only; conservative |
Cap: any gate DEFECT gives 49; here M1-M5 all DEFECT; score = raw 16.25 < 49, so the cap does not bind. Cap arithmetic is correct.

## 2. Recompute
Inputs symlinked into recomputed/ (reducer reads traces from OUT_DIR and batches from OUT_DIR/../batches_341ca43; symlink removed afterwards for trace/crit files). `python3 -I reduce_rescore.py recomputed /dev/null batches_341ca43/index.json gates_341ca43.json` rc=0.
`diff recomputed/reduction.json rescore_341ca43/reduction.json`: IDENTICAL.
Rows: 57 tsv = 57 index entries; 2253 rows, 2253 unique ids; trace1 and trace2 each cover every batch id (0 missing, 0 extra, 0 duplicate). Counts: PASS 2035, NA 128, DISPUTED 48, UNKNOWN 41, DEFECT 1. Per-trace vocab: PASS 4148, NA 295, UNKNOWN 53, DEFECT 10.

## 3. Criterion parsing
14 crit files (C2..C8 x A,B) plus crit_M2 A,B: every scorer item name maps to a reducer key (exact or "key label"); no unmapped names, no key lacking an item, no duplicates; B files all parse. Item status after combine: C2 3 DISPUTED (A all DEFECT, B all PASS); C3 2 DISPUTED; C4 1; C5 1; C6 3; C7 2; C8 1.

## 4. Spot re-trace (random.Random(341), sorted pools; plus N1466)
| Row | Value / line | Verdict |
|---|---|---|
| N1340 PASS | results.tex:295 table "E->SST 0.5"; tag wesS0p5_wesM0p5 file exists | AGREE both traces and combined |
| N0713 PASS | results.tex:22 "0.28 at +0.30"; both cite lansa_density_X.json (0.283) | AGREE (file not opened; traces agree on 0.283) |
| N1310 PASS | results.tex:277 "1.25-fold"; verdict.json tag wpeM1p25, crossing_2se true | AGREE |
| N2230 PASS | table:177 "10"; e2_motif_figure.py:45 BANDS image (10.0,30.0) | AGREE |
| N0188 DISPUTED | methods.tex:41 "0.5" is a fragment of "0.5.9"; record jaxfne_version 0.5.9 | T1 PASS, T2 NA: tokenizer artifact; I side with NA; combined DISPUTED follows the rule |
| N0056 DISPUTED | backmatter.tex:2 day "29" of 2026-11-29 | T1 NA correct, T2 UNKNOWN wrong; combined DISPUTED by rule, truly NA |
| N0055 DISPUTED | month "11" of same date | same as N0056 |
| N1933 DISPUTED | supplement.tex:127 commit id 2575673; git log gives 2575673 for e2_concept_panels.py | T2 PASS correct on content, T1 NA (identifier); DISPUTED by rule |
| N0866 UNKNOWN | results.tex:90 numerator "1" of 1/10 001; e1_result.json n_draws 10000, p 0.0 | T1 UNKNOWN, T2 PASS; derivable (1/(10000+1)); UNKNOWN combined by rule, arguably PASS |
| N1840 UNKNOWN | results.tex:496 "0.979"; T2 value 0.9791 only in a scratch npz, not in repo | AGREE UNKNOWN (no stored source) |
| N1466 DEFECT | results.tex:363 "1 s rasters": e2_paper_block.py:63 WINDOW_S=2.0 (T8 block pngs); e2_stack_figure.py:82 1.0 s | T1 DEFECT, T2 UNKNOWN. CANNOT-CHECK which generator produced results/viz/t8 block rasters; the conflict is real. Combined DEFECT follows rule D3 |

## 5. M4 deterministic checks
In lfs_check_341 (HEAD 341ca43): `sha256sum -c paper/jomission_lansa/data/sources_sha256.txt`: rc=0, 281 OK, 0 FAILED. `git lfs ls-files -l | wc -l` = 33.

## Findings
| id | sev | issue | evidence |
|---|---|---|---|
| F1 | minor | Roughly 4 of 11 sampled non-PASS rows are tokenizer fragments (date day/month, version "0.5", commit id) or derivable constants (the "1" of 1/10 001) that yield DISPUTED/UNKNOWN. These zero C1 table/caption groups and C1 coverage and lower raw score. | N0188, N0055, N0056, N1933, N0866 |
| F2 | minor | M3 DEFECT and C1 text DEFECT rest on one row (N1466) where trace2 said UNKNOWN, not PASS; rule D3 turns DEFECT+UNKNOWN into DEFECT. The conflict itself is genuine (2.0 s vs 1.0 s generators), so the verdict is plausible but not corroborated by a second trace. | row N1466; scripts lines above |
| F3 | minor | Score 16.25 is a floor under D2/D3/D5 conventions that the rubric does not define; reported coverage 0 is conservative (DISPUTED items were checked by both scorers). | reducer lines 71-98, 185 |
No score-changing departure: the reported score is unaffected by cap, and the three DEFECT gates (M1, M4, M5) plus M2 and M3 each independently cap at 49.
