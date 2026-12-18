# LANSA rescore at 39ddfed (cycle 2, record; not accepted)

Scored commit: 39ddfed (manuscript sections and main.tex as committed; `_temp_lansa_pree_c1`, WIP).
Rubric: `quality_rubric.md` (unchanged). Reducer: `scripts_341ca43/reduce_v2.py`, unchanged; the
rescore used it as the frozen reduction. Nothing integrated, nothing published, no `main` push.

Three scores are kept apart (not comparable row for row):

| Record | Commit | Score | Cap | Note |
|---|---|---|---|---|
| Original reducer | 341ca43 | 16.25 | 49 (not binding) | `rescore_341ca43/reduction.json` |
| Adjudicated v2 | 341ca43 | 22.92 | 49 | `rescore_341ca43/adjudicated/` |
| This cycle | 39ddfed | **38.8** | 49 (not binding) | this directory |

## 1. Result

| Measure | Value |
|---|---|
| Score (raw = score; cap 49 not binding) | **38.8 / 100** |
| Gates | M1 PASS, M2 DEFECT, M3 DEFECT, M4 DEFECT, M5 DEFECT |
| Coverage (weight whose items were all checked) | 75 / 100 (C2–C8); C1 UNKNOWN |
| Sensitivity, not the rule (C1 per number) | 62.73 |

Points by criterion (rubric weight; items PASS):

| Criterion | Weight | Points | Items PASS | Status of non-PASS items |
|---|---|---|---|---|
| C1 numerical accuracy | 25 | 0.00 | groups | text UNKNOWN (1378 non-NA rows), table UNKNOWN (648), caption DEFECT (142) |
| C2 calibration | 20 | 6.67 | 1/3 | C2.1, C2.2 DEFECT |
| C3 statistics | 15 | 11.25 | 3/4 | C3.4 DEFECT |
| C4 reproducibility | 15 | 3.75 | 1/4 | C4.1–C4.3 DEFECT (see M4) |
| C5 consistency | 10 | 8.00 | 4/5 | C5.5 DEFECT |
| C6 figures | 5 | 4.58 | 11/12 | fig:weights DEFECT |
| C7 methods | 5 | 4.55 | 10/11 | "Unplanned runs" DEFECT (both scorers DEFECT; not disputed) |
| C8 prose | 5 | 0.00 | 0/7 | all seven sections DEFECT |

## 2. Numeric population

| Step | Count |
|---|---|
| Raw tokens (extractor with the `\geq0.6` fix) | 2470 |
| Merged thousands separators (MERGE) | 66 members removed, 64 literals |
| Population after correction | 2404 |
| Final: PASS / NA / UNKNOWN / DEFECT | 2076 / 236 / 91 / 1 |
| M3 scope (abstract, results, discussion, tables, captions): PASS / NA / UNKNOWN / DEFECT | 1567 / 103 / 80 / 1 |

Queue (both traces not agreeing): 17 rows, third blind vote each. Adjudicated: 11 PASS, 5 NA, 1 DEFECT.
Sole DEFECT: N1539 (results.tex:312, caption): "N = 4000 E cells per unit (14,251 cells…)". The
realized E counts per unit are 5,785 / 3,668 / 2,547 (`results/laminar_e2/t1_kd1p41_n4000_s1_T8.json`,
sizes); 4000 is the nominal layout parameter. 14,251 is the total of all cells (E, PV and SST); total E is 12,000. The text needs "nominal n = 4000" with the per-unit E counts. (Corrected 2026-11-30; see INTEGRITY_AUDIT.md section 4.)
This DEFECT alone sets M3 to DEFECT.

## 3. Gates

| Gate | Status | Basis |
|---|---|---|
| M1 | PASS | In-place build of the 39ddfed tree (`build_r25`, latexmk rc 0): 0 undefined control, 0 LaTeX Warning, 0 undefined refs or citations, 0 overfull, 11 underfull, 43 pages. Figures rendered (0 pending stubs). |
| M2 | DEFECT | Worst of two blind scorers (conservative rule, recorded). A: DEFECT, results.tex:397–400 infers that r_gm "reflects its source spectra rather than any inter-unit coherence" while the shift null is "not decisive" and the readout "admits a coherent solution". B: PASS. |
| M3 | DEFECT | N1539 (§2). |
| M4 | DEFECT | Both scorers DEFECT. `data/code_provenance.tsv` has 25 rows (C1–C25); supplement.tex:129–135 cites C26–C32 (run_e0_scored.py, e0_verdict.py, run_e1_scored.py, e1_verdict.py, e1b_run.py, e1b_score.py, caminos_analysis.py), and backmatter.tex:5 says the file covers each cited script. backmatter.tex:2 cites `docs/laminar_motif/data/lansa_density_X.json`, which is in neither the D6 manifest nor a stated-unavailable line. The D6 manifest verified 281/281 (`sha256sum -c`, 0 missing, 0 mismatch). |
| M5 | DEFECT | Fresh reviewer, 9 open majors (`m5_review_result.json`): M1 archive, DOI and code location (commit 341ca43 is not an ancestor of origin/dev; the access route for the LANSA source is not named); M2 simulation environment not reproducible (JaxFNE 0.5.8/0.5.9 mix, event-delivery mode of the T8 controls UNKNOWN, matmul precision and jax version not recorded for E2); M3 fresh-seed confirmation from dirty-tree runs; M4 E0 gate-4 receipt not cited; M5 density-sum construction and unstated depth-bin ranges; M6 stationary drive vs peri-stimulus targets; M7 headline numbers conditional on an unstated sigma (0.15 ASSUMED) and an unverified delay and GABA coefficient; M8 full texts of Mulvey2024 and Herrera2026 not read; M9 three seeds per condition with uncorrected multiplicity. Minor items m1–m5 in the same result. |

Score cap: any DEFECT gate caps at 49; the raw score 38.8 is below the cap, so the cap does not bind.

## 4. Criteria disputes (third blind scorer)

| Item | A | B | Third | Final |
|---|---|---|---|---|
| C2.1 abstract calibration | DEFECT | PASS | DEFECT | DEFECT |
| C2.2 verbs and labels | DEFECT | PASS | DEFECT | DEFECT |
| C4.4 data access | DEFECT | PASS | PASS | PASS |
| C5.5 results and discussion agree | DEFECT | PASS | DEFECT | DEFECT |
| C6 fig:reference | DEFECT | PASS | PASS | PASS |
| C6 fig:weights | DEFECT | PASS | DEFECT | DEFECT |
| C7 Model | PASS | DEFECT | PASS | PASS |
| C8 abstract | DEFECT | PASS | DEFECT | DEFECT |
| C8 introduction | DEFECT | PASS | DEFECT | DEFECT |
| C8 supplement | DEFECT | PASS | DEFECT | DEFECT |
| C8 backmatter | DEFECT | PASS | DEFECT | DEFECT |

## 5. Protocol deviations (disclosed)

1. Source location: the traces, criterion scorers and adjudicators read run records from the checkout
   `/home/hamm/workspace/dev/jomission-lansa/results/`, not from a clone pinned to 39ddfed (as the 341ca43
   cycle did). Those records are not pinned to 39ddfed; the M4 check is the only one run against a pinned
   clone plus the source worktree.
2. Scratch files: the 62 trace agents and the adjudicators wrote helper scripts and text files into the
   output folder (`rescore_39ddfed/`), not only the named verdict files. The verdict JSON files are the
   outputs; the helper files are not committed here. The verdicts were not checked for influence from
   those helpers.
3. The M5 reviewer returned its report as structured output only; no `m5_review.md` was written
   (the workflow asked for one; the file is absent). The full report is in `m5_review_result.json`.
4. The reducer is `scripts_341ca43/reduce_v2.py` unchanged. Two changes are new in this cycle and are
   recorded: the extractor fix (`scripts_r2/extract_numbers.py`, adds 13 rows on the 341ca43 text) and
   the R2e rule (`scripts_r2/make_corrections.py`, fraction numerator in `1/10,001`, 13 rows NA; the
   side effect is the `(k+1)` and `(N+1)` constants in the same sentences).
5. M2 is the worst of two scorers, not a third adjudication. This follows the 341ca43 practice and is
   stated as a rule here, not as a frozen rule.

## 6. Open items (not repaired in this cycle)

- N1539 caption wording (M3 DEFECT): one edit, new SHA, needs its own rescore.
- M4: add C26–C32 provenance rows (commit and blob SHA-1 from git) and a statement for
  `docs/laminar_motif/data/lansa_density_X.json`, or state each as unavailable. One edit, new SHA.
- C2.1, C2.2, C5.5, C8 (all sections), fig:weights: prose and caption wording, each needs checking
  against its own sentence; not repaired here.
- M5 majors M1–M9: owner items (archive, access route, code location) and science items (the
  three-seed inference, the matched-window control, the density-sum sensitivity, the sigma statement).
  Several need new runs under a sealed specification and are not authorized here.
- C1 text and table: UNKNOWN for 80 M3-scope rows, which need source locations not yet found.

## 7. Files

- `reduced/reduction_v2.json`, `reduced/rows_final.tsv`: the reduction.
- `queue/`: queue key, queued rows, disputed criteria.
- `corrections/`: tokenization corrections (MERGE, R2a–R2e), population, summary.
- `trace1_*.json`, `trace2_*.json`: blind traces, 62 batches each.
- `criteria/`: scorer A and B outputs for C2–C8, M2, M4.
- `adj/`: third-vote adjudication, rows and criteria.
- `gates_39ddfed.json`: gate statuses and basis.
- `m5_review_result.json`: fresh reviewer result.
- `numbers_39ddfed.tsv`: the extractor output on 39ddfed.
- Workflow scripts: `scripts_r2/workflows/rescore_39ddfed.js`, `adjudicate_39ddfed.js`.
- Code: `scripts_r2/extract_numbers.py`, `make_corrections.py` (R2e), `make_queue.py`; `make_batches.py`
  and `reduce_v2.py` from `scripts_341ca43/`, unchanged.
