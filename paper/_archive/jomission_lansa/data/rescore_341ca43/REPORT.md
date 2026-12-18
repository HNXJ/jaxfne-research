# LANSA rescore at 341ca43 (WIP record, not accepted)

Scored commit: 341ca43 (manuscript text unchanged; origin `_temp_lansa_pree_c1` tip = 341ca43 when scored).
Frozen rubric: `quality_rubric.md` at 6f0e51c. No integration, no publication, no `main` push.
Any manuscript change creates a new SHA and needs its own rescore.

## 1. Result

| Measure | Value | Basis |
|---|---|---|
| Rubric score | **16.25 / 100** (raw 16.25 < cap 49, so the cap does not bind) | `reduction.json` |
| Gates | M1 DEFECT, M2 DEFECT, M3 DEFECT, M4 DEFECT, M5 DEFECT | §2 |
| Coverage weight | 0 / 100 (no criterion or C1 group fully checked) | `reduction.json` `coverage_weight` |
| Evidence coverage, token level | 2035 PASS of 2125 non-NA numeric rows = 95.8% | not a quality measure |
| Workflow stage | stage 10 of 15, not passed | handoff record; not re-derived here |

Three measures kept apart (the mapping of criteria to themes is mine, not the rubric's):

| Theme | Criteria and gates | Points |
|---|---|---|
| Scientific evidence | C1 (25), C2 (20), C3 (15), M2, M3 | 0 / 60 |
| Reproducibility | C4 (15), M4 | 3.75 / 15 |
| Manuscript quality | C5 (10), C6 (5), C7 (5), C8 (5), M1, M5 | 12.50 / 25 |

The score is 16.25 because every gate is DEFECT and most items are DEFECT or DISPUTED (§3, §4).
DISPUTED items score 0 under the frozen reduction, so the score is a floor, not an estimate.

## 2. Gates

| Gate | Status | Basis | Open |
|---|---|---|---|
| M1 | DEFECT | Literal rule: one `LaTeX Warning` from `\begin{table}[h]` at `sections/discussion.tex:49`. Build at d289583 had 0. 36 pages. | One-token change `[h]`→`[ht]` creates a new SHA; not applied. |
| M2 | DEFECT | Both criterion scorers DEFECT (A: 6 defects; B: 2 defects, overlapping). | §5 lists them. |
| M3 | DEFECT | One DEFECT row, N1466 (source conflict, §4.2). In M3 scope: 1572 PASS, 34 DISPUTED, 27 UNKNOWN, 1 DEFECT, 47 NA. | Resolve N1466 and the 62 non-PASS M3-scope rows (34 DISPUTED, 27 UNKNOWN, 1 DEFECT). |
| M4 | DEFECT | Owner ruling 9415. Sub-checks PASS: 281/281 hashes (fresh clone, LFS content); 33/33 LFS objects match oid; 25/25 provenance commits ancestors; 25/25 blob SHA-1s match. | No archive location, DOI or access terms; LANSA rights UNKNOWN (owner); 5 LFS `.npz` outside the manifest; text says 28 LFS objects, 33 are tracked. |
| M5 | DEFECT | Fresh skeptical review (`m5_review.md`): 6 open majors. | §5.2. |

## 3. Criteria (46 items; A/B = blind scorers; final = frozen reduction)

| Item | A | B | Final |
|---|---|---|---|
| C2.1 abstract calibration | DEFECT | PASS | DISPUTED |
| C2.2 verbs and verdict labels | DEFECT | PASS | DISPUTED |
| C2.3 limitations and hypothesis framing | DEFECT | PASS | DISPUTED |
| C3.1 units of inference | PASS | DEFECT | DISPUTED |
| C3.2 sidedness | DEFECT | DEFECT | DEFECT |
| C3.3 multiplicity | DEFECT | PASS | DISPUTED |
| C3.4 effect size and interval | DEFECT | DEFECT | DEFECT |
| C4.1 code | PASS | PASS | PASS |
| C4.2 environment | DEFECT | DEFECT | DEFECT |
| C4.3 run records and data | DEFECT | PASS | DISPUTED |
| C4.4 data access | DEFECT | DEFECT | DEFECT |
| C5.1 text agrees with figures | DEFECT | PASS | DISPUTED |
| C5.2 text agrees with captions | PASS | PASS | PASS |
| C5.3 text agrees with tables | PASS | PASS | PASS |
| C5.4 text agrees with supplement | PASS | PASS | PASS |
| C5.5 results and discussion agree | PASS | PASS | PASS |
| fig:schema | DEFECT | PASS | DISPUTED |
| fig:reference | PASS | PASS | PASS |
| fig:scorer | PASS | PASS | PASS |
| fig:scatter | PASS | PASS | PASS |
| fig:weights | DEFECT | PASS | DISPUTED |
| fig:t8 | PASS | PASS | PASS |
| fig:readout | DEFECT | DEFECT | DEFECT |
| fig:csd | PASS | PASS | PASS |
| fig:s-reference | PASS | PASS | PASS |
| fig:seeds | PASS | PASS | PASS |
| fig:s-ladder | PASS | PASS | PASS |
| fig:t1 | PASS | DEFECT | DISPUTED |
| C7 Model | DEFECT | DEFECT | DEFECT |
| C7 Linear-response framework | PASS | PASS | PASS |
| C7 Single-module tests E0 and E1 | DEFECT | DEFECT | DEFECT |
| C7 Readouts | DEFECT | DEFECT | DEFECT |
| C7 Shared scorer | DEFECT | PASS | DISPUTED |
| C7 Readout ceilings | DEFECT | DEFECT | DEFECT |
| C7 Readout capacity | DEFECT | PASS | DISPUTED |
| C7 Finite-size ladder | DEFECT | DEFECT | DEFECT |
| C7 Test designs | DEFECT | DEFECT | DEFECT |
| C7 Unplanned runs | DEFECT | DEFECT | DEFECT |
| C7 Data and code | DEFECT | DEFECT | DEFECT |
| C8 abstract | PASS | PASS | PASS |
| C8 introduction | DEFECT | DEFECT | DEFECT |
| C8 methods | DEFECT | DEFECT | DEFECT |
| C8 results | DEFECT | DEFECT | DEFECT |
| C8 discussion | DEFECT | DEFECT | DEFECT |
| C8 supplement | DEFECT | DEFECT | DEFECT |
| C8 backmatter | DEFECT | PASS | DISPUTED |

Counts: 15 PASS, 18 DEFECT, 13 DISPUTED. C1 (numeric) groups: text DEFECT (one row, N1466); table UNKNOWN; caption UNKNOWN.

## 4. Numeric rows (C1 and M3)

Rows 2253: PASS 2035, NA 128, DISPUTED 48, UNKNOWN 41, DEFECT 1. Full table with both traces and cited sources: `disputes_341ca43.tsv` (90 rows).

### 4.1 Composition of the 90 non-PASS rows (trace 1 / trace 2)

| Pair | Rows | Reading |
|---|---|---|
| NA / PASS | 23 | Mostly tokenizer fragments: `000` of `10\,000`, `0.5` of `0.5.8`, `1,330` split at the comma, `T1`. |
| PASS / NA | 10 | Same kind, reversed. |
| UNKNOWN / PASS | 26 | Trace 1 could not locate the source; trace 2 located it. |
| PASS / UNKNOWN | 10 | Reversed. |
| UNKNOWN / UNKNOWN | 5 | No source located by either trace. |
| NA / UNKNOWN | 5 | |
| DEFECT / PASS | 9 | Real source conflicts. Listed in §4.2. |
| UNKNOWN / NA | 1 | |
| DEFECT / UNKNOWN | 1 | N1466. |

The 33 NA-versus-value rows are a tokenisation artifact. Under the frozen reducer they score as DISPUTED, so they count as 0.
Merging the fragments would change the row set, which means a re-run of the 114 trace agents.
That is a method change, so it is not applied here.

### 4.2 Source conflicts (show both sides; not adjudicated here)

| Row | Location | Claim | Trace 1 (DEFECT) | Trace 2 (PASS) |
|---|---|---|---|---|
| N1256 | results.tex:248 | "no reference run on seeds 4--6 exists in this checkout" | `o38s_pc_ref_n4000_s4_T8.json`, `…_s5_T8.json` exist in results/laminar_e2 at 341ca43 (checked) | `t1_confirm_…_s{4,5,6}_T12_verdict.json` |
| N0752–N0754 | results.tex:55 | E1 permutation p ≤ 1/10,001 | `e1_result.json` `c4_permutation_test.p_value` | same record, `c4_permutation_test` |
| N0872–N0873 | results.tex:97 | in-degree about 810, 513, 356 per cell | `caminos_stack.py` local_p (kd=1) on `lansa_density_X.json` | `t8_ref_n4000_s1_T8.json` edges |
| N1093–N1095 | results.tex:201 | 1000, 2000, 4000 E cells per unit | `lfs_n*_T8.json` modifiers and sizes | `lfs_n*_T8.json` layout/sizes |
| N1466 | results.tex:363 | "1 s rasters" | `e2_paper_block.py:63` WINDOW_S = 2.0 (T8 block PNGs) | UNKNOWN; `e2_stack_figure.py:82` uses 1.0 s |

N1466 is the only DEFECT in M3 scope. Under the reducer rule (DEFECT + UNKNOWN = DEFECT) it sets M3 and the C1 text group to DEFECT. The conflict is real, and the generator for the block rasters is not established.

## 5. Scientific-evidence findings (M2, C2, M5)

### 5.1 M2 (both scorers DEFECT)

Shared finding (both scorers):
- `discussion.tex:22–23` "so the model's deep alpha-beta depends on it": causal dependence from exploratory n=3 controls that change in-degree and rates too.

Scorer A only:
- `abstract.tex:2` "Laminar densities predict it across areas": uncited in the abstract.
- `abstract.tex:2` "implicating the circuit's source spectra" omits the qualifiers "we infer" and "conditional on the three-source readout".
- `abstract.tex:2` "no seed oscillated at ratio 4" omits seed 3 oscillating on the 10–80 Hz band.
- `abstract.tex:2` "raised r_proto from 0.38 to 0.72" omits "exploratory and unsealed".
- `discussion.tex:37–39` "consistent with a primate column that needs such a generator above layer 4": necessity asserted for an untested generator.
- `discussion.tex:80–82` "probe tilt changed the laminar contrast metric without raising r_proto" at offset 0.25: conflicts with Results at that offset.
- `results.tex:246–247` "the failure is in band placement, not noise": causal conclusion from within-run halves only.
- `results.tex:325`, `383`: T8 labelled "pre-registered" (seal S7) while `results.tex:327` and Methods call the controls exploratory.
- `discussion.tex:18` "the controls show that the reference map is fragile": exploratory n=3 upgraded (lower severity).

Scorer B only:
- `results.tex:353–354` "the reference's frequency split needs a balance": necessity inferred from four exploratory controls.

Internal inconsistency: scorer B marks C2.1 PASS for the abstract and in the same run marks M2 DEFECT on `discussion.tex:22–23`. The two verdicts overlap and are not reconciled.

### 5.2 M5 (fresh review, 6 open majors; `m5_review.md`)

- A1 Data access for LANSA input is `[MISSING]` (`backmatter.tex:2,5`). Acquisition route and terms unstated; the .mat hash is recorded only in `lansa_density_X.json`.
- A2 E1b gate-3 count arrays cited at a Windows path; not in repo or hash manifest.
- A3 E0 Poisson null and known-answer test not reported; PASS label unsupported (`E0_SEAL.md:33`).
- A4 T8 control arms have UNKNOWN execution route; "pre-registered primary outcome" applied to them.
- A5 JaxFNE source SHA not recorded for headline runs; T1 reference mixes 0.5.8 (seeds 2, 3) and 0.5.9 (seed 1).
- A6 Dirty-tree count 27 does not trace; recount finds 14 JSON records with `git_dirty: true`.

These are a fresh reviewer's findings. Under H1 they are hypotheses until checked against source. M5 stays DEFECT until each is closed or refuted with evidence.

## 6. Reproducibility of the reduction

- Reviewer (independent, read-only; `REVIEW_341ca43.md`): **ACCEPT** for reproducibility of the reduction. The re-run reduction.json is identical to the original. All 2253 rows are unique; both traces cover every row. All criterion files parse and map to keys. M4 hash check: 281 OK, 0 FAILED; 33 LFS objects.
- The reviewer's spot re-trace covered 4 PASS rows (N1340, N0713, N1310, N2230), N1466, and five non-PASS rows (N0188, N0055, N0056, N1933, N0866, N1840 included). It did not re-trace the 13 DISPUTED criterion items.
- Reducer edits made before the only scoring run: (1) criterion item names match by key (`C4.1 code`, long `C5.1` labels); (2) M2 reads both scorers' items. The unedited code would have looked up the exact names `C4.1` and `M2`, so these items would have fallen to UNKNOWN. That was reasoned from the code, not observed in a run. The reviewer confirmed the rules are otherwise unchanged.
- Reviewer's rule notes (decisions, not in the rubric): row combination (PASS vs DEFECT/NA = DISPUTED = 0; DEFECT + UNKNOWN = DEFECT); coverage counts DISPUTED items as unchecked; score is a floor under these conventions.

## 7. Unresolved (owner or authors)

- M4: archive location, DOI, access terms (`m4_access_terms_template.md`, all [OWNER]); LANSA rights UNKNOWN; 5 LFS `.npz` outside the manifest.
- JaxFNE pin: `pyproject.toml` 0.5.8 vs 72 run records naming 0.5.9.
- LANSA run environment UNKNOWN (`manifests/environment.json` is a macOS 2026-08-23 record, superseded).
- Cross-term (0–12%) and auto-only (0.19–0.30) ranges: the criterion scorers trace them to `readout_sensitivity.json` (0.0003–0.124; 0.188–0.304). Not confirmed at numeric-row level.
- The 9 DEFECT-versus-PASS rows (§4.2), N1256 first.

## 8. Decisions needed

1. Whether to adjudicate the 13 DISPUTED criterion items with a third blind scorer. Under the frozen rule they score 0, so the current 16.25 is the rule's result, not a judgment on quality.
2. Whether to fix the tokenizer (merge fragments, count `10\,000`, `1,330`, version strings as one token) and re-run the traces. This changes the row set.
3. Manuscript fixes for M1 (`[h]`→`[ht]`), M2 and M5 majors. Each creates a new SHA and needs a new rescore.

## 9. Files

- `reduction.json`, `gates_341ca43.json`, `m5_review.md`, `crit_*_{A,B}.json`, `trace1_bNNN.json`, `trace2_bNNN.json`: raw outputs. Batches in `../batches_341ca43/`.
- `disputes_341ca43.tsv`: 90 non-PASS rows, both traces side by side.
- `REVIEW_341ca43.md`: independent reduction review.
- Scripts in `../scripts_341ca43/`: `reduce_rescore.py` (patched as §6), `make_disputes.py`, `extract_numbers.py`, `make_batches.py`, `make_m4_manifest.py`, `exclude_341.txt`, `numbers_341ca43.tsv`. The scripts were run from scratch paths; they are copied as the record of what ran.
- M4: `../m4_archive_manifest.tsv` (301 rows, all rights UNKNOWN), `../m4_access_terms_template.md`, `../m4_dependencies.md`.
