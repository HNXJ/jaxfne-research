# Adjudicated reduction of the 341ca43 rescore (v2)

Scope: the scored text at 341ca43. The repaired text (REPAIRS_341ca43.md) is a new SHA and is not scored here. No 131-agent evaluation was run. The baseline (`reduction.json`, 16.25) is unchanged and kept separate.

## Result

| Measure | Baseline (original reducer) | Adjudicated v2 |
|---|---|---|
| Score (capped) | 16.25 | 22.92 |
| Cap | 49 | 49 (M2, M4, M5 DEFECT) |
| Coverage weight | 0 | 75 (C1 not covered: its groups are UNKNOWN) |
| Gates M1 / M2 / M3 / M4 / M5 | DEFECT / DEFECT / DEFECT / DEFECT / DEFECT | UNKNOWN / DEFECT / UNKNOWN / DEFECT / DEFECT |
| Rows | 2253 raw | 2192 after tokenization correction |
| Sensitivity, C1 per number (not the rule) | n/a | 47.39 raw |

Points, baseline to v2: C1 0 to 0; C2 0 to 6.67 (C2.3 PASS on the third vote); C3 0 to 0; C4 3.75; C5 8.00; C6 3.33; C7 0.45; C8 0.71. The whole change of +6.67 is one criterion item. C2.1 and C2.2 move from disputed to DEFECT by majority, with no point change.

Rounded parts sum to 22.91; the script's unrounded sum is 22.92.

## Gates

- **M3 (answer to: one decisive defect or completeness?).** At baseline M3 was DEFECT because of one row, N1466 (the only DEFECT in the baseline). After adjudication N1466 is UNKNOWN and no DEFECT row remains in M3 scope. M3 is UNKNOWN from completeness: 28 rows in scope are UNKNOWN, namely N1466, N1256 and N0752 (no majority) and 25 rows that were never queued (combined UNKNOWN from one scorer's UNKNOWN against another's PASS).
- **M1.** UNKNOWN pending the underfull-box ruling. The scored text had 1 `LaTeX Warning`.
- **M2, M4, M5.** DEFECT, as in the baseline. Not re-scored after the repairs.

## Row reconciliation (H3)

| | Pre-adjudication (post-correction) | Queued | Final |
|---|---|---|---|
| PASS | 1938 | 16 | 1946 (1922 unqueued + 24 queued) |
| NA | 192 | 0 | 204 (192 + 12) |
| UNKNOWN | 38 | 0 | 42 (38 + 4) |
| DISPUTED | 23 | 23 | 0 |
| DEFECT | 1 | 1 | 0 |
| Total | 2192 | 40 | 2192 |

Tokenization correction: 2253 raw rows, 61 members merged into 59 literals, 2192 post. Rules R2a–R2d and MERGE fired; 19 AMBIG cases were logged and not changed (`corrections.tsv`).

## The nine DEFECT/PASS conflicts (rows with a DEFECT vote)

| Row | Place | t1 | t2 | Adjudicator | Final | Basis |
|---|---|---|---|---|---|---|
| N1466 | results.tex:363 (fig:t8, "1 s rasters: R11") | DEFECT | UNKNOWN | UNKNOWN | **UNKNOWN** | R11 is not in the repo. The stored block figure's raster spans 2–4 s. The adjudicator found no source for the 1 s claim and did not call it DEFECT. |
| N1256 | results.tex:248 ("seeds 4--6") | DEFECT | PASS | NA (index) | **UNKNOWN** | "4" is a seed index. NA gives no majority, so the rule returns UNKNOWN. See ruling 2. |
| N0752 | results.tex:55 ("1/10\,001") | DEFECT | PASS | NA (fragment) | **UNKNOWN** | "1" is the numerator of the value in N0753. See ruling 2. |
| N0753 | results.tex:55 ("10\,001") | DEFECT | PASS | PASS | PASS | E1 record `p_value 0.0` over `n_draws 10000`; the bound (k+1)/(N+1) is derived, not stored. |
| N0872 | results.tex:97 ("513") | DEFECT | PASS | PASS | PASS | Two votes. Source not re-read here. |
| N0873 | results.tex:97 ("356") | DEFECT | PASS | PASS | PASS | Two votes. Source not re-read here. |
| N1093 | results.tex:201 ("1000 E cells per unit") | DEFECT | PASS | PASS | PASS | Mean across the three units is 1000 (`lfs_n1000_s1_T8.json`). |
| N1094 | results.tex:201 ("2000") | DEFECT | PASS | PASS | PASS | Two votes. Source not re-read here. |
| N1095 | results.tex:201 ("4000") | DEFECT | PASS | PASS | PASS | Two votes. Source not re-read here. |

Six resolved to PASS on two votes. Three remain UNKNOWN.

Outside the nine, N0305 (methods.tex:95, "p = 0 is reported as the bound 1/10\,001") is DISPUTED between NA, UNKNOWN and DEFECT, so it is UNKNOWN by the rule. Checked here: E1 `e1_result.json:44,46` and E1b `e1b_result.json:736,738,971,973` hold `p_value 0.0` and `n_draws 10000`. `jomission/laminar/e1_verdict.py` has `N_PERM_DRAWS = 10_000` and writes k/N with no +1. A grep of `jomission/` and `scripts/` finds no `10001`. The sentence "reported as the bound" is contradicted by the stored record, so the adjudicator's DEFECT is supported by source. The rule still returns UNKNOWN because no two votes agree. See ruling 1.

N0087 (discussion.tex:9) was first recorded in a blinding breach (below); its clean rerun gives NA.

## Criteria

Thirteen items were disputed (A and B differ). All thirteen resolved by majority with the third blind scorer; none is UNKNOWN.

| Group | Items PASS | Non-PASS items (all DEFECT) |
|---|---|---|
| C2 | 1/3 | C2.1, C2.2 |
| C3 | 0/4 | C3.1–C3.4 |
| C4 | 1/4 | C4.2, C4.3, C4.4 |
| C5 | 4/5 | C5.1 |
| C6 | 8/12 | fig:schema, fig:weights, fig:readout, fig:t1 |
| C7 | 1/11 | Model, Single-module tests, Readouts, Shared scorer, Readout ceilings, Readout capacity, Finite-size ladder, Test designs, Unplanned runs, Data and code |
| C8 | 1/7 | introduction, methods, results, discussion, supplement, backmatter |
| C1 | 0/3 groups | all three groups UNKNOWN (text 1214, table 636, caption 138 non-NA rows) |

C1 is not a row count. Under the rubric's group rule each group is PASS only if every non-NA row is PASS, so any UNKNOWN in a group leaves the group UNKNOWN and worth 0. The per-number sensitivity (25 × PASS / non-NA = 47.39 raw) is reported and not applied.

## Blinding deviation (must be stated with any use of these verdicts)

The queue file (`queue.json`) was placed in `v2_341ca43/`, a folder the blinding paragraph excluded. Several row agents read it with jq. The earlier check found it held no trace verdicts. One agent (N0087) refused on the conflict and returned UNKNOWN; a rerun from a clean single-row input gave NA (`adjudicate_341ca43/rerun_N0087.json`). The number of row agents that read it is not recorded beyond "several". Treat every row verdict as one vote, not a fully blind one, and the 13 criterion verdicts as unaffected by this breach only if their agents did not open `v2_341ca43/`; that was not checked.

## Independent review scope

`REVIEW_341ca43.md` accepted the reproducibility of the baseline reduction only. It did not re-trace the 13 disputed criterion items. The v2 reduction, the 40 row adjudications and the 13 criterion adjudications have had no independent review.

## Open items

| ID | Item | Effect on gates |
|---|---|---|
| O1 | 25 M3-scope rows (and 13 outside scope) are UNKNOWN without adjudication (38 total) | M3 UNKNOWN; C1 groups UNKNOWN |
| O2 | N1466: R11 absent; "1 s rasters: R11" is cited but not supplied | M3 UNKNOWN |
| O3 | N0305 / N0753: methods and results state the p bound differently | M3 and text |
| O4 | M1 underfull boxes (5) unruled | M1 UNKNOWN |
| O5 | M2 (both criterion scorers DEFECT), M4 (ruling 9415), M5 (six majors) not re-scored after the repairs | DEFECT |

## Owner rulings (ranked)

1. **p-value wording (N0305, N0753).** Options: (a) state the stored value (0 of 10,000 draws) and the derived bound (k+1)/(N+1) as derived; (b) keep the methods sentence and rely on the majority rule. Recommend (a). The rule already returns UNKNOWN for N0305, so (a) is a text repair, not a scoring change.
2. **Classification votes (N0752, N1256).** Options: (a) an adjudicator's kind index or fragment counts as NA when the other two votes disagree; (b) keep the majority rule as written. Recommend (a), applied to all index and fragment rows, not these two only. Gate outcome is the same either way: M3 stays UNKNOWN because of O1 and O2.
3. **Extend adjudication to the 38 unqueued UNKNOWN rows (O1).** Deterministic source lookup first; blind third scorer only where the question is interpretive. Recommend yes, before any rescore. This changes the queue scope, so it needs a ruling.
4. **N1466 (O2).** Supply R11 or the 1 s raster, or narrow "1 s rasters" to what the repo holds. This is an author decision.
5. **M1 underfull boxes (O4).** Recommend: count `LaTeX Warning` lines only (literal reading); underfull boxes stay a note.
6. **C1 group rule.** Recommend keeping the group rule as frozen and reporting the per-number sensitivity beside it.
7. **C2–C8 item decomposition.** It is taken from the scoring workflow, not the rubric. Ratify or replace.

## Reproduction

Inputs and outputs are committed under `adjudicated/`: `population.tsv`, `corrections.tsv`, `queue_key.json`, `summary.json`, `rows/` (40), `crit/` (13), `reduction_v2.json`, `rows_final.tsv`. Scripts are in `../scripts_341ca43/`: `reduce_v2.py` (canon() matches the longest item key inside a label), `make_corrections.py`. Run: `reduce_v2.py V2_DIR ADJ_DIR RESCORE_DIR GATES_V2_JSON OUT_DIR`.
