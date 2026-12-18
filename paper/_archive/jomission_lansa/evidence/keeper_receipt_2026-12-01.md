# Keeper block receipt: LANSA closure round, 2026-12-01

Block: close the d920a2b closure-round findings (M3, M4) and check gates M1 to M5.
Formation: PREE–GDSS (owner decision 9415 cycle).
Baseline: d920a2b (observed; the closure reviewers read this commit).
Result: 290335e, manuscript fix commit; 323ba28, calibration wording fixes made after the M2 and M5 reviews (branch `_temp_lansa_pree_c1`; the push adds the local commits to origin).

## Verified deltas in 290335e

1. `sections/results.tex:113`: removed "depth $-0.4$" from the per-frequency maximum sentence. The clean sensitivity JSON records the lead-unit count (S at 97 to 101 of 101), not the joint count with depth.
2. `sections/methods.tex:135`: "no control run on the sealed E0 raster is recorded"; `results/laminar_e0/` holds the scored records `e0_seed1.json` to `e0_seed5.json`. Source: closure reviewer M4, finding 0 (verifier PARTIAL, wording only).
3. `sections/methods.tex:188`: states the return depth of off-soma sources (z_u). Source: `scripts/e2_csd.py:47` (RETURN_AT_SOMA = −0.05) and `:75`.
4. `sections/discussion.tex:77`: the probe means cite the `*_probe_geometry.json` files, hashed in D6, in `results/viz/paper_w5`. Source: closure reviewer M4, finding 1 (CONFIRMED).
5. `sections/supplement.tex:180`, record R14: cites the three V3 atlas PNGs by glob. Source: closure reviewer M4, finding 2 (CONFIRMED, major by the reviewer's reading; fixed).
6. `sections/backmatter.tex:2`: states that five manifests are not hashed and rest on git. Source: closure reviewer M4, finding 3 (PARTIAL, minor).
7. `main.md:46`: abstract count 263 to 271 (stripped-LaTeX, whitespace rule). Source: closure reviewer M3, finding 3 (PARTIAL; the count is 271 by the rule that gives 263 before d160588).

## Checks (outcomes)

- Build: `latexmk -pdf -interaction=nonstopmode -outdir=<scratch> main.tex` returned 0. Final pdfTeX pass: 0 `LaTeX Warning`, 0 `Package ... Warning`, 0 `ignored error`, 0 `!` errors, 0 Overfull, 13 Underfull. Earlier passes report `tab:records` undefined; the final pass reports none. 49 pages. Post-fix build at 323ba28: the same counts and 49 pages.
- Hashes, from repo root: `sources_sha256.txt` 295 of 295 OK; `o38s_sha256.txt` 353 of 353 OK; `outside_d6_sha256.txt` 65 of 65 OK.
- Provenance: `data/code_provenance.tsv`, 45 rows, 0 mismatches (blob SHA-1 against `git hash-object`).
- M3 closure (methods, tables, discussion, captions): 0 MISMATCH. Items reviewed as UNTRACED were traced by verifiers. Fig S1 font sizes: producer `scripts/e2_paper_block.py` (constants at lines 72 to 82). Fig S3 colour limits: `scripts/e2_ladder_map.py:70,74,83` and `scripts/e2_paper_block.py:482-483`. Reference T12 absence: holds in every record set searched. Results captions: about 330 numbers read, 0 MISMATCH, 0 UNTRACED; the four UNKNOWN items were resolved by verifiers (`results.tex:181` REFUTED, `:20-23` observed in run JSON, `:100-121` REFUTED apart from item 1 above, abstract count fixed in item 7).
- M4 closure: all 775 manifest entries (sources 295, o38s 353, outside 65, weight runs 8, rerun 30, control 24) pass `sha256sum -c`; 0 missing. Inline SHA-256 values in backmatter for the five `.npz` files match the files.
- M1: PASS (final pass as above).
- M3: PASS on the checked set. Coverage is not exhaustive: the reviewers did not read every table cell in every supplement table.
- M4: PASS after items 4 to 6.
- M2 (verdict calibration, full read of abstract, results and discussion), run at 290335e: 32 verdict labels checked against their records (`results/laminar_e0`, `e1`, `e1b`, `e2`, `e2x`, `T1` and `T8` result files and the seal documents). Coverage: abstract, discussion lines 1 to 91, results lines 1 to 497 read in full; supplement and methods read only where cited. Verdict PASS, with four minor wording findings, all fixed in 323ba28.
- M5 (skeptical closure check of the six changed passages), run at 290335e: ACCEPT, zero majors. Seven checks PASS: the two `results`/`discussion` values against `e2_csd.py`, the probe means recomputed at 30 degrees from the nine `*_probe_geometry.json` files (0.183, 0.261, 0.217), the three V3 PNGs, the five unhashed manifests, and the abstract count 271. Three minors: two fixed in 323ba28 (backmatter sentence order; the 30 degree tilt in the probe sentence); the third, that the five manifests are unmodified since their commit, checked with `git diff --quiet HEAD` (rc 0).

## Gate status

| Gate | Status | Basis |
|---|---|---|
| M1 | PASS | build checks above |
| M2 | PASS | full read at 290335e; four minor wording fixes in 323ba28, not re-reviewed |
| M3 | PASS (checked set) | closure round plus item-1 fix |
| M4 | PASS | closure round plus items 4 to 6 |
| M5 | PASS | closure check at 290335e: ACCEPT, zero majors; two of three minors fixed in 323ba28, not re-reviewed |

No numeric rubric score is issued in this receipt. The criterion item lists C1 to C8 are not enumerated in the repository, so a weighted sum would be invented. Any gate still UNKNOWN caps the score at 89 under the rubric.

## Open items (not fixed in this block)

Owner decisions:
- F7 to F10 and F12: unresolved; owner-only.
- Abstract length: kept at 271 words by owner decision on 2026-12-01. The 250-word target from decision 9415 is not met.
- g_nS construction: resolved. The owner chose option (a). One sentence now states that the saved conductance is a post-hoc reconstruction, at the end of the Methods paragraph that defines `I_{u,r}` (`sections/methods.tex:167`, commit 612676b). The sentence is checked against `scripts/run_e2_stack.py:82-89` and `:108`, `jomission/laminar/caminos_e0.py` (`DELAY_MS = 2.0`), and `docs/receipts/lansa_rate_reduction_inputs_2026-11-29.md` ("Observation (S5)"). The check was my own code read, not an independent review. The `:187` CSD sentence refers to the same saved currents and is covered by that definition.

Source gaps:
- Mazzoni 2015: the origin of the delay of 6 ms and the GABA coefficient 1.65 is unresolved. SOURCE_UNAVAILABLE.
- Methods line about a 1 s window (`methods.tex:197`): source unavailable.
- B1: the generating command for the clean fresh-seed 4 to 6 values is not recorded.
- The `lfs_rule.json` record (R4) was written from `*_motif.json` files that exist only in WIP commit 21b2697, not at HEAD. The values reproduce from the tracked `.npz` arrays (verifier recomputation; observed for peaks).

Unhashed or label items:
- `t8_ref_n4000_s{1,2,3}_T8.log` are in no manifest. They are not cited by the manuscript; one record in `data/rescore_39ddfed/retrace/trace1_b041.json` reads seed-2 log for T_s = 8.0, which the JSON also states.
- `lansa_lfp_Y.json` label: the sha aad7f702 is the embedded `.mat` digest; the JSON's own SHA-256 is 7b93510b. The stale label appears in commit 5992eb7's message and in `docs/laminar_motif/GEOMETRY_R2_SPEC_2026-11-25.md:30` and `docs/laminar_motif/LANSA_SSTPV_PROVENANCE_AUDIT_2026-11-16.md:32`. The manuscript (`methods.tex:263`) is correct. Outside the manuscript.
- Figure caption for Fig S1 does not name its producer. Minor (traceability).
- Scatter caption (`results.tex:181`): the 96/93 count is correct by replay of `scripts/e2_band_scatter.py`. The caption cites no data file. Minor (traceability).
- Token totals for some dispatched agents are not known to this receipt.

## Evidence paths

- Build logs: scratch only, `/home/hamm/.cache/claude-tmp/build_c4/build.log` (290335e) and `/home/hamm/.cache/claude-tmp/build_c5/build.log` (323ba28). Not durable; the counts above are the record.
- Hash checks: repository files named above; rerun with `sha256sum -c` from the repository root.
- Closure reviews: the findings are summarised here; the reviewer outputs are not stored in the repository.

## Next transition

Gates M1 to M5 pass and the closure review has no open major, so this block's commits (290335e, 323ba28 and this receipt) go to origin on `_temp_lansa_pree_c1`. That is a non-default branch, and the change is manuscript text with the stated checks. Open gap: the wording fixes in 323ba28 were not re-reviewed. The owner decides the open items above. Publication and promotion to `main` stay on HOLD.
