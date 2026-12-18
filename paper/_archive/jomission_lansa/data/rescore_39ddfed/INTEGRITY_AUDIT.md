# Integrity audit of the 39ddfed rescore (record; diagnostic, not a new score)

Scope: the evidence-integrity limitations listed for the bounded repair pass. Scored population: 39ddfed.
Pinned re-trace source: a clone of 39ddfed (scratchpad `score_39ddfed`). Run records are read from the
jomission-lansa checkout (not pinned to a commit); each read is recorded with its sha256 and its D6 status.

## 1. Helper scripts that touched verdicts

The trace and adjudication agents wrote 54 helper files into the output folder of the 39ddfed rescore
(not into the repository). Classification by what they do:

| Class | Count | Effect |
|---|---|---|
| Write verdict JSON from a typed table (verdict and source values hard-coded by the agent) | 10 | Verdicts were the agent's typed values; the script reads no source for them. |
| Rewrite an existing trace file after the fact (`fix.py` rewrote `trace2_b011.json`) | 1 | Post-hoc edit of a blind output. |
| Compute values that the agent then used in its verdicts (calc, scan, count) | about 8 (not classified line by line) | Verdicts depend on the agent's reading of those outputs. |
| Read-only scans and checks | remainder | No verdict effect identified. |

Affected batches (any helper that writes or edits verdicts, or computes values for a verdict):
b001, b011, b017, b019, b022, b023, b024, b025, b032, b033, b035, b039, b041, b051, b052, b053, b056 (17 of 62).

Limitation: whether the blind protocol held in these batches cannot be established from the files,
because helpers may have been written after reading other passes' output. Treated as not blind.

## 2. Clean re-trace of the 17 batches

Protocol: two blind passes per batch (haiku, then sonnet, as in the original); one output file per pass;
no helper file in the repository; every run record's sha256 recorded (`retrace/*.json`, `records_read`).
34 traces, 0 nulls.

| Measure | Value |
|---|---|
| Rows compared (17 batches x 2 passes x 40) | 1360 |
| Verdicts changed against the original pass of the same number | 87 (6.4%) |
| Changes: PASS to NA | 36 |
| Changes: PASS to UNKNOWN | 36 |
| Changes: UNKNOWN to PASS | 12 |
| Changes: NA to PASS | 2 |
| Changes: DEFECT to PASS | 1 (N0408, methods.tex:100, a rho value; third adjudicator PASS) |
| DEFECT rows in clean traces | 1 (N1539, pass 1 only; pass 2 PASS, as in the original) |

Control: on the 45 untouched batches, the original pass 1 and pass 2 disagree on 115 of 1800 rows (6.4%).
The clean re-trace changes the same fraction of rows as an independent blind pass does. So the helper
batches are not an outlier in churn, but their original verdicts are not reproducible from the record.
The honest reading: single-trace verdicts in this protocol are about 6% unstable. The reduction (majority
of three, with adjudication of disagreements) absorbs most of that, but not all of it.

Per the owner's instruction, no new total is extrapolated from these changes.

## 3. Pinning and records

- 353 distinct run records were read by the clean re-trace.
- 218 are listed in the D6 manifest (`data/sources_sha256.txt`). The sha256 of each read is in `retrace/*.json`;
  the manifest check itself was not repeated per record in this pass.
- 136 are not in the D6 manifest. These are unhashed records; the text does not say so for each one.
  This is a C4.3 gap (every cited record has a hash, or the text states it is unavailable). Not repaired here.
- The manuscript's own N1539 source, `results/laminar_e2/t1_kd1p41_n4000_s1_T8.json`, is not in the D6
  manifest; its sha256 is 898dbd7b77f7e92915ff4ea90447a73cb0e132607d0c4f1812f030f643ef22f7.

## 4. Correction to REPORT.md (39ddfed)

REPORT.md (commit 1a81a2e) states that 14,251 is the total E count. That is wrong. From the run record:
realized E cells S 5,785, M 3,668, D 2,547 (total E 12,000); all cells including PV and SOM total 14,251
(S 5,785+868+217, M 3,668+344+344, D 2,547+159+319). The N1539 DEFECT is that the caption said
"N = 4000 E cells per unit" for realized counts that differ per unit. The repaired caption states the
per-unit E counts and the all-cell total separately (candidate 47df097).

## 5. Materialized and superseded records

- `m5_review.md`: the fresh M5 review, materialized from `m5_review_result.json` (no text added).
- `retrace/`: clean re-traces. The original helper-touched traces (`trace*_bNNN.json`) are kept as
  superseded records; they are not deleted.
- `repairs/`: one style log per manuscript file (writer output, checked in the review step).
