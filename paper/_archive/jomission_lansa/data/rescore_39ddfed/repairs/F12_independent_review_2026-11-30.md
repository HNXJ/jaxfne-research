# F1-F2 receipt: independent review of two audit claims (2026-11-30)

Reviewer: independent `reviewer` agent, not the writer of the audit or of this repair. Read-only; its report file
could not be written (write hook), so the report is transcribed here by the dispatcher. Repository at 43157de.

## Verdicts

| id | claim (external review, a hypothesis) | verdict | basis |
|---|---|---|---|
| F1 | "72 downgrades vs 15" in the audit | REPRODUCED as arithmetic; the label "downgrade" is not supported | Checked by the dispatcher: INTEGRITY_AUDIT.md:34-39. PASS to NA 36 + PASS to UNKNOWN 36 = 72 moves away from PASS. UNKNOWN to PASS 12 + NA to PASS 2 + DEFECT to PASS 1 = 15 moves toward PASS. Total 87 of 1360 rows (6.4%). The audit itself says "changed", not "downgraded". |
| F2 | wrong-record substitution in trace2_b011.json | NOT REPRODUCED as a substitution; the audit's post-hoc rewrite concern stands | Reviewer: trace1_b011 vs trace2_b011, 40 rows each, same id order; 6 verdict differences; 0 record swaps. sha256 of root trace2_b011.json differs from retrace/trace2_b011.json. INTEGRITY_AUDIT.md:15 records that fix.py rewrote trace2_b011.json. fix.py is not in this repo. |

## F2 row differences (reviewer)

| id | difference |
|---|---|
| N0408 | verdict DEFECT (trace1) vs PASS (trace2); both cite e1b_result.json gate3 rows. Same record, different reading. |
| N0411-N0415 | trace1 PASS citing E1B_SEAL.md lines; trace2 UNKNOWN with empty source. |
| N0406, N0407 | source differs (e1b_result.json rows vs scripts/e1b_score.py); verdict same; values agree (12, 3). |
| N0420-N0440 | source differs (script constants vs run JSONs or a derived value); verdict same; not checkable here. |

## Open

- Run records (results/laminar_e1b, results/laminar_e2) are not in this checkout; trace2's JSON-source values for N0420-N0440 are not checkable here.
- fix.py is not in the repository; what it edited in trace2_b011.json cannot be shown.
- No separate "72/15" tally file exists; the counts are the sums of the audit's own table.
- Manuscript text contains no "downgrade" or "upgrade" wording (grep of sections/ and tables/: 0 hits), so F1 affects the audit record only.

## Status

F1 and F2 are not resolved as errors in the manuscript. The audit's wording ("downgrade") and its b011 concern need an owner decision and a correction note in the audit record. This receipt does not edit INTEGRITY_AUDIT.md.
