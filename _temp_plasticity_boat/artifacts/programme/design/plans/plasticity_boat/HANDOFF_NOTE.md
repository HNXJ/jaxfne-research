# Two handoff files

- `HANDOFF.md` (2026-11-19, reviewer fixes added 2026-11-20) stays unchanged because `docs/receipts/p12_p11_rulings_2026-11-29.md` and `docs/receipts/claim_marker_audit_2026-11-29.md` cite its line 55.
- `HANDOFF_2026-11-22.md` is newer. It comes unchanged from commit `4664661b` on branch `_temp_pb_stack_transfer_20261201`, with `receipts/seal_checks_2026-11-22.md` and `receipts/gitignored_evidence_manifest.tsv`. It was added here on 2026-12-25.

The newer file drops three things that the older one records:

- The claim that the V0 regression is exact on JaxFNE 0.5.9 is UNVERIFIED as a version claim (`HANDOFF.md`, line 55).
- An independent review was done on 2026-11-20: ACCEPT WITH FIXES, with minor findings F3 to F8 open (line 56).
- The seven reviewed commits were merged into `dev` and `main` before that review (line 56). The newer file still says not to merge before review.

Later than both files:

- Owner rulings of 2026-11-25 on U1, U2 and E6: commit `6807622b`, `docs/subprojects/plasticity-boat/STAT_RULE_SPEC.md`, and the corrected section 3 of `protocol_v0.md`.
- The branch `_temp_plasticity_boat`, named in the start steps of both files, no longer exists on the remote. The work is on `dev`, in this folder.

Both files are historical. For current tasks and decisions use `manifests/todo.json` and `docs/OPEN.md`.
