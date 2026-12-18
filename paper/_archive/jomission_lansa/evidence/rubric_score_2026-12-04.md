# LANSA Authoritative Manuscript Rubric Score (2026-12-05, Batch 7)

- **Commit evaluated:** `a7d10c9` (Batch 7, `paper/jomission_lansa/`)
- **Independent non-writer reviewer:** `research` subagent (`31590c20-5b14-4236-8865-a82fdb92612d`)
- **Rubric:** `paper/jomission_lansa/quality_rubric.md`
- **Authoritative manuscript rubric score:** **98.0 / 100** (`0 DEFECT`, `0` gate cap after M1 clean build PASS; `+0.5` vs Batch 6 `97.5 / 100`)
- **Checklist mean (reported separately, not manuscript quality):** **84.96 / 100** (`13339 / 157` rows in `paper/jomission_lansa/CHECKLIST.md`; `S 7` [all owner-held D5/D6], `E 50`, `none 100`)

## Mandatory Gates (M1–M5)

| Gate | Status | Evidence |
|---|---|---|
| M1 | **PASS** | Clean detached worktree build at `a7d10c9` (`/mnt/d/repos/__jomission_clone_2_m1`): `latexmk -pdf` rc 0, 56 pages (`5,119,003` bytes), `main.pdf` SHA-256 `e79e323d20a90965129e9ca34b1bc7691461825ad790b6027b22ae06f5042765`, 0 errors, 0 LaTeX warnings, 0 undefined references/citations, 0 overfull hboxes. |
| M2 | **PASS** | RWS local-vs-spatial & model-scope qualification, `H06 NOT TESTED` + Test 3 S-only equivalence, and Test 5 named flips (`0` `FAIL` verdict changes) preserve sealed verdicts. |
| M3 | **PASS** | `scripts/verify_lansa_m3.py`: `355/355 PASS` (`0 DEFECT`, `0 UNKNOWN`, `paper/jomission_lansa/evidence/m3_trace_2026-12-04.tsv`). |
| M4 | **PASS** | `sources_sha256.txt` 295/295 OK; `o38s_sha256.txt` 353/353 OK; `outside_d6_sha256.txt` 108/108 OK; `761` Class A Zenodo staging verified (`0` Class B). |
| M5 | **PASS** | Fresh independent non-writer review of `a7d10c9` (`31590c20-5b14-4236-8865-a82fdb92612d`) found 0 scientific or quantitative defects. |

## Weighted Rubric Breakdown (C1–C8)

| Criterion | Weight | Score | Delta vs Batch 6 | Notes |
|---|---|---|---|---|
| C1 Numerical accuracy | 25 | 25.0 | 0.0 | `355/355` M3 trace + Batch 7 RWS/EPH-1/Test 5 values verified against JSONs |
| C2 Claim-evidence calibration | 20 | 20.0 | 0.0 | RWS scope caveat, `H06 NOT TESTED`, Test 3 S-only equivalence, Test 5 flips |
| C3 Statistics | 15 | 15.0 | 0.0 | All intervals, multiplicity, and sample-size bounds verified |
| C4 Reproducibility | 15 | 14.0 | 0.0 | `-1.0` for owner-held D5 (`.mat` access terms/DOI), D6 (`git_dirty` & absent T8 records), PNG font-fallback |
| C5 Internal consistency | 10 | 10.0 | +0.5 | `d-074` & `d-145` SST/SOM closure across text, Table S4, and all 6 figures |
| C6 Figures | 5 | 5.0 | 0.0 | `audit_lansa_figure_fonts.py`: `total=15 fail=0` |
| C7 Methods completeness | 5 | 5.0 | 0.0 | `methods.tex:6` and Table S4 terminology note complete |
| C8 Prose | 5 | 4.0 | 0.0 | `backmatter.tex` density & comprehensive stylistic pass deferred to Jarness writing campaign (D8) |
| **Total** | **100** | **98.0** | **+0.5** | No gate cap applied (M1–M5 all PASS) |
