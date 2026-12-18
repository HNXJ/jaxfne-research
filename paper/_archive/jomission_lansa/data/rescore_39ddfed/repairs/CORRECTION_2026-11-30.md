# Correction to the writer style logs (2026-11-30)

The style logs in this folder are not a reliable record of who edited what. Checked against git on 2026-11-30:

| Log | Entry says | git shows | Status |
|---|---|---|---|
| abstract_style_log.json | "spectral-shift null" is an "uncommitted edit by another agent" | phrase committed in 12842de and 12fc805 (earlier drafts) | Wrong attribution. Not an uncommitted edit. |
| results_style_log.json | "is INCONCLUSIVE" is an "uncommitted edit by another agent" | phrase present in 12842de (earlier draft) and in 47df097 (this repair's M2 sentence); absent from 12fc805 and 2cb020f | Wrong attribution. Not an uncommitted edit. |
| methods_style_log.json | "uncommitted changes are not recorded" at recorded commit 2afef4da | 2afef4da is the T8 launcher commit (SEAL_T8.md) | Not verified here. Treat the note as unknown. |
| backmatter_style_log.json | REJECTED: removal of "commit 341ca43" called a foreign edit | removal committed in 329ac61 (repair pass, first commit) | Wrong: the removal was this repair's own edit. |

Edits in the 2026-11-30 pass that no log records (see `git diff 47df097 <new SHA>` for the exact list):

- discussion.tex: C5 probe-tilt sentence (offset 0.25 reported at 0 and 60 deg); C2/M2 attribution wording at lines 7-9, 18, 22, 25-27, 41-43, 56, 69, 75-78; caption of tab:tests.
- results.tex: M2 attribution (INCONCLUSIVE) and "This attribution is conditional"; seed 7 for excess 4.5; seed 3 band disclosure; mean-n caption at the weights figure; "on average" at line 198; SST/SOM labelling; "at" for band ranges.
- abstract.tex: rewritten (INCONCLUSIVE attribution; seed 3 band from the post hoc re-read; parentheses removed; "exploratory" removed).
- introduction.tex: "could be predicted" restored; "laminar densities"; "three-unit column"; "none closes the gap"; "neither isolates".
- methods.tex: "spectral-shift null"; in-degree wording.
- backmatter.tex: DOI and commit wording; hashes for the five LFS run files (observed 2026-11-30).
- data/code_provenance.tsv: rows C41-C43 (import_lansa_lfp.py, run_t1_axis.sh, e2_motif_figure.py).

The logs stay as written. Use git, not the logs, for the edit history.
