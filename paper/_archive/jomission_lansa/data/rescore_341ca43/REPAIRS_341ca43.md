# Manuscript repairs after the 341ca43 rescore (new text, not yet rescored)

Base: 341ca43 (scored text). Each change narrows a claim to its verdict or evidence, replaces a placeholder with a
plain statement, or corrects a number or an existence claim to what the repository holds. No result is added and no
verdict is upgraded. The repaired text has no rescore and no fresh M5 review; the next full rescore must run on its SHA.

Every "evidence" entry names what was checked. Items marked OPEN are not closed by a text change.

## Gate M1 (build)

| Item | Change | Evidence |
|---|---|---|
| Float warning | `discussion.tex`: `\begin{table}[h]` → `[ht]` | build log: 0 `LaTeX Warning` (341ca43: 1) |
| Overfull box | `backmatter.tex`: SHA-256 set in `\footnotesize` on its own line, split over two lines with no space between them | build log: 0 overfull |

Build of the repaired text in a scratch copy: 0 errors, 0 `LaTeX Warning`, 0 undefined references or citations, 0 overfull,
5 underfull, 2 infinite-glue "ignored error" (341ca43: 1 warning, 3 underfull, 0 overfull, 2 ignored).
Whether underfull boxes count under M1 is a ruling point, not decided here.

## Gate M2 (no claim above its verdict)

| Location | Before | After | Source checked |
|---|---|---|---|
| abstract.tex:2 | "Laminar densities predict it across areas" | "Laminar densities are reported to predict it across areas \citep{Mulvey2024}" | the claim is the cited source's; the abstract had no citation |
| abstract.tex:2 | "E1 is inconclusive: no seed oscillated at ratio 4." | "... no seed oscillated at ratio 4 on the sealed band, and seed 3 oscillated on a 10--80 Hz band." | results.tex:59 ("seed 3 (excess 4.78) oscillates only on a 10--80 Hz band") |
| abstract.tex:2 | "implicating the circuit's source spectra without excluding ..." | "which we infer implicates ..., conditional on the three-source readout and without excluding ..." | results.tex:401–403 ("we infer ... conditional on the three-source readout") |
| abstract.tex:2 | "on the selection run raised r_proto from 0.38 to 0.72" | "on the unsealed selection run raised ..." | results.tex:481 and the run's sealed status (commit 5992eb7, unsealed) |
| discussion.tex:18 | "The controls show that the reference map is fragile to either construction input:" | "In the exploratory controls, changing ..." | the four controls are exploratory (methods; results.tex:327) |
| discussion.tex:22–23 | "... so the model's deep alpha-beta depends on it." | "...; whether the model's deep alpha-beta depends on it is not established here." | T8 controls change in-degree and rates too (discussion.tex:20–21, results.tex:352–353) |
| discussion.tex:37–39 | "... a primate column that needs such a generator above layer 4 as well. That test needs its own seal and is not run here." | "... a primate column that also has such a generator above layer 4. Whether it is needed is not tested here; that test needs its own seal." | the same paragraph's own statement that the test is not run |
| discussion.tex:80–82 | "at lateral offsets 0 and 0.25 ... probe tilt changed the laminar contrast metric without raising r_proto." | "at lateral offset 0 ... without raising r_proto; at offset 0.25 the contrast metric minus its identical-unit control also rose from 0° to 30°, and r_proto is not reported there." | results.tex:488–494: r_proto at offset 0 lower at 30°; at offset 0.25 only the contrast difference is reported |
| results.tex:246–248 (T1) | "Unit order ranked first and the halves agreed on every seed, so the failure is in band placement, not noise." | "... That check does not test seed-to-seed noise across three seeds, so the cause of the failure is not established; band placement is one hypothesis." | the halves check is within-run (results text; halves.agree in t1_confirm verdict files) |
| results.tex:325 | "(T8, pre-registered, seal S7):" | "(T8, sealed as S7):" | SEAL_T8.md (2026-11-10) names r_ab as primary for the controls too; the controls are exploratory under the version rulings, which the next sentence states |
| results.tex:353–354 | "the reference's frequency split needs a balance ..." | "... is consistent with a balance ..." | the same sentence says the controls do not test the balance |
| results.tex:383 | "the pre-registered primary outcome (Methods)" | "the sealed primary outcome (Methods); the controls are exploratory under the version rulings." | SEAL_T8.md primary outcome r_ab; methods version rulings |

## Gate M5 (six open majors of the fresh review at 341ca43)

| Major | Status | Change or reason |
|---|---|---|
| A1 data access | partly closed | backmatter.tex:2 `[MISSING: ...]` replaced by the verified SHA-256 of `LANSA_processed_cyto.mat` (`docs/laminar_motif/data/lansa_density_X.json`) and a plain statement that the route and terms are not recorded in this repository. `[UNVERIFIED]` replaced by "not verified in this version"; `[MISSING]` for archive and DOI replaced by "not assigned in this version". OPEN: the acquisition route and access terms are an owner decision. |
| A2 gate-3 count arrays | not reproduced | The quoted path (`D:\tmp\_temp_o51_a1 ...`) and the sentence "reproduces all 15 E1 calls" are absent from every section at 341ca43 (grep). No text change. Verified separately: `results/laminar_e1` has 0 `.npy` files; `results/laminar_e1b` has 27. |
| A3 E0 Poisson null and known-answer | qualified, OPEN | results.tex:50: added that the rate-matched Poisson null and seal item 4's known-answer check are not reported in this checkout, so this checkout does not show that the PASS verdict includes them. Verified: no output in `results/laminar_e0` mentions Poisson or a known-answer test. OPEN: the checks must be run or the PASS narrowed. |
| A4 T8 control route | qualified, OPEN | Pre-registered label replaced (see M2 rows above). The route is UNKNOWN in this checkout (methods, results.tex:327) and stays stated. OPEN: the four arms need a recorded route. |
| A5 JaxFNE pin | partly closed, OPEN | methods.tex:42 "Exact-version reproducibility is required for each run" → "is the aim, and the T1 reference level above does not meet it". The T1 version mix is stated at methods.tex:41 (seed 1 on 0.5.9; seeds 2 and 3 on 0.5.8); seed 1 verified in its record (0.5.9); seeds 2 and 3 not re-verified here. OPEN: the JaxFNE source commit for the reference run is recorded as "not recorded" (table) while the text cites 351f6048. |
| A6 dirty-tree count | corrected | methods.tex:48: "Twenty-seven ... (all 15 T8 runs ...)" → "Fourteen run-record JSON files ... carry git_dirty true", listed by name. Verified: `grep -l '"git_dirty": true' results/laminar_e2/*.json` gives 14 (t8_ref ×3, o38s_ref and o38s_nc seed 1, t1_confirm ×3, t1_sst42 ×2, t1_sstd21 ×2, t1_sstd7p5 ×2). |

## Other changes (found in the adjudication, not in the M2 or M5 lists)

| Location | Before | After | Why |
|---|---|---|---|
| results.tex:248 | "no reference run on seeds 4--6 exists in this checkout." | "... at 12 s exists in this checkout. Reference-layout runs at 8 s exist for seeds 4 and 5 (\texttt{o38s\_pc\_ref}); none exists for seed 6." | `o38s_pc_ref_n4000_s4_T8.json` and `_s5_T8.json` have the reference layout, event delivery, 8 s. None for seed 6 or at 12 s. |
| results.tex:50 (E0) | (see M5 A3) | | |

## Left unchanged (out of scope or unverified)

- backmatter.tex author metadata: `[MISSING: acknowledgements / CRediT / competing interests / funding / AI statement]`. The rubric puts author metadata out of scope until stage 13.
- The M5 minor m1 (abstract E1 rule and the 2 Hz edge clause) and m2 (ρ=4 peaks within the edge zone): not in the repair list; open.
- methods.tex:95 "p = 0 is reported as the bound 1/10,001": the blind adjudication (N0305) found no stored bound and no code that computes one. Left as is; listed as a DEFECT in the adjudicated reduction.
- The T1 version mix (seeds 2 and 3 on 0.5.8) is the authors' statement and is not re-verified here.
