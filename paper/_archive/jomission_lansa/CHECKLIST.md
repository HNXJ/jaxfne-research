# LANSA checklist

Version: 2026-12-04 v3 (Hamm spec and GDSS direction, chat; v3: all S rows in Priority, d-094 edge clause corrected as O21). One row per manuscript item. The main draft is the LaTeX
in `paper/jomission_lansa/` (main.tex, sections/*.tex) on jomission `dev` (git@github.com:hnxj/jomission.git), read
at a7d10c9 (Batch 7: SST/SOM closure d-074/d-145, RWS/EPH-1/H06/Test 5 precision, outside_d6 108, Zenodo 761). M1 evidence (2026-12-05): `latexmk -pdf` from clean at a7d10c9 (detached
worktree), rc 0, 56 pages, main.pdf SHA-256 e79e323d…042765; main.log has 0 errors, 0 LaTeX warnings, 0 undefined references or citations, 0 overfull hboxes. Batch 7 scientific closure (`a7d10c9` / `764831e875e4dfbb59456577150fa250b21c1799`, `98.0 / 100` rubric score) is accepted and frozen as the scientific fidelity baseline for the upcoming D8 writing campaign (paused awaiting qualified reference-calibrated Jarness writing skills). This commit touches only `CHECKLIST.md` and `docs/laminar_motif/LANSA_SCIENTIFIC_CLOSURE_PACKET_2026-12-05.md`, which the LaTeX build does not read.
Rows follow source order; floats sit where their environment appears in the source. Gates M1-M5 (clean build, claim
within verdict, number traces to source, hash or stated unavailability, fresh review) are owned by
[quality_rubric.md](quality_rubric.md) and are not restated here; a row whose only open obligation is a gate says
"rubric Mx".

- **score**: 0 to 100; 100 = no known defect. Every row is capped at 89 until rubric M3 traces its numbers. A row with
  an open S defect (scientific: claim unsupported by cited evidence, missing or wrong statistic, control owed, number
  mismatch, provenance gap, pending null Test k) is capped at 70. A row with only E defects (editorial: hedge,
  length, repetition, cross-reference, font, naming, placeholder text) scores 75-89. A row with no grounded defect
  scores 89. Scores rank open work; they do not imply scientific acceptance, and a valid subject or link is
  structural integrity only.
- **status**: pending (an open request or a defect to fix), done (agent work complete, Hamm not yet read),
  semi-final (locked: takes only suggestions for Hamm), final (Hamm signed off). No row has Hamm's sign-off, so only
  pending and done are used.
- **subject**: under 49 visible characters; figure rows link to the image file relative to
  `paper/jomission_lansa/CHECKLIST.md`.
- **figure and caption** are separate rows: a figure can be frozen while its caption stays open.
- **paragraph**: a blank-line-separated text block of a section file, skipping comments, headings and float-only
  blocks; `\item` blocks of the Methods test-design list count as paragraphs.
- **owner rows**: each defect has one owner row; other rows that carry it say "close when d-0xx closed". Sources of
  defects: owner items O1-O20 (`docs/laminar_motif/LANSA_OWNER_ITEMS_TRIAGE_2026-12-04.md`; O8, O9, O16 applied in
  1d06c5c; O14, Results order, deferred by Hamm and not assigned to a row; O18 concerns a README outside the
  manuscript and is not assigned), null Test 1 (`docs/laminar_motif/SEAL_NULL_POISSON.md`) and Tests 2-5
  (`docs/laminar_motif/SPEC_DRAFT_LANSA_ANALYSIS_NULLS_2026-12-04.md`), and M5 minors m6 and m9
  (`evidence/m5_review_2026-12-03.md`). Every defect below was re-read at its path:line on 2026-12-04; v1 defects that
  could not be grounded were dropped (literature values in disc-3, weight-run launcher, O12 in-degree basis, O18).

## Priority (2 remaining unresolved S rows — both D5 owner-held, score ascending, then row id)

| row | score | S defect (D5 owner-held) |
|---|---|---|
| d-125 | 58 | [D5 owner-held] LANSA density `.mat` absent, access terms unrecorded |
| d-099 | 66 | [D5 owner-held] density `.mat` SHA-256 unverified (with d-125) |

## Accepted Historical Provenance Limitations (5 finalized D6 rows — owner-accepted, disclosures preserved, no redundant reruns)

| row | score | D6 historical provenance limitation (disclosed; score retained without inflation) |
|---|---|---|
| d-121 | 60 | [D6-accepted] T8 control-arm run records absent; delivery unknown |
| d-080 | 66 | [D6-accepted, E] T8 delivery flags site (pointer d-121; also carries M5 m9 split <250 words for D8) |
| d-035 | 68 | [D6-accepted] T8 control-arm records site (pointer d-121) |
| d-124 | 68 | [D6-accepted] T8 records site (pointer d-121) |
| d-154 | 68 | [D6-accepted] T8 records site (pointer d-121) |

| item-id | type | section | subject | score | status |
|---|---|---|---|---|---|
| d-001 | paragraph | abstract | title and author line (affiliations MISSING) | 75 | pending |
| d-002 | paragraph | abstract | abstract (271 words, owner cap 271) | 89 | done |
| d-003 | paragraph | intro | intro-1 laminar LFP; motif as target | 89 | done |
| d-004 | paragraph | intro | intro-2 LANSA regression ("per abstract") | 89 | done |
| d-005 | paragraph | intro | intro-3 PV/SST and gamma; CAMINOS, AdEx | 89 | done |
| d-006 | paragraph | intro | intro-4 currents to LFP; Herrera model | 89 | done |
| d-007 | paragraph | intro | intro-5 approach and summary of findings | 80 | pending |
| d-008 | paragraph | result | result-1 LANSA densities and motif | 89 | done |
| d-009 | paragraph | result | result-2 three-unit column as built | 84 | pending |
| d-010 | figure | result | [fig01](../../results/viz/paper_sst_2026-12-05/t1_kd1p41_n4000_s1_T8_schema.png) data and circuit schema | 78 | pending |
| d-011 | caption | result | fig01 caption | 82 | pending |
| d-012 | paragraph | result | result-3 E0 module check (control owed) | 89 | done |
| d-013 | paragraph | result | result-4 E1 slope; INCONCLUSIVE at rho 4 | 89 | done |
| d-014 | paragraph | result | result-5 E1b arms A and B (post-hoc band) | 89 | done |
| d-015 | table | result | Table 1 E0 and E1 tests | 89 | done |
| d-016 | paragraph | result | result-6 reference: deep ab, weak mid gamma | 89 | done |
| d-017 | paragraph | result | result-7 relative deficit, three accounts | 89 | done |
| d-018 | paragraph | result | result-8 kernel-width sensitivity | 89 | done |
| d-019 | table | result | Table 2 kernel-width sensitivity | 89 | done |
| d-020 | figure | result | [fig02](../../results/viz/paper_w3/sw_n4000_dens_k1_kd1_sst15_s1_T8_block.png) reference column block | 80 | pending |
| d-021 | caption | result | fig02 caption | 82 | pending |
| d-022 | figure | result | [fig03](../../results/viz/paper_sst_2026-12-05/runs/t1_kd1p41_n4000_s1_T8.png) scorer view, T1 axis-1 winner | 84 | pending |
| d-023 | caption | result | fig03 caption | 89 | done |
| d-024 | paragraph | result | result-9 no setting reaches both r >= 0.6 | 80 | pending |
| d-025 | figure | result | [fig04](../../results/viz/paper_sst_2026-12-05/band_scatter.png) band-correlation scatter | 89 | done |
| d-026 | caption | result | fig04 caption | 82 | pending |
| d-027 | paragraph | result | result-10 finite-size ladder | 89 | done |
| d-028 | table | result | Table 3 finite-size ladder | 89 | done |
| d-029 | paragraph | result | result-11 T1 search; fresh-seed FAIL | 89 | done |
| d-030 | table | result | Table 4 T1 selected levels | 89 | done |
| d-031 | paragraph | result | result-12 middle-unit weight trade-off | 89 | done |
| d-032 | table | result | Table 5 per-unit weight scaling | 89 | done |
| d-033 | figure | result | [fig05a](../../results/viz/paper_sst_2026-12-05/runs/e2x_weeM1p68_wesS0p5_wesM0p5_kd1p41_n4000_s1_T8.png) [fig05b](../../results/viz/paper_sst_2026-12-05/runs/e2x_weeM1p68_wesS0p5_wpeM1p25_kd1p41_n4000_s1_T8.png) weight trade-off | 78 | pending |
| d-034 | caption | result | fig05 caption (~300 words) | 76 | pending |
| d-035 | paragraph | result | result-13 T8 design; delivery unknown | 68 | done |
| d-036 | paragraph | result | result-14 T8 band-correlation shifts | 82 | pending |
| d-037 | paragraph | result | result-15 T8 paired label rule | 82 | pending |
| d-038 | paragraph | result | result-16 T8 other outcomes, t-intervals | 89 | done |
| d-039 | paragraph | result | result-17 T8 unit rates; confounds | 82 | pending |
| d-040 | figure | result | [fig06](../../results/viz/paper_sst_2026-12-05/V3_t8_atlas.png) T8 density and SST/PV atlas | 78 | pending |
| d-041 | caption | result | fig06 caption | 89 | done |
| d-042 | table | result | Table 6 T8 seed means and labels | 89 | done |
| d-043 | paragraph | result | result-18 T8B regeneration, one host | 89 | done |
| d-044 | paragraph | result | result-19 T8B quantities defined | 82 | pending |
| d-045 | paragraph | result | result-20 T8B gain null, phi, coherence | 89 | done |
| d-046 | paragraph | result | result-21 T8B inference: source amplitude | 82 | pending |
| d-047 | paragraph | result | result-22 what the readout can identify | 85 | pending |
| d-048 | paragraph | result | result-23 readout capacity, cross terms | 89 | done |
| d-049 | paragraph | result | result-24 mid-depth optimum vs circuit | 89 | done |
| d-050 | table | result | Table 7 circuit vs readout optimum | 89 | done |
| d-051 | paragraph | result | result-25 leave-one-area-out readout | 80 | pending |
| d-052 | table | result | Table 8 leave-one-area-out | 89 | done |
| d-053 | paragraph | result | result-26 depth placement 0.72, unsealed | 89 | done |
| d-054 | paragraph | result | result-27 spectral-shift null, p 0.19/0.44 | 89 | done |
| d-055 | paragraph | result | result-28 probe tilt and offset; CSD check | 76 | pending |
| d-056 | figure | result | [fig07](../../results/viz/paper_w5/probe_summary.png) probe geometry summary | 89 | done |
| d-057 | caption | result | fig07 caption | 89 | done |
| d-058 | figure | result | [fig08](../../results/viz/paper_w4/sw_n4000_dens_k1_kd1_sst15_s1_T8_csd.png) forward potential and CSD | 89 | done |
| d-059 | caption | result | fig08 caption | 89 | done |
| d-060 | paragraph | discussion | disc-1 negative result restated | 80 | pending |
| d-061 | paragraph | discussion | disc-2 scope; T8 and T8B controls | 89 | done |
| d-062 | paragraph | discussion | disc-3 marker data (Brigande, Glatigny) | 89 | done |
| d-063 | paragraph | discussion | disc-4 module rhythms; M-unit hypothesis | 89 | done |
| d-064 | paragraph | discussion | disc-5 dynamical hypothesis (untested) | 76 | pending |
| d-065 | paragraph | discussion | disc-6 analytic loop results restated | 75 | pending |
| d-066 | paragraph | discussion | disc-7 predictions | 82 | pending |
| d-067 | paragraph | discussion | disc-8 analytic tests | 78 | pending |
| d-068 | table | discussion | Table 9 candidate perturbations (none run) | 89 | done |
| d-069 | paragraph | discussion | disc-9 model limits; EPH-1 null | 89 | done |
| d-070 | paragraph | discussion | disc-10 next step: rate reduction | 82 | pending |
| d-071 | paragraph | discussion | disc-11 "scientific distinction" | 78 | pending |
| d-072 | paragraph | discussion | disc-12 readout limits | 89 | done |
| d-073 | paragraph | discussion | disc-13 limits: stationarity, markers | 89 | done |
| d-074 | paragraph | method | method-1 model overview; SST vs SOM | 89 | done |
| d-075 | paragraph | method | method-2 within-unit connectivity, drive | 84 | pending |
| d-076 | paragraph | method | method-3 between-unit coupling | 89 | done |
| d-077 | paragraph | method | method-4 layout modifiers, dens and kd rules | 89 | done |
| d-078 | paragraph | method | method-5 software versions | 89 | done |
| d-079 | paragraph | method | method-6 version rulings; delivery | 89 | done |
| d-080 | paragraph | method | method-7 device, jax, dirty-tree runs | 66 | pending |
| d-081 | paragraph | method | method-8 event-driven delivery check | 89 | done |
| d-082 | paragraph | method | method-9 linear-response framework | 80 | pending |
| d-083 | paragraph | method | method-10 rate reduction, conductance sums | 89 | done |
| d-084 | paragraph | method | method-11 characteristic equation | 89 | done |
| d-085 | paragraph | method | method-12 stability bounds | 89 | done |
| d-086 | paragraph | method | method-13 two-population E-PV loop | 89 | done |
| d-087 | paragraph | method | method-14 triangle term, net SST action | 89 | done |
| d-088 | paragraph | method | method-15 realised triangle-term sign | 89 | done |
| d-089 | paragraph | method | method-16 synaptic lags, threshold freq. | 80 | pending |
| d-090 | paragraph | method | method-17 linear onset of the E-PV loop | 89 | done |
| d-091 | paragraph | method | method-18 density in the loop products | 89 | done |
| d-092 | paragraph | method | method-19 readout under independent units | 84 | pending |
| d-093 | paragraph | method | method-20 E0 design; synthetic controls | 89 | done |
| d-094 | paragraph | method | method-21 E1 design and criteria | 89 | done |
| d-095 | paragraph | method | method-22 E1b design (post-hoc band) | 89 | done |
| d-155 | paragraph | method | method-22b E1b runs, arms, p and intervals | 89 | done |
| d-156 | paragraph | method | method-22c E1b gates; count provenance | 89 | done |
| d-096 | paragraph | method | method-23 currents to LFP; RWS origin | 89 | done |
| d-097 | paragraph | method | method-24 RWS proxy and probe kernel | 89 | done |
| d-098 | paragraph | method | method-25 current-based CSD | 89 | done |
| d-099 | paragraph | method | method-26 spectra; LANSA LFP hash | 66 | pending |
| d-100 | paragraph | method | method-27 scorer implementation | 89 | done |
| d-101 | paragraph | method | method-28 scorer metrics and controls | 80 | pending |
| d-102 | paragraph | method | method-29 six-part pass rule | 89 | done |
| d-103 | paragraph | method | method-30 readout ceilings | 89 | done |
| d-104 | table | method | Table 10 readout ceilings (no label) | 82 | pending |
| d-105 | paragraph | method | method-31 readout capacity geometry | 89 | done |
| d-106 | paragraph | method | method-32 circuit block of the joint file | 89 | done |
| d-107 | paragraph | method | method-33 covariance parameterization | 89 | done |
| d-108 | paragraph | method | method-34 capacity objectives, optimizer | 89 | done |
| d-109 | paragraph | method | method-35 capacity checks | 89 | done |
| d-110 | paragraph | method | method-36 distributed 41-source model | 89 | done |
| d-111 | paragraph | method | method-37 cross-area generalization | 89 | done |
| d-112 | paragraph | method | method-38 finite-size ladder L-FS | 89 | done |
| d-113 | paragraph | method | method-39 T1 design | 89 | done |
| d-114 | table | method | T1 axes and levels (no caption) | 82 | pending |
| d-115 | paragraph | method | method-40 T1 test; 0.95 target unreachable | 89 | done |
| d-116 | paragraph | method | method-41 T2 E/I (sealed, not run) | 89 | done |
| d-117 | paragraph | method | method-42 T3 PV/SST ratio (sealed, not run) | 89 | done |
| d-118 | paragraph | method | method-43 T4 silencing (sealed, not run) | 89 | done |
| d-119 | paragraph | method | method-44 T5 VIP (deferred) | 89 | done |
| d-120 | paragraph | method | method-45 T6 probe geometry | 89 | done |
| d-121 | paragraph | method | method-46 T8 design; arm records absent | 60 | done |
| d-122 | paragraph | method | method-47 T8B design | 89 | done |
| d-157 | paragraph | method | method-47b EPH-1 ephaptic coupling (S10, D25) | 89 | done |
| d-123 | paragraph | method | method-48 weight runs; depth placement | 89 | done |
| d-124 | paragraph | method | method-49 record identifiers | 68 | done |
| d-125 | paragraph | data | data-1 LANSA source; hash unverified | 58 | pending |
| d-126 | paragraph | data | data-2 derived data hashes, D6 and outside | 82 | pending |
| d-127 | paragraph | data | data-3 D6 checks; remote LFS verified | 89 | done |
| d-128 | paragraph | data | data-4 E1b arrays and LFS objects | 89 | done |
| d-129 | paragraph | code | code-1 clean rerun and control outputs | 89 | done |
| d-130 | paragraph | code | code-2 repository, JaxFNE; figures not regen. | 89 | done |
| d-131 | paragraph | data | LANSA files + derived data (no archive) | 75 | pending |
| d-132 | paragraph | code | jomission code (no archive or DOI) | 75 | pending |
| d-133 | paragraph | repo | hnxj/jomission main 6aab7f4, 11 behind dev | 75 | pending |
| d-134 | paragraph | appendix | acknowledgements [MISSING] | 75 | pending |
| d-135 | paragraph | appendix | author contributions, CRediT [MISSING] | 75 | pending |
| d-136 | paragraph | appendix | competing interests [MISSING] | 75 | pending |
| d-137 | paragraph | appendix | funding [MISSING] | 75 | pending |
| d-138 | paragraph | appendix | AI-use statement [MISSING] | 75 | pending |
| d-139 | bibliography | references | reference list (42 entries, 28 cited) | 80 | pending |
| d-140 | figure | supplement | [figS1](../../results/viz/paper_w3/sw_n4000_dens_k1_kd1_sst15_s1_T8_V0_architecture.png) [map](../../results/viz/s1/sw_n4000_dens_k1_kd1_sst15_s1_T8_refmap.png) reference architecture | 89 | done |
| d-141 | caption | supplement | figS1 caption | 86 | pending |
| d-142 | table | supplement | Table S1 modules (tag-only caption) | 82 | pending |
| d-143 | table | supplement | Table S2 edges per rule (Q header) | 89 | done |
| d-144 | table | supplement | Table S3 run record (tag-only caption) | 82 | pending |
| d-145 | table | supplement | Table S4 parameters (10 SOM rows) | 89 | done |
| d-146 | figure | supplement | [figS2](../../results/viz/paper_w6/seed_diff.png) seed agreement, ladder | 89 | done |
| d-147 | caption | supplement | figS2 caption | 89 | done |
| d-148 | figure | supplement | [figS3](../../results/viz/ladder/lfs_n1000_s1_T8_laddermap.png) ladder maps, 9 runs | 89 | done |
| d-149 | caption | supplement | figS3 caption | 82 | pending |
| d-150 | figure | supplement | [figS4a](../../results/viz/t1/V3_kd_n4000_atlas.png) [b](../../results/viz/t1/V3_sst_n4000_atlas.png) [c](../../results/viz/t1/V3_sstd_n4000_atlas.png) T1 maps per level | 78 | pending |
| d-151 | caption | supplement | figS4 caption | 89 | done |
| d-152 | table | supplement | Table S5 sealed tests not run | 89 | done |
| d-153 | table | supplement | Table S6 T8 paired effects, t-intervals | 89 | done |
| d-154 | table | supplement | Table S7 records cited (C, S, D, R, N) | 68 | done |

## Row ledger

Paths are relative to `paper/jomission_lansa/` unless they begin `docs/` or `results/`. "[—]" = no grounded defect;
its remaining obligation is the rubric gate named.

- d-001 [E] close when: main.tex:37 has author names, affiliations, ORCID and corresponding author, and `\date` is the build date · evidence: main.tex:37-38 · disposition: Hamm decides (author list; not an O-id)
- d-002 [—] close when: rubric M3 trace · evidence: sections/abstract.tex:2; O7 ruled by Hamm 2026-12-04 (INCONCLUSIVE retained as the formal verdict; sentence "Source attribution remains inconclusive; coherence is not excluded." in Hamm's wording); length 271 by the stripped-LaTeX count, at the owner's 271-word cap; Test 1 part closed with d-016 · disposition: rubric M3
- d-003 [—] close when: rubric M3 trace covers sections/introduction.tex:3-13 · evidence: sections/introduction.tex:3-13 · disposition: rubric M3
- d-004 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-005 [—] close when: rubric M3 trace covers sections/introduction.tex:21-28 · evidence: sections/introduction.tex:21-28 · disposition: rubric M3
- d-006 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-007 [E] close when: the findings summary carries no number that Results states (0.72, 0.38) · evidence: sections/introduction.tex:105-106 · disposition: fix
- d-008 [—] close when: rubric M3 trace covers sections/results.tex:8-14 · evidence: sections/results.tex:8-14 · disposition: rubric M3
- d-009 [E] close when: "stated in Methods" removed · evidence: sections/results.tex:18 · disposition: fix
- d-010 [E] close when: smallest rendered font in panel E measured ≥ 6 pt at print width and SOM labels read SST (d-074) · evidence: evidence/m5_review_2026-12-03.md m6; sections/methods.tex:6 · disposition: verify
- d-011 [E] close when: caption has no Fig. 3 reference and no methods sentence · evidence: sections/results.tex:35 · disposition: fix
- d-012 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-013 [—] close when: rubric M3 trace · evidence: sections/results.tex:56 (10-80 Hz values in D22, counts hashed, outside the repository); O7 ruled by Hamm 2026-12-04 (INCONCLUSIVE retained, verdict unchanged). The arrays (16 files, 27 MB) stay untracked: SHA-256 in tracked docs/laminar_motif/open51_a1/output_files.sha256 (16/16 OK), D22 rerun text-equal, receipt docs/receipts/e1_counts_reread_2026-12-04.md. Deviation from the literal close condition ("tracked count array"): hash tracked, array not; the condition's checkability purpose is met · disposition: rubric M3
- d-014 [—] close when: rubric M3 trace · evidence: sections/results.tex:59-64 (Clopper-Pearson bound, t-interval assumptions and pooled rho domains moved to the E1b Methods item, methods.tex:153; Results keeps p_MC and "uncorrected for multiplicity"); O7 ruling applied (INCONCLUSIVE retained, no wording change) · disposition: rubric M3
- d-015 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-016 [—] close when: rubric M3 trace · evidence: sections/results.tex:97-98 (0.655-0.662 inference cut), :104-111 (reference null baseline z, p, Holm; Hamm 2026-12-04: Sites A-F, final inference cut, "null baseline" not "floor"); methods.tex:239 (procedure, limits, z vs between-seed spread); supplement.tex:183 D26; docs/laminar_motif/LANSA_TEST1_WORDING_DRAFT_2026-12-04.md · disposition: rubric M3
- d-017 [—] close when: rubric M3 trace · evidence: sections/results.tex:122 (21-run mid-depth gamma below the null baseline; rhythm-tail inference removed here and at discussion.tex:32, Hamm 2026-12-04) · disposition: rubric M3
- d-018 [—] close when: rubric M3 trace · evidence: sections/results.tex:133-134 (pass rule requires both r_ab and r_gm ≥ 0.6, as methods.tex:229; r_gm ≥ 0.6 in 0 of 12 at σ 0.15, Table sigma); the S7 primary-outcome clause, which governs T8 control comparisons only (SEAL_T8.md:38-39), removed; triage O1 applied 2026-12-04 · disposition: rubric M3
- d-019 [—] close when: rubric M3 trace of all cells against data/readout_sensitivity_clean_01891ac.json · evidence: sections/results.tex:127-144 · disposition: rubric M3
- d-020 [E] close when: smallest rendered font measured ≥ 6 pt at print width · evidence: evidence/m5_review_2026-12-03.md m6 · disposition: verify
- d-021 [E] close when: caption has no Fig. 3 reference · evidence: sections/results.tex:152-153 · disposition: fix
- d-022 [E] close when: d-074 closed (SOM relabelled at the generator) · evidence: sections/methods.tex:6 · disposition: fix
- d-023 [—] close when: rubric M3 trace · evidence: sections/results.tex:160-161 · disposition: rubric M3
- d-024 [E] close when: 0.83-0.86 and 0.32-0.47 stated once in Results · evidence: sections/results.tex:169-171 (O2 site fixed 2026-12-04: seeds 4--6 at 8 s) · disposition: fix
- d-025 [—] close when: rubric M3 trace against results/viz/paper_w7/band_scatter.json · evidence: results/viz/paper_w7/band_scatter.png · disposition: rubric M3
- d-026 [E] close when: dirty-tree history and file paths moved out of the caption · evidence: sections/results.tex:179-183 · disposition: fix
- d-027 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-028 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-029 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-030 [—] close when: rubric M3 trace · evidence: sections/results.tex:236-252 · disposition: rubric M3
- d-031 [—] close when: rubric M3 trace · evidence: sections/results.tex:270 (weight runs against the null baseline: r_ab above 3 of 3; r_gm above 1, below 2) · disposition: rubric M3
- d-032 [—] close when: rubric M3 trace against results/laminar_e2/e2x_*_verdict.json · evidence: sections/results.tex:265-290 · disposition: rubric M3
- d-033 [E] close when: panel D font measured ≥ 6 pt and d-074 closed · evidence: evidence/m5_review_2026-12-03.md m6 · disposition: verify
- d-034 [E] close when: caption ≤ 150 words with provenance moved to Methods or Table S7 · evidence: sections/results.tex:297 · disposition: fix
- d-035 [D6-accepted] finalized owner-accepted historical provenance limitation (2026-12-05; pointer d-121); disclosures preserved, no redundant reruns; score retained to preserve provenance limitation record · evidence: sections/results.tex:307 · disposition: accepted (D6)
- d-036 [E] close when: one hedge at most · evidence: sections/results.tex:309-318 · disposition: fix
- d-037 [E] close when: rule definition only in Methods; "set out in Methods" removed · evidence: sections/results.tex:320-322 · disposition: fix
- d-038 [—] close when: rubric M3 trace · evidence: sections/results.tex:336, :382-401 (T8 vs T8B values labelled; D9 macOS bitwise reruns cite JaxFNE 0.5.9 commit 351f6048 event delivery, jomission 2afef4da dirty tree vs earlier 0.5.9 side install and 0.5.8; T8B solo-vs-load bitwise rerun cites Linux host, jomission b41b1d1 clean, JaxFNE 0.5.9 side install from 351f6048, jaxfne_git_sha null); triage O15 applied 2026-12-04 · disposition: rubric M3
- d-039 [E] close when: the untested "balance between units" sentence cut or stated as a test · evidence: sections/results.tex:334-335 · disposition: fix
- d-040 [E] close when: font measured ≥ 6 pt and d-074 closed · evidence: evidence/m5_review_2026-12-03.md m6 · disposition: verify
- d-041 [—] close when: rubric M3 trace · evidence: sections/results.tex:340-344 · disposition: rubric M3
- d-042 [—] close when: rubric M3 trace · evidence: sections/results.tex:361-378 (Table 6; O6 pointer closed with d-043, 2026-12-04) · disposition: rubric M3
- d-043 [—] close when: rubric M3 trace · evidence: sections/results.tex:387-391 ("All eight band-correlation arm-outcome differences of Table 6 (r_ab and r_gm across the four control arms; the eight r_proto and mid-depth gamma cells are not part of the T8B consistency check in D23)"); verified against results/laminar_e2/t8b_summary.json checks.consistency.cells (8 cells, 4 arms x {r_ab, r_gm}); d-038 closed; triage O6 applied 2026-12-04 · disposition: rubric M3
- d-044 [E] close when: definitions in Methods only; "(Methods)" removed · evidence: sections/results.tex:380-385 · disposition: fix
- d-045 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-046 [E] close when: the inference appears once (here or disc-2) · evidence: sections/results.tex:398-401; sections/discussion.tex:23 · disposition: fix
- d-047 [E] close when: "above" removed · evidence: sections/results.tex:405 · disposition: fix
- d-048 [—] close when: rubric M3 trace · evidence: sections/results.tex:419-428 (0.853 named maximum r, cross terms allowed = readout_capacity.json sigma.0.15.maxr_full.r 0.8531; the separate 0.853 mid-depth maximum = ceiling_mid.mid 0.8528; 0.845 named constrained optimum, D5), Table circuitopt header, caption; methods.tex:274 and the capacity table name their own columns; triage O4 applied 2026-12-04 · disposition: rubric M3
- d-049 [—] close when: rubric M3 trace · evidence: sections/results.tex:423-431, :467, :474, :492-494 (band-mean profile correlation standardized to r_gamma across Results, Tables 7-8, and Methods; r_gamma = r_gm for one covariance); O13 closed with d-109, O5 applied 2026-12-04 · disposition: rubric M3
- d-050 [—] close when: rubric M3 trace · evidence: sections/results.tex:441-451 (column "constrained optimum", O4 naming via d-048, closed); optimum column = data/readout_joint_clean_01891ac.json joint.0.15.map_mid_full share 0.4632/0.4868/0.05, coh S-M +1, S-D -1, M-D -1 (D5) · disposition: rubric M3
- d-051 [E] close when: "0.62 +- 0.09 ... 7 of 11" stated once (result-23 or here) · evidence: sections/results.tex:463, :412 · disposition: fix
- d-052 [—] close when: rubric M3 trace against data/readout_capacity_loao.json · evidence: sections/results.tex:470-485 · disposition: rubric M3
- d-053 [—] close when: rubric M3 trace · evidence: sections/results.tex:498 ("reruns the same search" removed), :500 (null's observed value named as the incoherent-spectra search, 0.725 from 70 of 1,330 at the selected depths, vs 0.720 from 59 on the selection run; p ≈ 0.19 stated against 0.725); methods.tex:408 (search named: selection run's placement search and selection on its incoherent spectra); values = results/laminar_e2/depth_placement.json shift_null.diag_real [0.7249, (-0.25,-0.05,0.20)], 70; 8 of 20 draws with a passing placement, 3 > 0.725; triage O10 applied 2026-12-04 · disposition: rubric M3
- d-054 [—] close when: rubric M3 trace · evidence: sections/results.tex:500 (circular-shift procedure, p, SE and conditional formulas moved to methods.tex:408; Results keeps values 0.19, 0.08, 4/9); d-053 closed · disposition: rubric M3
- d-055 [E] close when: ≤ 300 words and the untested "would test" sentence cut · evidence: sections/results.tex:497-503 (570 words), :502 · disposition: fix
- d-056 [—] close when: rubric M3 trace · evidence: results/viz/paper_w5/probe_summary.png · disposition: rubric M3
- d-057 [—] close when: rubric M3 trace · evidence: sections/results.tex:509-510 · disposition: rubric M3
- d-058 [—] close when: rubric M3 trace · evidence: results/viz/paper_w4/sw_n4000_dens_k1_kd1_sst15_s1_T8_csd.png · disposition: rubric M3
- d-059 [—] close when: rubric M3 trace · evidence: sections/results.tex:517-524 · disposition: rubric M3
- d-060 [E] close when: Results values (0.243-0.339, 0.354-0.466, 0.83-0.86) not restated · evidence: sections/discussion.tex:3-11 (O2 site :7 accurate as written) · disposition: fix
- d-061 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-062 [—] close when: 4.0%, 42-70%, 62-88%, 24.5% and 5.3% each matched to a Brigande2026 page · evidence: sections/discussion.tex:28 · disposition: verify
- d-063 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-064 [E] close when: hypothesis paragraph cut or tied to a named test; "See Methods" removed · evidence: sections/discussion.tex:46 · disposition: fix
- d-065 [E] close when: derivation results only in Methods; no Methods number restated (0.25, 0.08, 1.005, 0.65, 0.66) · evidence: sections/discussion.tex:48-49 · disposition: fix
- d-066 [E] close when: ≤ one hedge · evidence: sections/discussion.tex:51 · disposition: fix
- d-067 [E] close when: analytic tests in Methods or Table 9 only; "follows from Methods" removed · evidence: sections/discussion.tex:53 · disposition: fix
- d-068 [—] close when: rubric M3 trace · evidence: sections/discussion.tex:54-70 · disposition: rubric M3
- d-069 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-070 [E] close when: "in Results" removed · evidence: sections/discussion.tex:74 · disposition: fix
- d-071 [E] close when: first sentence states a checkable claim; "See Methods" removed · evidence: sections/discussion.tex:76 · disposition: fix
- d-072 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-073 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-074 [—] close when: rubric M3 trace (Batch 7 closed 2026-12-05: 6 figures regenerated with SST labels into results/viz/paper_sst_2026-12-05/, details_md_to_tex.py relabels SOM->SST in Parameters, methods.tex:6 updated; edge-key x_*_e_som preserved verbatim) · evidence: sections/methods.tex:6; scripts/regen_lansa_sst_figures.py; triage O11 · disposition: rubric M3
- d-075 [E] close when: "below" and "as set out below" removed · evidence: sections/methods.tex:11-13 · disposition: fix
- d-076 [—] close when: rubric M3 trace · evidence: sections/methods.tex:18-20 · disposition: rubric M3
- d-077 [—] close when: rubric M3 trace · evidence: sections/methods.tex:22-39 · disposition: rubric M3
- d-078 [—] close when: rubric M3 trace · evidence: sections/methods.tex:41 (31 EPH-1 records 0.5.10; t1_kd1, t1_sst15, t1_sstd15 verdict-only, version unknown; T8 controls already at :43), :43 (weight runs 0.5.9, event; paper/jomission_lansa/data/weight_runs/*_T8.json 3 of 3); O3 applied 2026-12-04 · disposition: rubric M3
- d-079 [—] close when: rubric M3 trace · evidence: sections/methods.tex:43 · disposition: rubric M3
- d-080 [D6-accepted, E] provenance limitation finalized as owner-accepted (2026-12-05; pointer d-121; disclosures preserved, no redundant reruns; score retained); remains pending only for editorial split below 250 words (`M5 m9`) under D8 · evidence: sections/methods.tex:45-55; M5 m9 · disposition: fix (E under D8)
- d-081 [—] close when: rubric M3 trace · evidence: sections/methods.tex:57-64 (JaxFNE 351f6048 jaxfne/emitters_adex.py, jaxfne/_runtime_config.py, jaxfne/_model_simulate.py read directly; edge_delivery and _refuse_event_delivery cited; v0.5.9 tag e0160dfc verified absent; 351f6048 on origin/dev, origin/main, v0.5.10) · disposition: rubric M3
- d-082 [E] close when: framework moved to Discussion or cut, since no result uses it · evidence: sections/methods.tex:68 · disposition: fix
- d-083 [—] close when: rubric M3 trace · evidence: sections/methods.tex:83 (Tables S2 and S4 peak conductance step PORT_SPEC weight in nS distinguished from Q_XY in nS·ms; d-143 closed 2026-12-04) · disposition: rubric M3
- d-084 [—] close when: rubric M3 trace (derivation re-checked) · evidence: sections/methods.tex:86-96 · disposition: rubric M3
- d-085 [—] close when: rubric M3 trace · evidence: sections/methods.tex:98-103 · disposition: rubric M3
- d-086 [—] close when: rubric M3 trace · evidence: sections/methods.tex:105 · disposition: rubric M3
- d-087 [—] close when: rubric M3 trace · evidence: sections/methods.tex:107-112 · disposition: rubric M3
- d-088 [—] close when: rubric M3 trace against the five edge tables named · evidence: sections/methods.tex:114 · disposition: rubric M3
- d-089 [E] close when: ≤ 300 words · evidence: sections/methods.tex:116-121 (415 words) · disposition: fix
- d-090 [—] close when: rubric M3 trace against data/analytic_onsets.txt · evidence: sections/methods.tex:123 · disposition: rubric M3
- d-091 [—] close when: rubric M3 trace · evidence: sections/methods.tex:125-129 · disposition: rubric M3
- d-092 [E] close when: "The Results report" removed · evidence: sections/methods.tex:131 · disposition: fix
- d-093 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-094 [—] close when: rubric M3 trace · evidence: sections/methods.tex:142 ("so the verdict stands" replaced by the recomputation: under the excess-only reading seed 3 at rho 4 oscillates, seeds 1 and 2 do not, criterion 3 undefined, INCONCLUSIVE under either reading); scripts/e1_excess_only_verdict.py on the 15 tracked records with jomission/laminar/e1_verdict.py: sealed reading c1 PASS (4,4,4), c2 PASS, c3 UNDEFINED, c4 PASS, INCONCLUSIVE (= e1_result.json); excess-only flips one run (rho 4 seed 3, excess 4.78), c1 (4,4,5), c3 UNDEFINED, INCONCLUSIVE; O7 ruling applied (INCONCLUSIVE retained) · disposition: rubric M3
- d-095 [—] close when: rubric M3 trace · evidence: sections/methods.tex:149-150 (176 words; the 535-word E1b paragraph split into d-095, d-155, d-156, each ≤ 300 words); gate-3 provenance now in d-156. Neither literal branch of the v3 condition (tracked, or stated not re-checkable): hashes tracked, re-check reproduced, arrays untracked (27 MB), stated in the text as checkable, not recoverable · disposition: rubric M3
- d-096 [—] close when: rubric M3 trace · evidence: sections/methods.tex:175 (Mazzoni2015 Results, "New class of LFP proxies", Eq. 4, Table 1: tau_AMPA = 6 ms, tau_GABA = 0 ms, alpha = 1.65 verified from PLOS XML 10.1371/journal.pcbi.1004584); sections/discussion.tex:78 · disposition: rubric M3
- d-097 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-098 [—] close when: rubric M3 trace · evidence: sections/methods.tex:191-199 · disposition: rubric M3
- d-099 [S] close when: `spectrolaminar_data.mat` obtained and its SHA-256 equals aad7f702…a0a9ebef, with access terms recorded · evidence: sections/methods.tex:201 · disposition: verify
- d-100 [—] close when: rubric M3 trace · evidence: sections/methods.tex:206 · disposition: rubric M3
- d-101 [E] close when: ≤ 300 words · evidence: sections/methods.tex:208-224 (477 words) · disposition: fix
- d-102 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-103 [—] close when: rubric M3 trace · evidence: sections/methods.tex:241 · disposition: rubric M3
- d-104 [E] close when: table has a label and a caption naming results/laminar_e2/readout_ceiling.json · evidence: sections/methods.tex:243-258 · disposition: fix
- d-105 [—] close when: rubric M3 trace · evidence: sections/methods.tex:292-323 (r_gamma = r(P, y) defined; O5 pointer closed with d-049, 2026-12-04) · disposition: rubric M3
- d-106 [—] close when: rubric M3 trace · evidence: sections/methods.tex:269 · disposition: rubric M3
- d-107 [—] close when: rubric M3 trace · evidence: sections/methods.tex:271-276 · disposition: rubric M3
- d-108 [—] close when: rubric M3 trace · evidence: sections/methods.tex:278-281 · disposition: rubric M3
- d-109 [—] close when: rubric M3 trace · evidence: sections/methods.tex:318 (0.852 named as the rank-one grid maximum of mid = data/readout_joint_check.json sigma.0.15.rank_one_mid_max 0.8522, against 0.853 from 48-start Nelder-Mead = data/readout_capacity.json sigma.0.15.ceiling_mid.mid 0.8528, STARTS 48 in scripts/e2_readout_capacity.py:48); results.tex:425 (0.853 named as the multistart Nelder-Mead search); triage O13 applied 2026-12-04 · disposition: rubric M3
- d-110 [—] close when: rubric M3 trace · evidence: sections/methods.tex:296-297 · disposition: rubric M3
- d-111 [—] close when: rubric M3 trace · evidence: sections/methods.tex:299-304 · disposition: rubric M3
- d-112 [—] close when: rubric M3 trace · evidence: sections/methods.tex:308-312 · disposition: rubric M3
- d-113 [—] close when: rubric M3 trace · evidence: sections/methods.tex:318-322 · disposition: rubric M3
- d-114 [E] close when: table numbered with a caption · evidence: sections/methods.tex:324-334 · disposition: fix
- d-115 [—] close when: rubric M3 trace · evidence: sections/methods.tex:336-337 · disposition: rubric M3
- d-116 [—] close when: rubric M3 trace · evidence: sections/methods.tex:339-340 · disposition: rubric M3
- d-117 [—] close when: rubric M3 trace · evidence: sections/methods.tex:342-343 · disposition: rubric M3
- d-118 [—] close when: rubric M3 trace · evidence: sections/methods.tex:345-349 · disposition: rubric M3
- d-119 [—] close when: rubric M3 trace · evidence: sections/methods.tex:351 · disposition: rubric M3
- d-120 [—] close when: rubric M3 trace · evidence: sections/methods.tex:353-356 · disposition: rubric M3
- d-121 [D6-accepted] finalized owner-accepted historical provenance limitation (2026-12-05); disclosures preserved, no redundant reruns; score retained to preserve provenance limitation record · evidence: sections/methods.tex:360-370 ("no run record for them") · disposition: accepted (D6)
- d-122 [—] close when: rubric M3 trace · evidence: sections/methods.tex:372 · disposition: rubric M3
- d-123 [—] close when: rubric M3 trace · evidence: sections/methods.tex:403-408 (O10 site: "same search" removed, selection run named, null formulas; d-053 closed 2026-12-04) · disposition: rubric M3
- d-124 [D6-accepted] finalized owner-accepted historical provenance limitation (2026-12-05; pointer d-121); disclosures preserved, no redundant reruns; score retained to preserve provenance limitation record · evidence: sections/methods.tex:389 · disposition: accepted (D6)
- d-125 [S] close when: `LANSA_processed_cyto.mat` SHA-256 verified (done 2026-12-04 via docs/receipts/eph1_laminar_bounds_2026-12-03.json, 8,736 bytes), and access terms recorded · evidence: sections/backmatter.tex:2 · disposition: verify
- d-126 [E] close when: ≤ 150 words (M5 m9) · evidence: sections/backmatter.tex:4 · disposition: fix
- d-127 [—] close when: rubric M3 trace · evidence: sections/backmatter.tex:6 (fresh clone of origin/dev at c0d084a on 2026-12-04 verified 295/295 D6 SHA-256 and 33/33 Git LFS objects matching their listed SHA-256) · disposition: rubric M3
- d-128 [—] close when: rubric M3 trace of the three inline SHA-256 values · evidence: sections/backmatter.tex:8-9 · disposition: rubric M3
- d-129 [—] close when: rubric M3 trace · evidence: sections/backmatter.tex:12 · disposition: rubric M3
- d-130 [—] close when: rubric M3 trace (Batch 6 resolved 2026-12-04) · disposition: rubric M3
- d-131 [E] close when: derived data has an archive location, DOI and licence in Data availability · evidence: sections/backmatter.tex:6 ("No archive location, DOI or access terms") · disposition: Hamm decides (publish; not an O-id)
- d-132 [E] close when: the jomission release has an archive DOI cited in refs.bib Jomission · evidence: sections/backmatter.tex:14; refs.bib:115 · disposition: Hamm decides (publish; not an O-id)
- d-133 [E] close when: origin/main contains the paper tree of the accepted dev SHA · evidence: `git rev-list --count origin/main..origin/dev` = 11; `git diff --stat origin/main origin/dev -- paper/jomission_lansa` = 6 files · disposition: Hamm decides (push main)
- d-134 [E] close when: placeholder replaced with text Hamm supplies · evidence: sections/backmatter.tex:17 · disposition: Hamm decides (declarations; not an O-id)
- d-135 [E] close when: CRediT statement replaces the placeholder · evidence: sections/backmatter.tex:20 · disposition: Hamm decides (declarations; not an O-id)
- d-136 [E] close when: statement replaces the placeholder · evidence: sections/backmatter.tex:23 · disposition: Hamm decides (declarations; not an O-id)
- d-137 [E] close when: funders and grant numbers replace the placeholder · evidence: sections/backmatter.tex:26 · disposition: Hamm decides (declarations; not an O-id)
- d-138 [E] close when: AI-use statement replaces the placeholder · evidence: sections/backmatter.tex:29 · disposition: Hamm decides (declarations; not an O-id)
- d-139 [E] close when: refs.bib holds only cited keys (14 uncited: GarciaReyes2026 through FroudistWalsh2023 removed) · evidence: refs.bib (42 entries; 28 keys cited in sections/*.tex) · disposition: fix
- d-140 [—] close when: rubric M3 trace · evidence: results/viz/paper_w3/sw_n4000_dens_k1_kd1_sst15_s1_T8_V0_architecture.png · disposition: rubric M3
- d-141 [E] close when: Fig. 8 reference removed · evidence: sections/supplement.tex:19 · disposition: fix
- d-142 [E] close when: caption states content, not the run tag only · evidence: tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex:5 · disposition: fix
- d-143 [—] close when: rubric M3 trace · evidence: scripts/details_md_to_tex.py; tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex:22 ("PORT_SPEC wt (nS)"), :133-137 ("PORT_SPEC weight (Q) ..."), :190 (Conductance basis note giving Q_XY = weight x tau in nS·ms); triage O12 applied 2026-12-04 · disposition: rubric M3
- d-144 [E] close when: caption states content, not the run tag only · evidence: tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex:63 · disposition: fix
- d-145 [—] close when: rubric M3 trace (Batch 7 closed 2026-12-05: details_md_to_tex.py relabels 10 Parameters rows SOM->SST + terminology note; x_*_e_som preserved verbatim) · evidence: tables/sw_n4000_dens_k1_kd1_sst15_s1_T8_details.tex:99-126, :194; O12 Q rows closed with d-143 (2026-12-04) · disposition: rubric M3
- d-146 [—] close when: rubric M3 trace against results/viz/paper_w6/seed_diff.json · evidence: results/viz/paper_w6/seed_diff.png · disposition: rubric M3
- d-147 [—] close when: rubric M3 trace · evidence: sections/supplement.tex:29-30 · disposition: rubric M3
- d-148 [—] close when: rubric M3 trace · evidence: results/viz/ladder/*_laddermap.png (9 files) · disposition: rubric M3
- d-149 [E] close when: cross-references to Figs S1 and 2D removed; ladder rule only in Methods · evidence: sections/supplement.tex:45-49 · disposition: fix
- d-150 [E] close when: font measured ≥ 6 pt (M5 m6, Fig S4) and d-074 closed · evidence: evidence/m5_review_2026-12-03.md m6 · disposition: verify
- d-151 [—] close when: rubric M3 trace · evidence: sections/supplement.tex:58-60 · disposition: rubric M3
- d-152 [—] close when: rubric M3 trace · evidence: sections/supplement.tex:64-79 · disposition: rubric M3
- d-153 [—] close when: rubric M3 trace against data/t8_paired_intervals.json · evidence: sections/supplement.tex:81-91 · disposition: rubric M3
- d-154 [D6-accepted] finalized owner-accepted historical provenance limitation (2026-12-05; pointer d-121); disclosures preserved, no redundant reruns; score retained to preserve provenance limitation record · evidence: sections/supplement.tex:96 · disposition: accepted (D6)
- d-155 [—] close when: rubric M3 trace · evidence: sections/methods.tex:152-155 (201 words; split from d-095 2026-12-04; both arms p 0 from N 10 000 = results/laminar_e1b/e1b_result.json arm A and arm B p_value, n_draws; Clopper-Pearson 3.0e-4 as E1, methods.tex:146; t-interval assumptions moved from Results under d-014) · disposition: rubric M3
- d-156 [—] close when: rubric M3 trace · evidence: sections/methods.tex:157 (173 words; split from d-095 2026-12-04; gate-3 arrays = D11 count-validated reruns, outside the repository and D6, SHA-256 in docs/laminar_motif/open51_a1/output_files.sha256, checkable not recoverable, 15/15 reproduced, receipt docs/receipts/e1_counts_reread_2026-12-04.md) · disposition: rubric M3
- d-157 [—] close when: rubric M3 trace · evidence: sections/methods.tex:398 (EPH-1 ephaptic coupling Methods item: S10, Stage A 386d37b, Stage B 5af9eb2, D25) · disposition: rubric M3

## Counts

- Rows: 157 (paragraph 114, table 18, figure 12, caption 12, bibliography 1); d-155 and d-156 added 2026-12-04 when the E1b Methods paragraph (d-095) was split, and d-157 added 2026-12-04 for the EPH-1 Methods item.
- Class: S 2 (scores 58-66; both D5 owner-held), D6-accepted 5 (scores 60-68; historical provenance limitations retained without score inflation; d-080 also carries E/M5 m9 for D8), E 50 (75-89; plus d-080), none 100 (89).
- Status: pending 53 (2 D5 S + 50 E + 1 d-080 D6-accepted/E), done 104 (100 none + 4 D6-accepted provenance-only rows: d-035, d-121, d-124, d-154), semi-final 0, final 0.
- Disposition (primary): fix 37, rubric M3 99, verify 8, accepted (D6) 4, Hamm decides 9, wait Test 0.
- Mean score: 84.96 (table, 2026-12-05, v3; sum=13339/157; unchanged under D6 finalization).
  77.85) change with classification and scoring rules; within v3 the move to 78.39 is the Test 1 edits, to 78.77
  the O1 and O4 fixes (d-018, d-048), to 79.50 the O7 ruling, E1 count provenance and the excess-only recomputation
  (d-002, d-013, d-014, d-094, d-095), to 79.62 the two rows from splitting the E1b paragraph (d-155, d-156), to 80.28 the O10 and O13
  search naming (d-053, d-054, d-109) with the O4 pointer d-050, to 80.42 the O10 pointer d-123, to 81.71
  the O15, O6, O12, O5 and d-081 fixes (d-038, d-042, d-043, d-049, d-081, d-083, d-105, d-143, plus d-145 S->E), to 82.05
  the Mazzoni2015 primary-XML check (d-096) and fresh remote LFS verification (d-127), plus d-063 repetition removal and O20 Table 1 label (d-015), and to 82.10 the Batch 5 fixes (d-157 EPH-1 Methods, O17 4 M4 hashes, P1 RWS sign/units, P1 E0 pipeline-only reconciliation, O19 Mulvey2024 qualifier removal, backmatter 80-entry manifest and .mat hash verification).
  None is manuscript quality, which is the rubric score in quality_rubric.md.
