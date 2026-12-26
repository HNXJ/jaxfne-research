# LANSA v6.1: bioRxiv submission package

Prepared 2026-12-25 on HN's answers of 2026-12-24 and 2026-12-25 (OPEN-81, and the LANSA part of OPEN-88 item 1). HN reads v6.1 and uploads; nothing here has been submitted. The manuscript is [`../../paper/`](../../paper/): the reviewed v6.1 of commit `fc99b63e`, which HN chose for upload on 2026-12-25. A later rewording (`895b9920`, with a ten-seed result on JaxFNE 0.5.19) is not part of it. The frozen v6 is in git history (`fc99b63e`, `paper/jomission_lansa_v6/`).

A posted preprint gets a DOI and cannot be removed, only withdrawn with the original still readable ([bioRxiv FAQ](https://www.biorxiv.org/about/FAQ)).

## Only HN can give

HN's answers of 2026-12-25 are in [`AUTHOR_FIELDS.json`](AUTHOR_FIELDS.json), with a note on each open one. The build refuses to run while a field is open.

| Item | State |
|---|---|
| Authors | **Open.** HN, AB for now, by initials. Full names, final order, affiliations, corresponding author and email are missing. bioRxiv takes its metadata from the PDF, so the names must be in it. |
| Consent of every author to posting | **Open.** AB's agreement is not recorded. |
| Funding | **Open.** R00/R01, to be determined. |
| Competing interests | **Open.** To be determined later. |
| Use of generative AI | Filled in with a corrected text; **HN reads it before posting** (see below). |
| Terms of the recordings behind the empirical template | **Open.** Findings below; HN decides. |
| Archive DOI | **Open.** HN publishes the archive (see below). |
| Preprint licence | CC BY |
| Subject category, article type | Neuroscience, New Results |
| Author contributions, acknowledgements | Optional, blank |

### Use of generative AI: what the record shows

HN's text: "AI agents (Claude, Gemini) helped write code, run and check simulations, and draft text. The authors take responsibility for the content." It says too little:

- Other models took part. A DeepSeek agent edited the first manuscript version on 2026-11-10 and 2026-11-11 (16 commits), and GPT-5.6 reviewed it (`docs/laminar_motif/CRITIC_ROUND3_ADJUDICATION_2026-11-11.md`).
- Agents also planned studies and reviewed text (`docs/laminar_motif/EPH1_SPEC_DRAFT_2026-12-02.md`, `docs/laminar_motif/LANSA_LIT_LOOP_2026-12-03.md`).
- The commits that added the Lean proofs and the figures of v5 and v6 name no agent. That agents made them is inferred from how this project works; HN should confirm it or strike "write the formal proofs, draw figures".

### Terms of the recordings (read 2026-12-25)

The template `PROTO` and Figs. S1 and S2 use processed values, not raw recordings and not a digitised figure: relative LFP power at 21 depths and 150 frequencies in 11 areas.

| Source | Stated terms |
|---|---|
| [Mendoza-Halliday et al. (2024)](https://doi.org/10.1038/s41593-023-01554-7), article | "licensed under a Creative Commons Attribution 4.0 International License" |
| Its [Dryad data](https://doi.org/10.5061/dryad.9w0vt4bnp) | CC0 1.0. The description covers V4, 7A, MT, MST, LIP and LPFC only. |
| [aidanmulvey-17/LANSA](https://github.com/aidanmulvey-17/LANSA), the file actually used (`spectrolaminar_data.mat`) | Public, with no licence. Its README called the file "**not included**" and pointed to the article until 2026-10-16, when the file was added. |

- V1, V3, TEO, PMD, 8A and "PFC" are not named in the Dryad description. "PFC" may be its LPFC. The article describes V1, V3 and PMD; it does not name TEO or 8A. Where those two areas come from is unknown.
- v6.1 credits the 11 areas to Mendoza-Halliday et al. (2024) and does not name the repository the file came from.
- `docs/laminar_motif/data/lansa_lfp_Y.json` was imported as private data (HN, 2026-11-06) and is now in this public repository, as is `lansa_density_X.json`.


## Files to upload

| bioRxiv slot | File | State |
|---|---|---|
| Manuscript (one PDF) | `upload/LANSA_v6_1_main.pdf` | built by the command below once the fields are filled |
| Supplemental material | [`../../paper/supplement.pdf`](../../paper/supplement.pdf) | ready; the build copies it to `upload/` |

```bash
python scripts/build_lansa_biorxiv_upload.py
```

The command lists any open field and stops. When all are filled it copies v6.1 to a temporary folder, fills the author line, adds the statements before the references, puts the archive DOI in ref. 30 and builds the PDF. It changes no other text. The text for the web form is in [`FORM_TEXT.md`](FORM_TEXT.md).

## Archive for Zenodo

```bash
python scripts/build_lansa_archive.py OUT_DIR --commit REV
```

This makes one zip with the LANSA code, results, proofs and manuscript v6.1 from the named commit, with checksums and its own [README](ARCHIVE_README.md). It leaves out the tables of other groups listed there. The same commit always gives the same file. Nothing is uploaded.

HN's steps: make a new Zenodo upload, let Zenodo reserve a DOI, put it in `archive_doi`, build the PDF, then publish the archive. Suggested record: type Software, licence MIT, with CC BY 4.0 for the manuscript stated in the description.

## What v6.1 changes

HN ruled on 2026-12-25 to correct the defects found in v6 before posting, with no new simulation. `scripts/build_lansa_v6_1.py` made v6.1 from the frozen v6 (run it at `fc99b63e`). It first redraws each figure from the stored receipts and requires a pixel-for-pixel match with v6, then applies the correction.

| # | Where | Correction |
|---|---|---|
| 1 | Fig. S12, inside the image | 28 theorems and T1–T14, with a line for T9–T14 (was 22 and T1–T8). |
| 2 | §2.7, §3, Methods 13 | `P18` explains the baseline shift in part. Wiring explains 68.4% and iterations 1.4%; the last 30.2% is called what remains after two seeds are added, not a tested cause (was "reconciles 100%"). |
| 3 | §3, limitations | A sixth limitation: superficial theta over alpha/beta is not reproduced in the isolated column (`P11`). |
| 4 | Ref. 30 | Names commit `284b28e402f7` (was branch `dev`). The archive DOI goes in when HN has it. The code is under [MIT](../../../../LICENSE) (HN, 2026-12-25), with [exceptions](../../../../THIRD_PARTY.md). |
| 5 | Fig. S2A–B | Superficial depth is at the top, as in the other depth plots. |
| 6 | Figs. S2C, 12A, S14D | Legends no longer cover bars; tick labels no longer run together. |
| 7 | Refs. 10 and 29; supplement ref. 2 | Authors by initials (HN, 2026-12-25). |

## Limits that stay stated

- `P11`: superficial theta is not reproduced in local columns.
- `P16`, `P18`: the baseline shift is explained only in part.
- `P17c`: the joint verdict is `NULL_OR_INCONCLUSIVE`, in the abstract and §2.7.
- Maximum SSIM₁₀₀ is +0.436: the motif's polarity is reproduced, the recordings are not matched quantitatively.

## Check of the PDFs (2026-12-25)

| Check | Main | Supplement |
|---|---|---|
| Pages, size, format | 29, 5.7 MB, US letter | 16, 4.5 MB, US letter |
| Every page viewed as rendered (overview; figure pages again at 90 dpi) | no clipped text, no missing figure | same |
| Figures and tables | 12 and 7 | 14 and 1 |
| Fonts | all embedded, no Type 3 | all embedded, no Type 3 |
| Unresolved references (`??`) | 0 | 0 |
| PDF title and author metadata | blank | blank |
| SHA-256 against `PUBLICATION_MANIFEST.json` | match | match |

The build was tried with placeholder authors in a temporary folder: it compiled to 29 pages with no undefined reference, and its text differs from the v6.1 PDF only by the added author lines and statements (`tests/test_lansa_biorxiv_package.py`).

2026-12-26: the reference metadata was corrected against the DOI records and both PDFs were rebuilt. Longer author lists make them 30 pages (5.7 MB) and 17 pages (4.5 MB). Every page before the reference list is pixel-identical to the PDFs checked above at 80 dpi; the reference pages (main 26 to 30, supplement 16 and 17) were viewed as rendered. The other rows of the table hold for the new PDFs.

## Older LANSA checklists

None describes v6 or v6.1, so none is reused as evidence here.

| File | Describes |
|---|---|
| `artifacts/lansa_biorxiv_stage15_review.md` | `jomission_lansa` (v1) at `c4c9c6b1`; its L18 and L22 (author fields, archive, licence) still apply and are covered above |
| `docs/laminar_motif/LANSA_V2_6_…` (v2.1 to v2.5 removed, see `docs/LINEAGE_INDEX.md`) | v2.1 to v2.6 |
| `docs/laminar_motif/LANSA_V2_OPEN81_OWNER_REVIEW_PACKAGE_2026-12-09.md` | v2 |
