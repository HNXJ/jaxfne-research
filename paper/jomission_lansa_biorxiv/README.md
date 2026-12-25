# LANSA v6.1: bioRxiv submission package

Prepared 2026-12-25 on HN's answers of 2026-12-24 and 2026-12-25 (OPEN-81, and the LANSA part of OPEN-88 item 1). HN reads v6.1 and uploads; nothing here has been submitted. The manuscript is [`../jomission_lansa_v6_1/`](../jomission_lansa_v6_1/); the frozen [`../jomission_lansa_v6/`](../jomission_lansa_v6/) is unchanged.

A posted preprint gets a DOI and cannot be removed, only withdrawn with the original still readable ([bioRxiv FAQ](https://www.biorxiv.org/about/FAQ)).

## Only HN can give

Fill these in [`AUTHOR_FIELDS.json`](AUTHOR_FIELDS.json). All but the licence are blank on purpose.

1. Author names in order, affiliations, corresponding author and email; ORCID iDs if wanted. bioRxiv takes its final metadata from the PDF, so the names must be in the PDF.
2. Consent of every author to posting.
3. Funding, with grant numbers, or a statement that there was none.
4. Competing-interest statement.
5. Statement on the use of generative AI. bioRxiv asks for such use to be described in the manuscript.
6. Preprint licence: **CC BY**, ruled by HN on 2026-12-25 and filled in. This does not license the code repository.
7. Subject category (one only) and article type (New, Confirmatory or Contradictory Results). Proposed, not ruled: Neuroscience and New Results.
8. Whether the terms of the Mendoza-Halliday et al. (2024) recordings behind the empirical template allow this use.
9. Optional: author contributions and acknowledgements.

## Files to upload

| bioRxiv slot | File | State |
|---|---|---|
| Manuscript (one PDF) | `upload/LANSA_v6_1_main.pdf` | built by the command below once the fields are filled |
| Supplemental material | [`upload/LANSA_v6_1_supplement.pdf`](upload/LANSA_v6_1_supplement.pdf) | ready; byte-identical to the v6.1 supplement |

```bash
python scripts/build_lansa_biorxiv_upload.py
```

The command lists any blank field and stops. When all are filled it copies v6.1 to a temporary folder, fills the author line, adds the statements before the references and builds the PDF. It changes no other text. The text for the web form is in [`FORM_TEXT.md`](FORM_TEXT.md).

## What v6.1 changes

HN ruled on 2026-12-25 to correct the defects found in v6 before posting, with no new simulation. `scripts/build_lansa_v6_1.py` makes v6.1 from the frozen v6. It first redraws each figure from the stored receipts and requires a pixel-for-pixel match with v6, then applies the correction.

| # | Where | Correction |
|---|---|---|
| 1 | Fig. S12, inside the image | 28 theorems and T1–T14, with a line for T9–T14 (was 22 and T1–T8). |
| 2 | §2.7, §3, Methods 13 | `P18` explains the baseline shift in part. Wiring explains 68.4% and iterations 1.4%; the last 30.2% is called what remains after two seeds are added, not a tested cause (was "reconciles 100%"). |
| 3 | §3, limitations | A sixth limitation: superficial theta over alpha/beta is not reproduced in the isolated column (`P11`). |
| 4 | Ref. 30 | Names commit `284b28e402f7` (was branch `dev`). There is still no archive DOI and no code licence file; both are HN's. |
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

## Older LANSA checklists

None describes v6 or v6.1, so none is reused as evidence here.

| File | Describes |
|---|---|
| `artifacts/lansa_biorxiv_stage15_review.md` | `jomission_lansa` (v1) at `c4c9c6b1`; its L18 and L22 (author fields, archive, licence) still apply and are covered above |
| `docs/laminar_motif/LANSA_V2_1_…` to `LANSA_V2_6_…` | v2.1 to v2.6 |
| `docs/laminar_motif/LANSA_V2_OPEN81_OWNER_REVIEW_PACKAGE_2026-12-09.md` | v2 |
