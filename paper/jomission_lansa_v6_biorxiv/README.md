# LANSA v6: bioRxiv submission package

Prepared 2026-12-25 on HN's answer of 2026-12-24 (OPEN-81, and the LANSA part of OPEN-88 item 1). HN uploads; nothing here has been submitted. The manuscript is the frozen [`../jomission_lansa_v6/`](../jomission_lansa_v6/), which this package reads and never changes.

A posted preprint gets a DOI and cannot be removed, only withdrawn with the original still readable ([bioRxiv FAQ](https://www.biorxiv.org/about/FAQ)). Settle "Decide before uploading" first.

## Only HN can give

Fill these in [`AUTHOR_FIELDS.json`](AUTHOR_FIELDS.json). All are blank on purpose.

1. Author names in order, affiliations, corresponding author and email; ORCID iDs if wanted. bioRxiv takes its final metadata from the PDF, so the names must be in the PDF.
2. Consent of every author to posting.
3. Funding, with grant numbers, or a statement that there was none.
4. Competing-interest statement.
5. Statement on the use of generative AI. bioRxiv asks for such use to be described in the manuscript.
6. Licence: CC BY, CC BY-NC, CC BY-ND, CC BY-NC-ND, CC0, or no reuse.
7. Subject category (one only) and article type (New, Confirmatory or Contradictory Results). The content fits Neuroscience and New Results.
8. Whether the terms of the Mendoza-Halliday et al. (2024) recordings behind the empirical template allow this use.
9. Optional: author contributions and acknowledgements.

## Files to upload

| bioRxiv slot | File | State |
|---|---|---|
| Manuscript (one PDF) | `upload/LANSA_v6_main.pdf` | built by the command below once the fields are filled |
| Supplemental material | [`upload/LANSA_v6_supplement.pdf`](upload/LANSA_v6_supplement.pdf) | ready; byte-identical to the frozen supplement |

```bash
python scripts/build_lansa_v6_biorxiv_upload.py
```

The command lists any blank field and stops. When all are filled it copies v6 to a temporary folder, fills the author line, adds the statements before the references and builds the PDF. It changes no other text. The text for the web form is in [`FORM_TEXT.md`](FORM_TEXT.md).

## Decide before uploading

These are in the frozen v6 text or figures. Correcting them needs a new version, which is HN's decision.

| # | Where | What |
|---|---|---|
| 1 | Fig. S12, inside the image | Says "22 Theorems" and "T1–T8"; the abstract, Table 6 and Table S1 say 28 theorems, and the caption says T1–T14. |
| 2 | §2.7 and §3 | Say `P18` reconciles "100%" of the baseline shift in r_γ40. Wiring explains 68.4% and iterations 1.4%; the last 30.2% is assigned to adding two seeds and is what remains, not a separately tested cause. The project's recorded limit is "only in part". |
| 3 | §3, limitations | Does not list that superficial theta over alpha/beta inversion is not reproduced in local columns (`P11`). §2.7 says so in its first sentence. |
| 4 | Methods 12 and ref. 30 | Point to branch `dev` of the public repository, with no commit, archive DOI or licence file. A reader cannot fix the version used. Minting a DOI is HN's act. |
| 5 | Fig. S2A–B | Depth runs opposite to the other depth plots: superficial (−0.6 mm) is at the bottom. |
| 6 | Figs. S2C, 12A, S14D | Legend covers bars (S2C, 12A); x tick labels run together (S14D). |

Recommendation: correct 1 to 3, 5 and 6 in a small v6.1 before posting, and archive the code for 4. If v6 goes up as it is, bioRxiv accepts revisions under the same DOI, and v6 stays readable.

## Limits that stay stated

- `P11`: superficial theta is not reproduced in local columns.
- `P16`, `P18`: the baseline shift is explained only in part.
- `P17c`: the joint verdict is `NULL_OR_INCONCLUSIVE`, in the abstract and §2.7.
- Maximum SSIM₁₀₀ is +0.436: the motif's polarity is reproduced, the recordings are not matched quantitatively.

## Check of the PDFs (2026-12-25)

| Check | Main | Supplement |
|---|---|---|
| Pages, size, format | 29, 5.7 MB, US letter | 16, 4.5 MB, US letter |
| Every page viewed as rendered (overview; figure pages again at 90 dpi) | no clipped text, no missing figure; defects listed above | same |
| Figures and tables | 12 and 7 | 14 and 1 |
| Fonts | all embedded, no Type 3 | all embedded, no Type 3 |
| Unresolved references (`??`) | 0 | 0 |
| PDF title and author metadata | blank | blank |
| SHA-256 against `PUBLICATION_MANIFEST.json` | match | match |

The build was tried with placeholder authors in a temporary folder: it compiled to 29 pages with no undefined reference, and its text differs from the frozen PDF only by the added author lines and statements (`tests/test_lansa_v6_biorxiv_package.py`).

## Older LANSA checklists

None describes v6, so none is reused as evidence here.

| File | Describes |
|---|---|
| `artifacts/lansa_biorxiv_stage15_review.md` | `jomission_lansa` (v1) at `c4c9c6b1`; its L18 and L22 (author fields, archive, licence) still apply and are covered above |
| `docs/laminar_motif/LANSA_V2_1_…` to `LANSA_V2_6_…` | v2.1 to v2.6 |
| `docs/laminar_motif/LANSA_V2_OPEN81_OWNER_REVIEW_PACKAGE_2026-12-09.md` | v2 |
