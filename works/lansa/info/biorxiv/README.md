# LANSA v6.2: bioRxiv submission package

**HN has not read v6.2 yet; nothing has been submitted.** On 2026-12-27 HN asked for the preprint to be fixed (relayed by another session, with HN's words). v6.2 is that correction of v6.1, the version chosen on 2026-12-25. HN reads it and uploads. The manuscript is [`../../paper/`](../../paper/); v6.1 is in git history (`0c97f303`, same folder) and v6 at `fc99b63e`.

A posted preprint gets a DOI and cannot be removed, only withdrawn with the original still readable ([bioRxiv FAQ](https://www.biorxiv.org/about/FAQ)).

## Only HN can give

HN's answers of 2026-12-25 and 2026-12-29 are in [`AUTHOR_FIELDS.json`](AUTHOR_FIELDS.json), with a note on each open one. The build refuses to run while a field is open.

| Item | State |
|---|---|
| Authors | **Open.** HN, AM, AB for now, initials only, until HN checks (2026-12-29). Full names, final order, affiliations, corresponding author and email are missing. bioRxiv takes its metadata from the PDF, so the names must be in it. |
| Consent of every author to posting | **Open.** The agreement of AM and AB is not recorded. |
| Funding | **Open.** R00/R01, to be determined. |
| Competing interests | **Open.** To be determined later. |
| Multi-agent workflow and use of AI | **Approved** by HN, 2026-12-27, with two changes that are in the text (see below). |
| Terms of the recordings behind the empirical template | **Open.** Findings below; HN decides. |
| Archive DOI | **Open.** HN publishes the archive (see below). |
| Preprint licence | CC BY |
| Subject category, article type | Neuroscience, New Results |
| Author contributions, acknowledgements | Optional, blank |

### Multi-agent workflow and use of AI: what the record shows

HN, 2026-12-27: the statement says that the work was performed extensively through multi-agent workflows, and what the agents did and checked. bioRxiv asks that AI use be detailed in the manuscript, so the text also names the models and says that agents wrote code and text. That the authors asked the question, drafted the first mathematical and biophysical ideas and gave the directions is HN's statement of the same day. The record behind the rest:

- HN's text of 2026-12-25 named Claude and Gemini. In the record Claude did most of the work; Gemini appears as a reviewer (`docs/receipts/lansa_score_cycle_2026-11-28.md`), and no commit credits it with code or text. A DeepSeek agent edited the first manuscript version on 2026-11-10 and 2026-11-11 (16 commits), and GPT-5.6 reviewed it (`docs/laminar_motif/CRITIC_ROUND3_ADJUDICATION_2026-11-11.md`).
- Agents also planned studies and reviewed text (`docs/laminar_motif/EPH1_SPEC_DRAFT_2026-12-02.md`, `docs/laminar_motif/LANSA_LIT_LOOP_2026-12-03.md`).
- The commits that added the Lean proofs and the figures of v5 and v6 name no agent. That agents helped make them is inferred from how this project works; HN approved the text with these words in it.

### Terms of the recordings (read 2026-12-25)

The template `PROTO`, Figs. S1 and S2, and the template panels of Figs. 1, 3 and 8 use processed values, not raw recordings and not a digitised figure: relative LFP power at 21 depths and 150 frequencies in 11 areas.

| Source | Stated terms |
|---|---|
| [Mendoza-Halliday et al. (2024)](https://doi.org/10.1038/s41593-023-01554-7), article | "licensed under a Creative Commons Attribution 4.0 International License" |
| Its [Dryad data](https://doi.org/10.5061/dryad.9w0vt4bnp) | CC0 1.0. The description covers V4, 7A, MT, MST, LIP and LPFC only. |
| [aidanmulvey-17/LANSA](https://github.com/aidanmulvey-17/LANSA), the file actually used (`spectrolaminar_data.mat`) | Public, with no licence. Its README called the file "**not included**" and pointed to the article until 2026-10-16, when the file was added. |

- V1, V3, TEO, PMD, 8A and "PFC" are not named in the Dryad description. "PFC" may be its LPFC. The article describes V1, V3 and PMD; it does not name TEO or 8A. Where those two areas come from is unknown.
- The paper credits the data file to Mulvey et al. (HN, 2026-12-28: Mulvey et al. is the source of the LANSA data) and most of the recordings to Mendoza-Halliday et al. (2024). The missing licence is still open.
- `docs/laminar_motif/data/lansa_lfp_Y.json` was imported as private data (HN, 2026-11-06) and is now in this public repository, as is `lansa_density_X.json`.


## Files to upload

| bioRxiv slot | File | State |
|---|---|---|
| Manuscript (one PDF) | `upload/LANSA_v6_2_main.pdf` | built by the command below once the fields are filled |
| Supplemental material | [`../../paper/supplement.pdf`](../../paper/supplement.pdf) | ready; the build copies it to `upload/` |

```bash
python scripts/build_lansa_biorxiv_upload.py
```

The command lists any open field and stops. When all are filled it copies v6.2 to a temporary folder, fills the author line, adds the statements before the references, puts the archive DOI in the repository reference and builds the PDF. It changes no other text. The text for the web form is in [`FORM_TEXT.md`](FORM_TEXT.md).

## Archive for Zenodo

```bash
python scripts/build_lansa_archive.py OUT_DIR --commit REV
```

This makes one zip with the LANSA code, results, proofs and manuscript v6.2 from the named commit, with checksums and its own [README](ARCHIVE_README.md). It leaves out the tables of other groups listed there. The same commit always gives the same file. Nothing is uploaded.

HN's steps: make a new Zenodo upload, let Zenodo reserve a DOI, put it in `archive_doi`, build the PDF, then publish the archive. Suggested record: type Software, licence MIT, with CC BY 4.0 for the manuscript stated in the description.

## What v6.2 changes

Reasons and evidence: [closure report](../../../../docs/laminar_motif/LANSA_SCIENTIFIC_CLOSURE_2026-12-26.md), section 5. The story, the section order and the 12 figures are those of v6.1 (HN, 2026-12-27). False statements are corrected, and a validation section with Figures 13 to 15 (`P20` to `P22`) and Tables S12 and S13 (`P23`, `P24`) is added at the end of the Results.

| # | v6.1 | v6.2 |
|---|---|---|
| 1 | Passive noise reverses alpha/beta under the line source; recurrence is required | The sign depends on geometry (57% of 60 positive); recurrence is not required |
| 2 | Dendrites above the brain surface, not stated | Stated; passive and network results given with dendrites ended at the pia |
| 3 | Depth proportions read as mm | Stated; results for 1.0 to 2.0 mm |
| 4 | SSIM without a yardstick | Areas against each other, and a map without frequency dependence |
| 5 | Mouse counts "isolate" the density gradient | They also change the inputs per cell; both effects given |
| 6 | PV–SST phase flip stated as shown | Phase differs between bands; the spiking test was inconclusive |
| 7 | No time-step or system check | Both reported, with the two failed rules |
| 8 | Components changed one at a time only in the uncut geometry, and never together | Each changed alone with the rest held constant, with its effect size (Figure 15), and in combination (`P22`, Table S9) |
| 9 | Template called V1 in three figure panels | Captions say it is the mean of 11 areas |
| 10 | Permuted input sources, fewer or weaker connections, number of inhibitory cells, cell positions and tissue extent not tested in the recurrent network at corrected depth | Ten further factors, each with its effect size or its limit (`P23`, Table S12); layer and horizontal distance of the inputs separated (`P24`, Table S13) |

The numbers of the uncut geometry are unchanged. Figures 13 to 15 are drawn by `scripts/build_lansa_v6_2_figures.py`.

The title is unchanged.

## Limits that stay stated

- Superficial theta is not reproduced (`P11`, `P21`).
- The shift between the `P8` and `P16` baselines is explained only in part (`P18`).
- The joint outcome of the PV–SST ablation in the uncut geometry is `NULL_OR_INCONCLUSIVE` (`P17c`); in the corrected geometry its two numerical parts were met with another measure, without the kinetics and VIP controls (`P22`).
- Uniform density, a moderate change, had no reliable effect on gamma, and with density, neuron type and morphology all uniform the network keeps both gradients (`P22`). Slow feedback, the h-current, ephaptic coupling and in-degree scaling were not repeated in the corrected geometry.
- The highest mean SSIM of the network is 0.436, below the 0.526 of a map without frequency dependence.

## Check of the PDFs (2026-12-28)

30 pages (main) and 33 pages (supplement), US letter. Every page was viewed as rendered; no unresolved reference and no Type 3 font. `PUBLICATION_MANIFEST.json` holds the checksums.

## Older LANSA checklists

None describes v6 or later, so none is reused as evidence here.

| File | Describes |
|---|---|
| `artifacts/lansa_biorxiv_stage15_review.md` | `jomission_lansa` (v1) at `c4c9c6b1`; its L18 and L22 (author fields, archive, licence) still apply and are covered above |
| `docs/laminar_motif/LANSA_V2_6_…` (v2.1 to v2.5 removed, see `docs/LINEAGE_INDEX.md`) | v2.1 to v2.6 |
| `docs/laminar_motif/LANSA_V2_OPEN81_OWNER_REVIEW_PACKAGE_2026-12-09.md` | v2 |
