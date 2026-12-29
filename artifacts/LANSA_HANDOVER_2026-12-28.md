# LANSA hand-over, 2026-12-28

For the session that takes over LANSA and LANSA-SCZ. HN decides when it takes effect.

## Where things are

- The paper with the factor runs is on branch `_temp_lansa_p23_paper`. `dev` has the version before them until HN approves the new text; `test_manuscript_is_the_pinned_v6_2` fails on the branch for that reason. `main` is untouched at `18da3159`.
- **LANSA paper** (`works/lansa/paper/`): shortened and restyled after Herrera et al. 2026 on HN's order, 30 pages plus a 31-page supplement; removed detail is in Supplementary Note S7. Story and figure order are fixed by HN. "Necessary" means one component changed with the rest held constant; joint removal is secondary and did not abolish the motif.
- **LANSA-SCZ paper** (`works/lansa-scz/paper/`): 11 pages, with an exploratory meta-analysis of the Mulvey et al. effect sizes (`docs/programme/SPEC_LANSA_SCZ_P0E_EFFECT_SIZES.md`). All three questions: not settled.
- HN allows only the pooled values of that table to be public. The workbook and study values stay off the repository, and so do numbers from the sensitivity analyses.

## Factor runs (P23), done

- All 8 seeds are in `results/lansa_divergence/p23/`, the summary in `results/lansa_divergence/lansa_p23_factor_list_v1.json` (commit `648af4f9`).
- The summary was recomputed from the seed scores with separate code: 20 of 20 verdicts and all 40 corrected p values and limits agree. The scores themselves were not recomputed from the currents.
- Rates: with twice as many inhibitory cells, SST cells fire 26 % (superficial) and 23 % (middle) below base on average, so that arm is not rate-matched. The paper says so.
- `e_inputs_shuffled` removes layer and distance together and cannot tell them apart.

## Next steps

1. Send HN the rebuilt PDFs, with the factor results and the credit to Mulvey et al. With HN's word on the text: set the new pin, then merge to `dev`.
2. Ask HN the items below, one at a time.

## Waiting for HN

- Read the LANSA paper; confirm its title.
- Author names, order, affiliations, corresponding author; consent of every author.
- Funding; competing interests.
- Use of AI: the statement is approved (2026-12-27); nothing is needed unless it changes.
- Terms of the 11-area recordings: the file used is in a public repository of Mulvey et al. without a licence.
  HN confirmed on 2026-12-28 that "LANSA data too" means this file (reported by the session that wrote this note).
- Archive DOI and the upload itself. Nothing has been submitted or published.
- OPEN-88 items 2 and 3 (`docs/OPEN.md`).

Details of the upload fields: `works/lansa/info/biorxiv/README.md`.
