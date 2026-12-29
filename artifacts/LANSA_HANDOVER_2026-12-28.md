# LANSA hand-over, 2026-12-28

For the session that takes over LANSA and LANSA-SCZ. HN decides when it takes effect.

## Where things are

- The paper with the factor runs (P23) and layer against distance (P24) is on `dev`. HN approved this text as the working version on 2026-12-29; that is not approval for any submission or upload. `main` is untouched at `18da3159`.
- **LANSA paper** (`works/lansa/paper/`): shortened and restyled after Herrera et al. 2026 on HN's order, 30 pages plus a 33-page supplement; removed detail is in Supplementary Note S7. Story and figure order are fixed by HN. "Necessary" means one component changed with the rest held constant; joint removal is secondary and did not abolish the motif.
- **LANSA-SCZ paper** (`works/lansa-scz/paper/`): 11 pages, with an exploratory meta-analysis of the Mulvey et al. effect sizes (`docs/programme/SPEC_LANSA_SCZ_P0E_EFFECT_SIZES.md`). All three questions: not settled.
- HN allows only the pooled values of that table to be public. The workbook and study values stay off the repository, and so do numbers from the sensitivity analyses.

## Factor runs (P23), done

- All 8 seeds are in `results/lansa_divergence/p23/`, the summary in `results/lansa_divergence/lansa_p23_factor_list_v1.json` (commit `648af4f9`).
- The summary was recomputed from the seed scores with separate code: 20 of 20 verdicts and all 40 corrected p values and limits agree. The scores themselves were not recomputed from the currents.
- Rates: with twice as many inhibitory cells, SST cells fire 26 % (superficial) and 23 % (middle) below base on average, so that arm is not rate-matched. The paper says so.
- `e_inputs_shuffled` removes layer and distance together and cannot tell them apart.
- P24 separates them (`results/lansa_divergence/lansa_p24_layer_vs_distance_v1.json`, commit `e59bae6c`): the layer carries the effect; losing the distance lowers gamma by about 0.10 (corrected p 0.046) and reverses it in no seed. Recomputed from the seed scores with separate code: 14 of 14 verdicts agree.

## Next steps

1. Candidate for the Discussion (HN, 2026-12-29), as interpretation with a source, not as a result: P24 agrees with Herrera et al. and the literature in that the drive to excitatory cells modulates gamma, though it is not the only factor; the next factors would be the projections from L4 excitatory cells to L2/3 excitatory and inhibitory cells, which carry gamma quickly to the superficial layers, where cells are smaller and generally faster than in L5/6. P24 left the wiring onto inhibitory cells unchanged and did not isolate the L4 to L2/3 pathway. No new runs are asked for. A changed text needs HN's word and a new pin.
2. Ask HN the items below, one at a time.

## Waiting for HN

- Read the LANSA paper; confirm its title.
- Authors: HN, AM, AB for now, initials only, until HN checks (2026-12-29). Open: names, confirmed order, affiliations, corresponding author; consent of every author.
- Funding; competing interests.
- Use of AI: the statement is approved (2026-12-27); nothing is needed unless it changes.
- Terms of the 11-area recordings: the file used is in a public repository of Mulvey et al. without a licence.
  HN confirmed on 2026-12-28 that "LANSA data too" means this file (reported by the session that wrote this note).
- Archive DOI and the upload itself. Nothing has been submitted or published.
- OPEN-88 items 2 and 3 (`docs/OPEN.md`).

Details of the upload fields: `works/lansa/info/biorxiv/README.md`.
