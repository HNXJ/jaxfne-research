# LANSA hand-over, 2026-12-28

For the session that takes over LANSA and LANSA-SCZ. HN decides when it takes effect.

## Where things are

- Branch `_temp_lansa_p22`; this note is in its last commit. Once that commit's checks pass it is also `dev`: confirm with `git ls-remote origin dev _temp_lansa_p22`. `main` is untouched at `18da3159`.
- **LANSA paper** (`works/lansa/paper/`): shortened and restyled after Herrera et al. 2026 on HN's order, 29 pages plus a 30-page supplement; removed detail is in Supplementary Note S7. Story and figure order are fixed by HN. "Necessary" means one component changed with the rest held constant; joint removal is secondary and did not abolish the motif.
- **LANSA-SCZ paper** (`works/lansa-scz/paper/`): 11 pages, with an exploratory meta-analysis of the Mulvey et al. effect sizes (`docs/programme/SPEC_LANSA_SCZ_P0E_EFFECT_SIZES.md`). All three questions: not settled.
- HN allows only the pooled values of that table to be public. The workbook and study values stay off the repository, and so do numbers from the sensitivity analyses.

## Factor runs (P23), running

- Question: how much each of ten factors matters, and which do not. Plan `docs/programme/SPEC_LANSA_P23_FACTOR_LIST.md`, sealed at `41d9466b`; HN gave the go-ahead for its 8 seeds, 1201 to 1208, and no others.
- State at 13:48 on 2026-12-28: seed 1201 done, 1202 running, one seed at a time, about 38 minutes each. Expected finish about 18:00 the same day.
- They run on HN's Mac, in the worktree `.claude/worktrees/strange-edison-cb4c34`, as a child of the session that wrote this note. **Do not archive that session or remove the worktree before the runs finish.**
- Output, not yet committed: `results/lansa_divergence/p23/seed<N>.json` in that worktree, plus `results/viz/LANSA-P23/raster_base.png`.
- **Until all 8 are done, do not change `scripts/run_lansa_p2*.py` or `jomission/` in that worktree.** The seeds import them, and `collect` checks only the P23 script.
- To resume after a stop, from that worktree, for each missing seed, one at a time:

  ```
  JAXFNE_RESEARCH_CHECKOUT=$PWD PYTHONPATH=$PWD JAX_PLATFORMS=cpu ~/.cache/claude-tmp/venv_l517/bin/python -u scripts/run_lansa_p23_factor_list.py seed <N>
  ```

  Keep it under 32 GB (a seed used 5 GB). A finished seed is refused, not repeated. A stop during writing can leave a cut-off file: delete it and rerun that seed.

## Next steps

1. When 8 files exist: check that `git diff` over `scripts/` and `jomission/` between the commits recorded in the seed files shows no change to code they import, then run the same script with `collect`.
2. Recompute the summary with separate code, register the files in `manifests/lineage_registry.json`, commit.
3. Report to HN the ranked list: what matters, what does not within ±0.10, what is not settled, with sizes, intervals and variance shares. Then add it to the paper, with an outside review and the full project check.
4. Rebuild the PDFs for HN; those sent on 2026-12-28 lack the credit to Mulvey et al.

## Waiting for HN

- Read the LANSA paper; confirm its title.
- Author names, order, affiliations, corresponding author; consent of every author.
- Funding; competing interests.
- Use of AI: the statement is approved (2026-12-27); nothing is needed unless it changes.
- Terms of the 11-area recordings: the file used is in a public repository of Mulvey et al. without a licence.
- "LANSA data too" (HN on Mulvey et al. as source) was read as that 11-area file. HN has not confirmed this reading.
- Archive DOI and the upload itself. Nothing has been submitted or published.
- OPEN-88 items 2 and 3 (`docs/OPEN.md`).

Details of the upload fields: `works/lansa/info/biorxiv/README.md`.
