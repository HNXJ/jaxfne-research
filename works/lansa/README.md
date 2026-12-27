# LANSA — Laminar Spectrolaminar Cortex

- **Series:** `S1`
- **Canonical version:** ONE version only (`works/lansa/paper/`)
- **Status:** v6.2, the correction of v6.1 that HN asked for on 2026-12-27. HN has not read it yet; it is not submitted. Pinned by `tests/test_lansa_biorxiv_package.py`; a new text needs HN's word.
- **Latest Score:** Historical v6: qualified (`a540020a` / `v6.1` at `fc99b63e`). The 94/100 of critic `2e9c5fe2` was given to a later rewording (`895b9920`), which is not the text here. v6.2 has no such score.
- **Engine Authority:** the manuscript's runs used 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`, `P21`). Separate from the manuscript: `jaxfne==0.5.19` (10-seed GPU reproducibility verified in [`data/lansa_0519_10seed_reproducibility.json`](data/lansa_0519_10seed_reproducibility.json): seeds `[1001..1010]`, `10/10` positive, `r_ab = +0.9297 [+0.9221, +0.9372]`, `r_gm40 = +0.3795 [+0.2882, +0.4707]`, `ssim_100 = +0.3455 [+0.3166, +0.3743]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`; historical non-baseline arms remain version-conditioned on `0.5.8`/`0.5.17`).
- **Holds / Blockers:** Owner metadata, venue, release/submission; `main` promotion per-SHA only.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py tests/test_lansa_biorxiv_package.py
```
