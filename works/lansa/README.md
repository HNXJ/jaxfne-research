# LANSA — Laminar Spectrolaminar Cortex

- **Series:** `S1`
- **Canonical version:** ONE version only (`works/lansa/paper/`)
- **Status:** working version approved by HN on 2026-12-31, the only version; not approval for any submission or upload. Earlier texts are in git history. Pinned by `tests/test_lansa_biorxiv_package.py`; a new text needs HN's word.
- **Latest score:** none for this text. Scores of earlier texts do not carry over.
- **Engine Authority:** the manuscript's runs used 0.5.8 (`P0`–`P10`) and 0.5.17 (`P11`–`P19`, `P21`–`P32`). Separate from the manuscript: `jaxfne==0.5.19` (10-seed GPU reproducibility verified in [`data/lansa_0519_10seed_reproducibility.json`](data/lansa_0519_10seed_reproducibility.json): seeds `[1001..1010]`, `10/10` positive, `r_ab = +0.9297 [+0.9221, +0.9372]`, `r_gm40 = +0.3795 [+0.2882, +0.4707]`, `ssim_100 = +0.3455 [+0.3166, +0.3743]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`; historical non-baseline arms remain version-conditioned on `0.5.8`/`0.5.17`).
- **Holds / Blockers:** Owner metadata, venue, release/submission; `main` promotion per-SHA only.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py tests/test_lansa_biorxiv_package.py
```
