# LANSA — Laminar Spectrolaminar Cortex

- **Series:** `S1`
- **Canonical version:** ONE version only (`works/lansa/paper/`)
- **Status:** QUALIFIED (`jaxfne==0.5.19` 10-seed verified, single canonical version in `works/lansa/paper/`)
- **Latest Score:** **94/100** (independent critic `2e9c5fe2`, `VERDICT: ACCEPT`: Reproducibility `18/20`, Prose/style `19/20`, References/hygiene `19/20`, Packaging/manifest `19/20`, Scientific calibration/limits `19/20`). Remaining deductions: historical non-baseline arms version-conditioned on `0.5.8`/`0.5.17`, minor Discussion condition tags, 2 pre-existing comments in unmodified files, blank author/date metadata pending owner approval, and preserved open scientific limits (theta inversion, `PV<->SST` joint verdict inconclusive, chimeric wiring).
- **Engine Authority:** `jaxfne==0.5.19` (10-seed GPU reproducibility verified in [`data/lansa_0519_10seed_reproducibility.json`](data/lansa_0519_10seed_reproducibility.json): seeds `[1001..1010]`, `10/10` positive, `r_ab = +0.9297 [+0.9221, +0.9372]`, `r_gm40 = +0.3795 [+0.2882, +0.4707]`, `ssim_100 = +0.3455 [+0.3166, +0.3743]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`; historical non-baseline arms remain version-conditioned on `0.5.8`/`0.5.17`).
- **Holds / Blockers:** Owner metadata, venue, release/submission; `main` promotion per-SHA only.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py
```
