# LANSA — Laminar Spectrolaminar Cortex

- **Series:** `S1`
- **Canonical version:** ONE version only (`works/lansa/paper/`)
- **Status:** ACTIVE_QUALIFICATION (single canonical version from v6.1)
- **Latest Score:** Historical v6: qualified (`a540020a` / `v6.1` at `fc99b63e`); post-polish rescore pending in Milestone 2B
- **Engine Authority:** jaxfne==0.5.19 (historical runs version-conditioned: P0-P10 on 0.5.8, P11-P19 on 0.5.17)
- **Holds / Blockers:** Owner metadata, venue, release/submission; `main` promotion per-SHA only.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py
```
