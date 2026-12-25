# LANSA-SCZ — Laminar Cortical Pathophysiology

- **Series:** `S2`
- **Canonical version:** ONE version only (`works/lansa-scz/paper/`)
- **Status:** QUALIFIED (`4fb2dc60`, verifier `b8d9aca7`, 10 pp.)
- **Latest Score:** Historical: 99.25 (99/99/100/99) at `4fb2dc60` (not a current quality estimate)
- **Engine Authority:** jaxfne==0.5.19 (historical runs version-conditioned)
- **Holds / Blockers:** `SCZ-P0-P3` external validation data-blocked on human-downloaded `media-2.xlsx`; owner metadata & release.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py
```
