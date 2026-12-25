# AGSDR — Adaptive Optimization & Learning

- **Series:** `S7`
- **Canonical version:** ONE version only (`works/agsdr/paper/`)
- **Status:** QUALIFIED (`4fb2dc60`, fix `5da126c7`, 23 pp.)
- **Latest Score:** Historical: 99.00 (98/99/100/99) at `4fb2dc60` (not a current quality estimate)
- **Engine Authority:** jaxfne==0.5.19 (historical runs version-conditioned)
- **Holds / Blockers:** Owner metadata, venue, publication release; `0/5` Beat-All negative preserved.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_agsdr_stage0_correction.py
```
