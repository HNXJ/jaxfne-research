# Biophysical Identifiability, OED & District 5 Inverse

- **Series:** `S6`
- **Canonical version:** ONE version only (`works/biophys-oed/paper/`)
- **Status:** ACTIVE (no standalone manuscript yet)
- **Latest Score:** Not yet scored (active technical development)
- **Engine Authority:** jaxfne==0.5.19
- **Holds / Blockers:** Prospective confirmation & empirical macaque LFP-spiking verification data pending.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_pages_atlas.py
```
