# Multiscale Propofol Anesthesia

- **Series:** `S3`
- **Canonical version:** ONE version only (`works/propofol/paper/`)
- **Status:** v8 QUALIFIED DRAFT (`519fa1cf`, 23 pp., Figs. 1-17)
- **Latest Score:** 88.8/100 diagnostic assessment (v7 baseline; v8 draft pending owner release)
- **Engine Authority:** jaxfne==0.5.19
- **Holds / Blockers:** Residual primary data `R1-R4` external; `PENDING_OWNER_MANUSCRIPT_RELEASE`; collaborator package NOT sent.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_pages_atlas.py
```
