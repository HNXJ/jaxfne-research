# Fixation-GLO — Local-Global Oddball & Closed-Loop Fixation

- **Series:** `S4a`
- **Canonical version:** ONE version only (`works/fixation-glo/paper/`)
- **Status:** FROZEN (`2f8b1ac9`, 25/25 SHA-256 manifest, 14 pp. after frontend abstract/prose editorial pass; zero scientific/receipt/figure changes)
- **Latest Score:** Unscored post-freeze (stale pre-overhaul: 77.3 at `0eb0d40`)
- **Engine Authority:** jaxfne==0.5.19 (frozen receipts preserved verbatim)
- **Holds / Blockers:** Owner decision packet `D1-D4`; `seed 2026`, `CONF_SEEDS_8`, `PRED_CONF_SEEDS_8` permanently retired.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_fixation_seed1377_and_guards.py
```
