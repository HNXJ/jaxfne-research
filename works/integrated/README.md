# Integrated Multiscale Cortical City & Autonomous Contests

- **Series:** `S8`
- **Canonical version:** ONE version only (`works/integrated/paper/`)
- **Status:** ACTIVE (Round 3 sealed at `47de5ef8`, no standalone manuscript yet)
- **Latest Score:** Not yet scored (active technical development; Contest 3D 9/10, dendritic v3 9/10, Contest 4C G4 6/6 hidden)
- **Engine Authority:** jaxfne==0.5.19 (`total_spikes = 26`)
- **Holds / Blockers:** Ongoing autonomous discovery; manuscript scoping pending.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_jdna_contest2b_dms.py tests/test_jdna_contest2c_dms.py tests/test_contests_2b_3_and_fractal_brain.py
```
