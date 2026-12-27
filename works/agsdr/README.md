# AGSDR — Adaptive Optimization & Learning

- **Series:** `S7`
- **Canonical version:** ONE version only (`works/agsdr/paper/`)
- **Status:** QUALIFIED (`jaxfne==0.5.19` 10-seed CPU verified, 14/14 figure paths fixed, 23+ pp.)
- **Latest Score:** **84/100** (independent critic `968e0b39`, `VERDICT: ACCEPT`: Reproducibility `18/20`, Prose/style `18/20`, References/hygiene `17/20`, Packaging/PDFs `19/20`, Scientific limits `12/20`). Remaining gaps: `0/5` Beat-All negative preserved, historical SNN/biophysical arms remain `0.5.17`, blank author/date metadata.
- **Engine Authority:** `jaxfne==0.5.19` (10-seed CPU synthetic reproducibility verified in [`data/agsdr_0519_10seed_reproducibility.json`](data/agsdr_0519_10seed_reproducibility.json): seeds `[1001..1010]`, `AGSDR-B` loss `0.0125 [0.0102, 0.0147]` vs Adam `0.0351 [0.0286, 0.0416]`, adversarial-bias `alpha = 0.9546 [0.9543, 0.9549]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Holds / Blockers:** Owner metadata, venue, publication release; `0/5` Beat-All negative preserved.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_agsdr_stage0_correction.py
```
