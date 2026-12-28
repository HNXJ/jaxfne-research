# LANSA-SCZ — Laminar Cortical Pathophysiology

- **Series:** `S2`
- **Canonical version:** ONE version only (`works/lansa-scz/paper/`)
- **Status:** QUALIFIED (`jaxfne==0.5.19` 10-seed verified, 11 pp., single canonical version in `works/lansa-scz/paper/`)
- **Latest Score:** **94/100** (independent critic `b39c1cce`, `VERDICT: ACCEPT`: Reproducibility `24/25`, Prose/style `18/20` before 3-space fix, References/hygiene `20/20`, Packaging/manifest `15/15`, Scientific limits `17/20`). Remaining gaps: `SCZ-P0-P3` blocked for lack of group means and SDs, joint `C4` contrast inconclusive at `n=5`, historical non-baseline arms version-conditioned on `0.5.8`/`0.5.17`, blank author/date metadata.
- **Engine Authority:** `jaxfne==0.5.19` (10-seed paired rate-matched `PV - SST` reproducibility verified in [`data/scz_0519_10seed_reproducibility.json`](data/scz_0519_10seed_reproducibility.json): seeds `[1001..1010]`, **`10/10` unanimous** on `dS/D_gm = +0.2230 [+0.1169, +0.3291]`, `dr_gm40 = -0.3159 [-0.3860, -0.2459]`, `dSSIM = -0.1344 [-0.1606, -0.1082]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Holds / Blockers:** `SCZ-P0-P3` external validation blocked: the table received has effect sizes only, no group means or SDs. Exploratory effect-size analysis (`SCZ-P0E`): not settled in which layers PV-positive cell density is lower. Owner metadata & release.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_lansa_v6_and_scz_publication_packages.py
```
