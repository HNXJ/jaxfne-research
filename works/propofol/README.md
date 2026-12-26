# Multiscale Propofol Anesthesia

- **Series:** `S3`
- **Canonical version:** ONE version only (`works/propofol/paper/`)
- **Status:** v8 QUALIFIED DRAFT (`jaxfne==0.5.19` 10-seed CPU verified, 23 pp., Figs. 1-17)
- **Latest Score:** **86/100** (independent critic `968e0b39`, `VERDICT: ACCEPT`: Reproducibility `20/20`, Prose/style `18/20`, References/hygiene `19/20`, Packaging/PDFs `19/20`, Scientific limits `10/20`). Remaining gap: external primary data `R1-R4`.
- **Engine Authority:** `jaxfne==0.5.19` (10-seed CPU reproducibility verified in [`data/propofol_0519_10seed_reproducibility.json`](data/propofol_0519_10seed_reproducibility.json): seeds `[1001..1010]`, `pk_valid = True`, `10/10` positive `delta_slow_power = +0.4189 [+0.3666, +0.4712]` and `delta_tau_ms = +4.8535 [+4.1573, +5.5498]`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Holds / Blockers:** Residual primary data `R1-R4` external; `PENDING_OWNER_MANUSCRIPT_RELEASE`; collaborator package NOT sent.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_pages_atlas.py
```
