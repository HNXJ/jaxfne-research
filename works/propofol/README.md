# Multiscale Propofol Anesthesia

- **Series:** `S3`
- **Canonical version:** ONE version only (`works/propofol/paper/`)
- **Status:** v8 QUALIFIED DRAFT (`jaxfne==0.5.19` 10-seed CPU verified, `PROPOFOL-SESSION-CI` done, 24 pp., Figs. 1-17)
- **Latest Score:** **86/100** manuscript (`968e0b39`, `ACCEPT`; external `R1-R4` primary data hold); **96/100** `PROPOFOL-SESSION-CI` diff (`8c7cfd12`, `VERDICT: ACCEPT`: Bartlett `N_eff = 367.7`, session-cluster `EC_50` CI `[4.253, 5.836]`, `n_eff=15` `[2.585, 8.000]`, LOSO jackknife `[3.960, 6.351]`; `n=5` PAC `MDE_80 = 0.00610–0.00925` MI; `n=15` expansion confirms null, `0/5` Holm `< 0.05`, `exact_replay = 0.0`).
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
