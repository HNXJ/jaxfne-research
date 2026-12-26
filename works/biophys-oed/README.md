# Biophysical Identifiability, OED & District 5 Inverse

- **Series:** `S6`
- **Canonical version:** ONE version only (`works/biophys-oed/paper/`)
- **Status:** ACTIVE (no standalone manuscript yet)
- **Latest Score:** **97/100** (critic `df781b9d` `VERDICT: ACCEPT` on `0.5.19` 10-seed CPU qual: Repro `20/20`, Seed/firewall `18/20`, Packaging `20/20`, Scientific limits `19/20`, Scope `20/20`; no standalone manuscript yet)
- **Engine Authority:** `jaxfne==0.5.19` (10-seed CPU reproducibility verified in [`data/biophys_oed_0519_10seed_reproducibility.json`](data/biophys_oed_0519_10seed_reproducibility.json): disjoint seeds `[1001..1010]`, `all_finite=true`, permutation nullity `max_abs_delta_meg_T = max_abs_delta_eeg_V = 0.0`, Kirchhoff `0.0 nA`, `10/10` LM > MNE in all 3 domains; sensory `lm_e_r2 = 0.8257`, `mac_lfp_r2 = 0.8720`; motor `lm_e_r2 = -1.3872`, `mac_lfp_r2 = 0.6383`; cognitive `lm_e_r2 = -0.8090`, `mac_lfp_r2 = 0.0537`; repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Holds / Blockers:** Prospective confirmation & empirical macaque LFP-spiking verification data pending.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_pages_atlas.py
```
