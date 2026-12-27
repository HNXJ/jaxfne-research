# Biophysical Identifiability, OED & District 5 Inverse

- **Series:** `S6`
- **Canonical version:** ONE version only (`works/biophys-oed/paper/`)
- **Status:** ACTIVE (no standalone manuscript yet)
- **Latest Score:** **97/100** (`df781b9d` `ACCEPT`, `0.5.19` 10-seed CPU qual); **98/100** (`095f0657` `ACCEPT`, `2×2` CRN inverse bias diagnosis & repair v1, no standalone manuscript yet)
- **Engine Authority:** `jaxfne==0.5.19` (10-seed CPU reproducibility verified in [`data/biophys_oed_0519_10seed_reproducibility.json`](data/biophys_oed_0519_10seed_reproducibility.json): disjoint seeds `[1001..1010]`, `all_finite=true`, permutation nullity `max_abs_delta_meg_T = max_abs_delta_eeg_V = 0.0`, Kirchhoff `0.0 nA`, `10/10` LM > MNE in all 3 domains; sensory `lm_e_r2 = 0.8257`, `mac_lfp_r2 = 0.8720`; motor `lm_e_r2 = -1.3872`, `mac_lfp_r2 = 0.6383`; cognitive `lm_e_r2 = -0.8090`, `mac_lfp_r2 = 0.0537`; repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`).
- **Inverse Bias Diagnosis v1:** Quadratic `raw.eeg_psd` noise-floor bias (`+75.66%` motor, `+58.34%` cognitive, `+12.04%` sensory at `10 dB`) drives the `Raw` motor/cognitive failure and `g_sst` upper-bound pinning. Replacing `_extract_feature_vector` with strictly linear signed contrasts (`max_abs_err = 8.94e-08`) + pharmacology OED lifts `lm_e_r2` to **`+0.9611` sensory / `+0.8956` motor / `+0.9790` cognitive** (`0/10` bound hits, `mac_lfp_r2 = +0.9644 / +0.9865 / +0.9896`, `repeat_run max_rel_diff = 0.0`; [`docs/programme/SYNTHESIS_BIOPHYS_OED_INVERSE_BIAS_V1.md`](../../docs/programme/SYNTHESIS_BIOPHYS_OED_INVERSE_BIAS_V1.md)). `jomission/integrated/inverse_meg_eeg_spiking.py` remains unmodified for backward parity.
- **Holds / Blockers:** Prospective confirmation & empirical macaque LFP-spiking verification data pending.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_pages_atlas.py
```
