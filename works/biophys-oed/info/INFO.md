# Biophysical Identifiability, OED & District 5 Inverse — Specs & Provenance

Authoritative documentation and specs:

- `docs/programme/SPEC_BIOPHYS_IDENTIFIABILITY_AND_OED.md`
- `docs/programme/SPEC_BIOPHYS_OED2_PROSPECTIVE_CONFIRM_V1.md`
- `docs/programme/SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md`
- `works/biophys-oed/info/reproduce_biophys_oed_10seeds_0519.py` (10-seed CPU `jaxfne>=0.5.19` reproducibility runner, disjoint seeds `[1001..1010]`)
- `works/biophys-oed/data/biophys_oed_0519_10seed_reproducibility.json` (verified receipt, `max_rel_diff = 0.0`, `passed = true`)
- `docs/programme/SYNTHESIS_BIOPHYS_OED_INVERSE_BIAS_V1.md` (`2×2` CRN diagnosis & repair of motor/cognitive inverse failure)
- `works/biophys-oed/info/diagnose_inverse_bias_and_oed_0519.py` (CPU `jaxfne>=0.5.19` diagnostic factorial runner)
- `works/biophys-oed/data/biophys_oed_inverse_bias_diagnosis_v1.json` (verified receipt, `OED_LinearUnbiased` `lm_e_r2` `+0.9611 / +0.8956 / +0.9790`, `0/10` bound hits, `max_rel_diff = 0.0`)
- `works/biophys-oed/info/diagnose_inverse_stress_and_debiased_psd_0519.py` (v2 debiased-PSD & non-inverse-crime mismatch stress runner, CPU `jaxfne>=0.5.19`)
- `works/biophys-oed/data/biophys_oed_inverse_stress_debiased_psd_v2.json` (verified v2 receipt, `pg_rel_bias = -0.0021`, `max_rel_diff = 0.0`, `passed = true`)
- `works/biophys-oed/info/make_biophys_oed_figures.py` (Okabe–Ito 300 dpi figure generator reading v1 & v2 receipts directly)
- `works/biophys-oed/paper/main.tex` & `main.pdf` (6 pp., standalone manuscript draft with blank author fields, 0 Type-3 fonts, 0 undefined refs)
