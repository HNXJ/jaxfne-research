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
