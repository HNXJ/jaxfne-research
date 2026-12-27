# Multiscale Propofol Anesthesia — Specs & Provenance

Authoritative documentation and specs:

- `docs/programme/COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md`
- `docs/programme/SPEC_PROPOFOL_V8_AUTOMATA_QUAL_V1.md`
- `works/propofol/info/reproduce_propofol_10seeds_0519.py` (10-seed CPU `jaxfne>=0.5.19` reproducibility runner)
- `works/propofol/data/propofol_0519_10seed_reproducibility.json` (verified receipt, `max_rel_diff = 0.0`, `passed = true`)
- `works/propofol/info/run_propofol_session_ci_and_pac_mde.py` (`PROPOFOL-SESSION-CI`: session/block-level `EC_50` profile CIs + exact `nct` PAC MDE & `n=15` expansion)
- `works/propofol/data/propofol_session_ci_and_pac_mde_v1.json` (verified receipt, `all_finite = true`, `exact_replay = 0.0`)
