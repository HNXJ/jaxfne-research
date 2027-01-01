# Fixation-OGLO & Unified 4-Task Suite (Automata R1-R6)

- **Series:** `S4b`
- **Canonical version:** ONE version only (`works/fixation-oglo/paper/`)
- **Status:** ACTIVE (BLIND FIREWALL) · R1-R6 SEALED (`76734053`)
- **Latest Score:** **98/100** (reproducibility/prose/packaging/firewall qualification score — critic `a2a6a073` `VERDICT: ACCEPT` on `0.5.19` 10-seed/PDF/style qualification: Repro `18/20`, Prose/PDF `20/20`, Refs/firewall `20/20`, Packaging `20/20`, Scientific limits `20/20`; `0` Type-3 fonts, `0` undef refs, `0` slop markers; *not* a Track A scientific-contribution score. Note on manuscript scope: [`paper/main.tex`](paper/main.tex) scopes the 3-area confirmed + 5-area developmental OGLO study with `33` Lean 4.28.0 theorems, distinct from the broader 7-area 4-task `50`-theorem Automata V6 programme; Unified Parity v5 passes all 4 tasks `GLO`, `FourGLO v3`, `DMS v6`, `OGLO Stage 6f`; pre-unblinding blind firewall preserved)
- **Engine Authority:** `jaxfne==0.5.19` (10-seed CPU reproducibility verified on 7-area `S6F` `A7_S6F_A3_SOA1200` in [`data/fixation_oglo_0519_10seed_reproducibility.json`](data/fixation_oglo_0519_10seed_reproducibility.json): disjoint seeds `[1001..1010]`, `all_finite=true`, `10/10` positive selectivity `+0.5085 [+0.4981, +0.5189]`, `PFC O_temp,del = +1.7078 [+1.6681, +1.7475] Hz`, `PFC O_ident = +4.2132 [+2.1113, +6.3152] Hz`, `t_hat = 1.1950 s`, repeat-run `seed=1001` `max_rel_diff = 0.000000` passing `±1%`; historical 3-area/5-area results remain version-conditioned on `jaxfne==0.5.17`).
- **Holds / Blockers:** `OGLO5_CONF_SEEDS_8`, `DMS_LOCKED_SEEDS_8`, `FOURGLO_LOCKED_SEEDS_8` locked; empirical omission NWB dataset firewalled; `D-OM-1..3` rulings.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_fixation_automata_v2.py tests/test_fixation_automata_v3.py tests/test_fixation_automata_v4.py tests/test_fixation_automata_v5.py tests/test_fixation_automata_v6.py
```
