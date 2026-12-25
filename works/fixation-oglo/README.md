# Fixation-OGLO & Unified 4-Task Suite (Automata R1-R6)

- **Series:** `S4b`
- **Canonical version:** ONE version only (`works/fixation-oglo/paper/`)
- **Status:** ACTIVE (BLIND FIREWALL) · R1-R6 SEALED (`76734053`)
- **Latest Score:** Milestone tracking only (no inferred numeric score): 50/50 Lean 4.28.0 theorems; Unified Parity v5 passes all 4 tasks (`GLO`, `FourGLO v3`, `DMS v6`, `OGLO Stage 6f`)
- **Engine Authority:** jaxfne==0.5.19
- **Holds / Blockers:** `OGLO5_CONF_SEEDS_8`, `DMS_LOCKED_SEEDS_8`, `FOURGLO_LOCKED_SEEDS_8` locked; `/mnt/f/nwb-omission` firewalled; `D-OM-1..3` rulings.

## Layout

- [`paper/`](paper/) — Single canonical manuscript source, figures, and compiled PDFs
- [`info/`](info/) — Specs, submission notes, and provenance links ([`INFO.md`](info/INFO.md))
- [`data/`](data/) — Submission-ready data/receipts and manifest ([`DATA_MANIFEST.json`](data/DATA_MANIFEST.json))

## Verify

```bash
pytest -q tests/test_fixation_automata_v2.py tests/test_fixation_automata_v3.py tests/test_fixation_automata_v4.py tests/test_fixation_automata_v5.py tests/test_fixation_automata_v6.py
```
