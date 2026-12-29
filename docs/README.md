# JaxFNE-Research Documentation Index

Current execution authority: **`jaxfne >= 0.5.19`** (`results/jaxfne_0519_migration.json`, `manifests/current_state.json`). Historical `0.5.8`/`0.5.17`/`0.5.18` receipts remain preserved version-conditioned.

Machine-readable series registry: [`manifests/series_catalog.json`](../manifests/series_catalog.json) (`schema: jomission.series_catalog.v1`, `empirical_omission_data_accessed: false`).

## Active Research Series (8 Series, 3 Pillars)

### Pillar 1 — Models of Data

| ID | Series | Short Name | Primary Manuscript | Key Docs & Code |
|---|---|---|---|---|
| **S1** | Laminar Spectrolaminar Cortex | `LANSA` | [`works/lansa/paper/main.pdf`](../works/lansa/paper/main.pdf) | [`jomission/laminar/`](../jomission/laminar/), [`formal/lansa_lean/`](../formal/lansa_lean/), [`docs/laminar_motif/`](laminar_motif/) |
| **S2** | Laminar Cortical Pathophysiology | `LANSA-SCZ` | [`works/lansa-scz/paper/main.pdf`](../works/lansa-scz/paper/main.pdf) | [`jomission/lansa_scz.py`](../jomission/lansa_scz.py), [`formal/scz_lean/`](../formal/scz_lean/), [`SPEC_LANSA_SCZ_P0_P3.md`](programme/SPEC_LANSA_SCZ_P0_P3.md) |
| **S3** | Multiscale Propofol Anesthesia | `SCI-PROPOFOL-MULTISCALE` | [`works/propofol/paper/main.pdf`](../works/propofol/paper/main.pdf) | [`jomission/propofol_multiscale.py`](../jomission/propofol_multiscale.py), [`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md`](programme/COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md), [`WORKFLOW_GUIDE_AGENT_NATIVE_PROPOFOL.md`](programme/WORKFLOW_GUIDE_AGENT_NATIVE_PROPOFOL.md) |

### Pillar 2 — Mechanistic Insights

| ID | Series | Short Name | Primary Manuscript | Key Docs & Code |
|---|---|---|---|---|
| **S4** | Fixation & Predictive Sequence Dynamics | `Fixation-GLO`, `Fixation-OGLO`, `FourGLO`, `DMS`, Unified 4-Task, Automata R3–R6 | [`works/fixation-glo/paper/main.pdf`](../works/fixation-glo/paper/main.pdf), [`works/fixation-oglo/paper/main.pdf`](../works/fixation-oglo/paper/main.pdf) | [`jomission/fixation_boat/`](../jomission/fixation_boat/), [`jomission/fixation_oglo/`](../jomission/fixation_oglo/), [`formal/fixation_glo_lean/`](../formal/fixation_glo_lean/), [`SYNTHESIS_FIXATION_AUTOMATA_V6.md`](programme/SYNTHESIS_FIXATION_AUTOMATA_V6.md) |
| **S5** | Omission Theory & Core Substrate | `Gen-2`, `TFNE`, `OMISSION_FIREWALL` | — | [`jomission/paradigm/`](../jomission/paradigm/), [`jomission/tfne/`](../jomission/tfne/), [`docs/tfne/`](tfne/), [`AUTHORITY_RULING_2026-12-21_OGLO_CONFIRM.md`](AUTHORITY_RULING_2026-12-21_OGLO_CONFIRM.md) |

### Pillar 3 — Autonomous Discovery & Methods

| ID | Series | Short Name | Primary Manuscript | Key Docs & Code |
|---|---|---|---|---|
| **S6** | Biophysical Identifiability & Optimal Experimental Design | `SCI-BIOPHYS-IDENT-OED-1/2`, District 5 MEG/EEG→Spiking | — | [`jomission/biophysics_identifiability.py`](../jomission/biophysics_identifiability.py), [`NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED2_SYNTHESIS.md`](programme/NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED2_SYNTHESIS.md), [`SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md`](programme/SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md), [`biophys-oed-multitask/SPEC_v0.1.md`](subprojects/biophys-oed-multitask/SPEC_v0.1.md) (`PROPOSED`) |
| **S7** | Adaptive Optimization & Learning | `AGSDR`, `ASPB-SCP`, `JF-GN` | [`works/agsdr/paper/main.pdf`](../works/agsdr/paper/main.pdf) | [`jomission/agsdr_theory.py`](../jomission/agsdr_theory.py), [`jomission/aspb_scp.py`](../jomission/aspb_scp.py), [`jomission/jacobian_fusion_gn.py`](../jomission/jacobian_fusion_gn.py), [`formal/agsdr_lean/`](../formal/agsdr_lean/), [`docs/subprojects/qlearning/README.md`](subprojects/qlearning/README.md) |
| **S8** | Integrated Multiscale Cortical City & Autonomous Contests | `JDNA Contests 1–4E`, `jdna-learn` Stage 0, 14-receptor pharmacology, dendritic v2–v4, fractal brains | — | [`jomission/integrated/`](../jomission/integrated/), [`docs/subprojects/jdna-contest/README.md`](subprojects/jdna-contest/README.md), [`docs/subprojects/jdna-learning-scale/README.md`](subprojects/jdna-learning-scale/README.md), [`docs/subprojects/jdna-learn/README.md`](subprojects/jdna-learn/README.md), [`SPEC_STAGE0_JDNA_LEARN_V1.md`](subprojects/jdna-learn/SPEC_STAGE0_JDNA_LEARN_V1.md), [`SYNTHESIS_JDNA_CONTEST2C_DMS_V3.md`](programme/SYNTHESIS_JDNA_CONTEST2C_DMS_V3.md), [`SYNTHESIS_JDNA_CONTEST3D_PHARM_V4.md`](programme/SYNTHESIS_JDNA_CONTEST3D_PHARM_V4.md), [`SYNTHESIS_JDNA_CONTEST4C_FRACTAL_BRAINS_V3.md`](programme/SYNTHESIS_JDNA_CONTEST4C_FRACTAL_BRAINS_V3.md) |

## Manuscripts, Dashboards & Cross-Cutting References

- **Single-Version Portfolio (8 works):** [`works/README.md`](../works/README.md)
- **Portfolio Evaluation & Coverage:** [`PROGRAMME_COVERAGE_MATRIX.md`](PROGRAMME_COVERAGE_MATRIX.md) · [`programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md)
- **Dashboards & Atlas:** [`docs/DASHBOARD.html`](DASHBOARD.html) · [`dashboards/jomission/index.html`](../dashboards/jomission/index.html) · [`site-src/pages/index.html`](../site-src/pages/index.html)
- **Current Handoff & Open Stack:** [`HANDOFF_CURRENT.md`](HANDOFF_CURRENT.md) · [`OPEN.md`](OPEN.md) · [`programme/OWNER_DECISION_PACKET_STATE_ALIGNMENT_2026-12-25.md`](programme/OWNER_DECISION_PACKET_STATE_ALIGNMENT_2026-12-25.md)

## Historical & Archived Documentation

These files are kept as provenance snapshots; current execution authority is `jaxfne >= 0.5.19` (`manifests/current_state.json`).

- [`HANDOFF_2026-11-28.md`](HANDOFF_2026-11-28.md) — November 2026 handoff snapshot
- [`PROJECT_HANDOFF.md`](PROJECT_HANDOFF.md) — September 2026 recurrent-scaling handoff snapshot
- [`AUTHORITY_RULING_2026-11-24.md`](AUTHORITY_RULING_2026-11-24.md) — original `>= 0.5.8` minimum-version ruling
- [`AUTHORITY_RULING_2026-11-25_JAXFNE059.md`](AUTHORITY_RULING_2026-11-25_JAXFNE059.md) — `0.5.9` admissibility ruling for T1/O38/E1
- [`subprojects/PLAN.md`](subprojects/PLAN.md) — November 2026 subproject build plan
- [`CLOUD_HANDOUT.md`](CLOUD_HANDOUT.md) — historical pointer (replaced corrupted interleaved-character file)
- Removed archives (`archive_jaxfne_b2_0510/`, `archive_jaxfne_pre0510/`): see [`LINEAGE_INDEX.md`](LINEAGE_INDEX.md)
