# JaxFNE-Research Manuscript & Paper Catalog

Canonical index of manuscripts under [`paper/`](./), separating **Active Programme Manuscripts** from **Frozen & Superseded Historical Lineages**. Directory prefixes `jomission_*` are preserved verbatim because sealed SHA-256 checksums, tests, and historical cross-references bind to these exact paths.

---

## Active Programme Manuscripts

| Programme | Directory | Manuscript Title | Current PDF / LaTeX | Status & Holds |
| --- | --- | --- | --- | --- |
| **LANSA** (Architecture, Covariance & Phase-Dipole Law) | [`paper/jomission_lansa_v6/`](./jomission_lansa_v6/) | *Emergence of Cortical Spectrolaminar Organization from Cortical Architecture, Collective Covariance, and Inhibitory Phase-Dipole Interference* | [`main.pdf`](./jomission_lansa_v6/main.pdf) | **Active (`v6`)**; integrates `P0–P17c` & all 28 Lean 4.28.0 theorems (`T1–T14`); preserves frozen `v5` untouched |
| **LANSA** (Frozen `v5` Provenance) | [`paper/jomission_lansa_v5/`](./jomission_lansa_v5/) | *Emergence of Cortical Spectrolaminar Organization from Cortical Architecture and Collective Dynamics* | [`main.pdf`](./jomission_lansa_v5/main.pdf) | **Frozen (`v5`, `P0–P10`, `T1–T8`)**; immutable provenance baseline |
| **LANSA** (Reference Circuitry) | [`paper/jomission_lansa_v4_herrera/`](./jomission_lansa_v4_herrera/) | *Spectrolaminar Emergence in Rate-Matched 3D Macaque--Allen V1 Circuitry: Geometry-Weighted Transmembrane Current Covariance and Collective Modes* | [`main.pdf`](./jomission_lansa_v4_herrera/main.pdf) | **Frozen reference** (`P8` integrated; near 1:1 Herrera et al. 2026 macaque V1 counterpart) |
| **LANSA-SCZ** | [`paper/jomission_scz/`](./jomission_scz/) | *LANSA-SCZ: Laminar-Spectral Dissection of Interneuron Density, Synaptic Efficacy, and NMDAR Mechanisms in Schizophrenia* | [`main.pdf`](./jomission_scz/main.pdf) | **Active** (`SCZ-H0–H3`, `SCZ-M1–M4` `DISCRIMINATED_4WAY`, `SCZ-M3b` `MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE` on `JaxFNE 0.5.17`, `formal/scz_lean/`); `SCZ-P0–P3` data-blocked on human-downloaded Mulvey et al. (2025) `media-2.xlsx` |
| **Fixation-GLO** | [`paper/jomission_fixation_glo_v2_wx/`](./jomission_fixation_glo_v2_wx/) | *Emergent Hierarchical Sequence Context, Extragranular Feedback, and Closed-Loop Active Fixation in a Three-Area Spiking Cortical Network* | [`main.pdf`](./jomission_fixation_glo_v2_wx/main.pdf) | **Active (`83/100`, `main-jaxfne` lane)**; near 1:1 Westerberg–Xiong et al. (2025) counterpart; `seed 2026` & `Fixation-OGLO` locked |
| **AGSDR** | [`paper/jomission_agsdr/`](./jomission_agsdr/) | *Adaptive GSDR: Statistical, Stochastic and Oscillatory Principles of Supervised–Unsupervised Learning* | [`main.pdf`](./jomission_agsdr/main.pdf) | **Active (`80/100`, `main-jaxfne` lane)**; `P0–P5a` & Lean **T1–T25** (41 theorems) verified; `P5b–P5d` & `T26–T31` prospective |
| **Fixation-OGLO** | *(held prospective)* | Omission-Paradigm Extension of `Fixation-GLO` | — | **Locked (`35/100`)** behind owner acceptance of `Fixation-GLO` and omission firewall |

---

## Frozen Baseline & Superseded Historical Lineages

Preserved immutable for provenance, `manifests/sealed_artifacts.json`, and automated checksum tests:

- **LANSA Frozen Baseline (`MS-LANSA-V1-FROZEN`):** [`paper/jomission_lansa/`](./jomission_lansa/) — *Testing Cell-Type Density as a Circuit Mechanism of Primate Spectrolaminar Oscillations* (35 pp., held frozen baseline `49/100`, metadata-only allowlist entry).
- **LANSA v2 Historical Series:** [`jomission_lansa_v2/`](./jomission_lansa_v2/) (`MS-LANSA-V2`), [`jomission_lansa_v2_1/`](./jomission_lansa_v2_1/), [`jomission_lansa_v2_2/`](./jomission_lansa_v2_2/), [`jomission_lansa_v2_3/`](./jomission_lansa_v2_3/), [`jomission_lansa_v2_4/`](./jomission_lansa_v2_4/), [`jomission_lansa_v2_5/`](./jomission_lansa_v2_5/), [`jomission_lansa_v2_6/`](./jomission_lansa_v2_6/), [`jomission_lansa_v2_7/`](./jomission_lansa_v2_7/), [`jomission_lansa_v2_8/`](./jomission_lansa_v2_8/), [`jomission_lansa_v2_9/`](./jomission_lansa_v2_9/) (SHA-256 pinned in `tests/test_lansa_apical_plausibility_and_fir_audit.py`), [`jomission_lansa_v2_10/`](./jomission_lansa_v2_10/), [`jomission_lansa_v2_11/`](./jomission_lansa_v2_11/), [`jomission_lansa_v2_12/`](./jomission_lansa_v2_12/).
- **LANSA v3:** [`paper/jomission_lansa_v3_herrera/`](./jomission_lansa_v3_herrera/) — *Recurrent Conductance, Extracellular Current Cancellation, and Ephaptic Limits in a Macaque-Oriented Spectrolaminar Cortical Column* (superseded by `v4`/`v5`).
- **Fixation v1–v4 Protocol Series (`MS-FIXATION-V1`..`V4`):** [`jomission_fixation_v1/`](./jomission_fixation_v1/), [`jomission_fixation_v2/`](./jomission_fixation_v2/), [`jomission_fixation_v3/`](./jomission_fixation_v3/), [`jomission_fixation_v4/`](./jomission_fixation_v4/) (seed `2026` pre-execution theory & protocol archives).
- **Fixation-GLO v1:** [`paper/jomission_fixation_glo_v1/`](./jomission_fixation_glo_v1/) (superseded by `jomission_fixation_glo_v2_wx`).
