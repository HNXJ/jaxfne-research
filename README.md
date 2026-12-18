# JaxFNE-Research (Internal Package: `jomission`)

Mechanistic computational neuroscience research, cortical circuit models, formal proofs, simulations, and manuscripts built upon the frozen **JaxFNE** modeling library (`jaxfne==0.5.17` execution authority).

- **Repository:** `https://github.com/HNXJ/jaxfne-research` (formerly `HNXJ/jomission`)
- **Scientific Atlas & Dashboard:** `https://hnxj.github.io/jaxfne-research/`
- **Internal Python package:** `jomission` (retained for scientific continuity, sealed-artifact reproducibility, and pinned execution environments)
- **Canonical three-repository architecture:**
  - **`jaxfne`** — general-purpose mathematical, computational, and biophysical modeling toolbox
  - **`jaxfne-research`** — mechanistic neuroscience investigations, biological models, Lean 4 formalizations, experimental protocols, and manuscripts
  - **`jnwb`** — analysis of synthetic and experimental neuroscience data

> **Provenance & Epistemic Rule:** Simulation output is not empirical evidence for biological claims or for `JaxFNE` itself. All held-out and omission firewalls apply strictly as specified below.

---

## Scientific Programmes

1. **LANSA** (*Laminar Spectrolaminar Architecture*) — Investigates how cortical cytoarchitecture (density, cell-type composition, apical morphology, compartment targeting) and collective current covariance generate and modulate extracellular spectrolaminar organization relative to Mendoza-Halliday et al. (2024) and Herrera et al. (2026), anchored by finite Line-Source Approximation (`O1_LSA_excl0.030`) and machine-checked Lean 4 theorems (`formal/lansa_lean/`).
2. **LANSA-SCZ** (*Schizophrenia Interneuron Neuropathology*) — Separates marker-positive cell-density scaling from synaptic/functional scaling under Mulvey et al. (2025) cortical constraints (`SPEC_LANSA_SCZ_P0_P3.md`, `SCZ-P0–P2` data-blocked on human-downloaded `media-2.xlsx`), backed by Lean 4.28.0 invariants (`formal/scz_lean/`) and completed spiking GPU mechanistic studies (`SCZ-H0–H3`, `SCZ-M1–M4` `DISCRIMINATED_4WAY`, `SCZ-M3b` `MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`).
3. **Fixation-GLO** (*Closed-Loop Visual Fixation & Local–Global Oddball*) — Evaluates hierarchical sequence-context sensitivity, extragranular feedback, and visuomotor fixation control across a three-area spiking cortical network (`V1 → V4 → FEF/PFC`) aligned to Westerberg–Xiong et al. (2025). Held-out `seed 2026` remains locked.
4. **Fixation-OGLO** (*Omission Paradigm Extension*) — Prospective extension of `Fixation-GLO` to stimulus-omission dynamics (`AXAB`/`AAXB`/`AAAX` etc.). Remains locked behind explicit owner acceptance of `Fixation-GLO` and the omission firewall.
5. **AGSDR** (*Adaptive GSDR*) — Statistical, stochastic ($\operatorname{tr}(H\Sigma_G)$, temporal autocovariance), computational (two-timescale $K_R(t)$ allocation), and oscillatory-neurodynamic theory for integrating supervised and label-free auxiliary learning signals, backed by 41 machine-checked Lean 4.28.0 theorems (**T1–T25**, `formal/agsdr_lean/`) and ANN/LIF SNN experiments (`P0–P5a`).

---

## Manuscript & Paper List

Full catalog and archive index: [`paper/README.md`](paper/README.md)

| Programme | Directory | Current Title | Status |
| --- | --- | --- | --- |
| **LANSA** | [`paper/jomission_lansa_v5/`](paper/jomission_lansa_v5/) | *Emergence of Cortical Spectrolaminar Organization from Cortical Architecture and Collective Dynamics* | **Frozen (`94/100`)** |
| **LANSA** (Ref.) | [`paper/jomission_lansa_v4_herrera/`](paper/jomission_lansa_v4_herrera/) | *Spectrolaminar Emergence in Rate-Matched 3D Macaque--Allen V1 Circuitry: Geometry-Weighted Transmembrane Current Covariance and Collective Modes* | **Frozen reference** |
| **LANSA-SCZ** | [`paper/jomission_scz/`](paper/jomission_scz/) | *LANSA-SCZ: Laminar-Spectral Dissection of Interneuron Density, Synaptic Efficacy, and NMDAR Mechanisms in Schizophrenia* | **Active (`SCZ-H0–H3`, `M1–M4`, `M3b` integrated; `P0–P3` data-blocked on `media-2.xlsx`)** |
| **Fixation-GLO** | [`paper/jomission_fixation_glo_v2_wx/`](paper/jomission_fixation_glo_v2_wx/) | *Emergent Hierarchical Sequence Context, Extragranular Feedback, and Closed-Loop Active Fixation in a Three-Area Spiking Cortical Network* | **Active (`83/100`)** |
| **AGSDR** | [`paper/jomission_agsdr/`](paper/jomission_agsdr/) | *Adaptive GSDR: Statistical, Stochastic and Oscillatory Principles of Supervised–Unsupervised Learning* | **Active (`80/100`, `P0–P5a` verified)** |

Historical snapshots (`jomission_lansa`, `jomission_lansa_v2*`, `jomission_lansa_v3_herrera`, `jomission_fixation_v1..v4`, `jomission_fixation_glo_v1`) are preserved verbatim in `paper/` for SHA-256 checksum reproducibility; see [`paper/README.md`](paper/README.md).

---

## Repository Structure

```text
jaxfne-research/
  jomission/        Core research Python package (retained internal namespace)
    paradigm/       Authoritative oddball & omission trial geometry (531 + 500 ms / 500 + 500 ms)
    anatomy/        Chen et al. (2023) macaque cortical cell-type & laminar tensors
    laminar/        3D Rall-cable LFP/LSA operators, AdEx columns, Campbell & ephaptic modules
    fixation_boat/  Closed-loop visuomotor fixation & multi-area GLO hierarchy
    agsdr_theory.py AGSDR online statistics, adaptive K_R(t), and oscillatory controllers
    lansa_scz.py    Mulvey et al. (2025) meta-analysis & 7-arm PFC SCZ pipeline
    harness/        Manifest, gate, lineage, and sealed-artifact verification
    visual/         LGN quadrature DoG front-end
  formal/           Machine-checked Lean 4.28.0 + Mathlib proofs (`lansa_lean/`, `agsdr_lean/`, `fixation_glo_lean/`, `scz_lean/`)
  docs/             Programme specifications (`docs/programme/`), `PROGRAMME_COVERAGE_MATRIX.md`, `OPEN.md`
  manifests/        `current_state.json`, `todo.json`, `sealed_artifacts.json`, `lineage_registry.json`
  paper/            Manuscript LaTeX/PDF directories & canonical paper index (`paper/README.md`)
  results/          Tracked JSON receipts and summary figures (protected under lineage & seal guards)
  scripts/          Experiment runners, manuscript figure builders, `project_check.py`, `build_pages.py`
  site-src/         GitHub Pages scientific atlas & dashboard sources
  tests/            Tiered pytest suites (`manifests/test_tiers.json`, 404+ Tier-0 tests)
```

---

## Install & Verification

```bash
pip install -e .[dev]
```

Run the workspace, manifest, lineage, and Tier-0 gate suite from the canonical checkout:

```bash
python scripts/project_check.py --offline
```

Use lower covering tiers per [`manifests/test_tiers.json`](manifests/test_tiers.json) rather than bare whole-tree `pytest` (Tier-3 simulation suites run only under an explicit authorizing entry in `manifests/todo.json`).

---

## Authoritative State & Governance

- **Project Policy & Stack:** [`AGENTS.md`](AGENTS.md), [`manifests/current_state.json`](manifests/current_state.json), [`manifests/todo.json`](manifests/todo.json), [`docs/PROGRAMME_COVERAGE_MATRIX.md`](docs/PROGRAMME_COVERAGE_MATRIX.md).
- **Branches:** Active verified development integrates onto `dev`; pushes to `main` and releases/publications require explicit per-SHA owner approval.
- **Preserved Holds:** Omission firewall (`Fixation-OGLO`), Fixation held-out `seed 2026`, Mulvey `media-2.xlsx` provenance check (no synthetic substitution), and immutable sealed files listed in [`manifests/sealed_artifacts.json`](manifests/sealed_artifacts.json).
