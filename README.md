# JaxFNE-Research (Internal Package: `jomission`)

Mechanistic computational neuroscience research, cortical circuit models, formal proofs, simulations, and manuscripts built upon the frozen **JaxFNE** modeling library (`jaxfne==0.5.17` execution authority).

- **Repository:** `https://github.com/HNXJ/jaxfne-research` (formerly `HNXJ/jomission`)
- **Scientific Atlas & Dashboard:** `https://hnxj.github.io/jaxfne-research/`
- **Internal Python package:** `jomission` (retained for scientific continuity, sealed-artifact reproducibility, and pinned execution environments)
- **Canonical three-repository architecture:**
  - **`jaxfne`** — general-purpose mathematical, computational, and biophysical modeling toolbox
  - **`jaxfne-research`** — mechanistic neuroscience investigations, biological models, Lean 4 formalizations, experimental protocols, and manuscripts
  - **`jnwb`** — analysis of synthetic and experimental neuroscience data

> **Provenance & Epistemic Rule:** Simulation output is not empirical evidence for biological claims or for `JaxFNE` itself. All held-out and omission firewalls apply strictly as specified below. See [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md) for the OCMA-aligned multidimensional diagnostic evaluation (`V, E, C`, potential contribution, empirical fidelity, communication, publication readiness) and the audit of historical `>97` gate saturation.

---

## Scientific Programmes

1. **LANSA (v6)** (*Laminar Spectrolaminar Architecture*) — Forward-model, morphological, compartment-targeting, and signed-covariance account of spectrolaminar organization relative to Mendoza-Halliday et al. (2024) and Herrera et al. (2026), backed by 28 Lean 4.28.0 theorems (`T1–T14`, `formal/lansa_lean/`). **Established:** `9/9` cross-area positive correlations, `98.18%` independent-source power captured at 5,000 neurons (falsifying missing distant-source power). **Limitations / blockers:** local-column superficial theta inversion fails (`P11`), partial `P16`/`P18` baseline attribution (`~68–70%` explained by wiring); held on owner metadata & `main`/submission.
2. **LANSA-SCZ** (*Schizophrenia Interneuron Neuropathology*) — Separates marker-positive cell-density scaling from synaptic/functional efficacy under Mulvey et al. (2025) cortical constraints, backed by Lean 4.28.0 invariants (`formal/scz_lean/`). **Established:** `SCZ-M1–M4` 4-way discrimination and `SCZ-M3b` density×efficacy factorial (`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`). **Limitations / blockers:** `SCZ-M2b` dual AMPA+NMDA graded `NULL_OR_INCONCLUSIVE`; external validation (`SCZ-P0–P3`) data-blocked on human-downloaded `media-2.xlsx`.
3. **Fixation-GLO** (*Local–Global Oddball & Closed-Loop Fixation*) — Three-area conductance-based LIF hierarchy (`V1 → V4 → PFC`, `B8_A_GainMatched_DualSign`) aligned to Westerberg–Xiong et al. (2025, `PMC11741236`). **FROZEN at `2f8b1ac9` (owner-accepted).** **Established:** blind `CONF_SEEDS_8` `2×2 STD × Context` double dissociation (negative interaction `−2.053 Hz, p_sf = 0.0078`) and blind `PRED_CONF_SEEDS_8` Tier 2 predictions (`12/12` admissible, `5/6` confirmed). **Limitations / blockers:** `P3 = FAILED` (`V1 S − M = −0.147 Hz`), `P6/P8/P9 = PARTIAL`, `P10 = INCONCLUSIVE`, `P-D = UNCONFIRMED` (`p_Holm = 0.0625`), `U-2` superlinear residual (`oos_rmse = 2.014 Hz`), weak top-down feedback (`≤ 0.124 Hz`), `4/6` sloppy FIM directions; held on owner decision packet `D1–D4`. A bounded extension (`FIXATION-GLO-WX-CORRESP-V1`) is planned separately on fresh seeds.
4. **Fixation-OGLO** (*Blind Stimulus-Omission Extension*) — Canonical 12-condition omission paradigm (`AAAB/AXAB/AAXB/AAAX`, `BBBA/BXBA/BBXA/BBBX`, `RRRR/RXRR/RRXR/RRRX`). **Strict blind firewall active** (`empirical_omission_data_accessed = False`). **3-area prospective blind confirmation complete (`de7dcba5` spec, `OGLO_CONF_SEEDS_8 = [3027..3034]` permanently retired, `7/7` arms admissible):** `F1` (`fx = 0.0001, sel = +0.5264, O_fx = +1.525, O_del = +1.243 Hz`, `p_Holm = 0.0156`), `F2` (`p2 = +0.700, p3 = −0.547, p4 = +0.513, pooled = +0.222 Hz`, `p_Holm ≤ 0.0469`), `F3` (`LO_V1 = +1.734, LO_V4 = +3.899, LO_PFC = +6.424 Hz`, `p_Holm = 0.0234`), `F4` (all 7 ablation contrasts `8/8` unanimous `p_sf = 0.00781, q_BH = 0.00833`; discrete Holm floor at `m=7, n=8` is `7/128 = 0.05469`). **5-area Stage 0 (`dba0fbb9`) & Opus-revised Stage 1 (`4fce9318` spec, `OGLO5_DEV_SEEDS_8 = [4018..4025]`):** principal candidate **`A5_S1_A1_M1_FF2p5`** (`FEF→PFC: 2.8→2.5`) passes all admissibility (`p4 PFC E = 19.69 Hz`, U-shaped `17.99/11.89/13.39/19.69 Hz`, matched null `A2 = 19.19 Hz`); sensitivity `INH1p40` fails (`20.72 Hz`). **`5/6` primary contrasts clear `m = 6` Holm (`p_Holm = 0.04688 < 0.05`):** `A1−A2` `sel = +0.5827`, `PFC O_del = +3.116 / O_id = +1.017 Hz`, `FEF O_del = +1.275 Hz`, `A1−A4 sel = +0.0839`. Tempo-transfer falsifier (`A4: 800 ms SOA, f_osc = 1.00 Hz`) **did not trigger** (`sel = +0.4756, PFC O_del = +3.03 Hz`). **Open:** owner auth for `OGLO5_CONF_SEEDS_8` (`m ≤ 6`), empirical unblinding (`/mnt/f/nwb-omission`, locked), `D-OM-1..3`, input-entrained oscillator, manuscript & Lean 4 proofs.
5. **AGSDR** (*Adaptive GSDR*) — Statistical, stochastic, computational, and oscillatory-neurodynamic theory for integrating supervised and label-free auxiliary learning signals (`formal/agsdr_lean/`, `P0–P5e`). **Limitations:** `P5c–P5e` `0/5` Beat-All negative preserved; later CRN/checkpoint fix at `5da126c7`.
6. **Multiscale Propofol** (*Exploratory Draft*) — Merged through v2 (`eac4e01f`, peer lane); literature-constrained macaque model, non-clinical, blocked on primary data (`J8`/`J7` empirical unclosed).

---

## Manuscript & Paper List

Full catalog and archive index: [`paper/README.md`](paper/README.md) · Multidimensional evaluation: [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md)

> **Historical Score Notice:** Scores in the last column are **historical audit records pinned to their exact evaluation SHAs**, not current scientific quality estimates. Under OCMA's empirical PDF-only landmark calibration (`n = 63`, mean `87.5`, range `83–91`, `0/18 > 95`), the historical unanimous `>97` gate shows score saturation, compensatory inflation, and claim-narrowing inflation; it remains preserved as the owner rule pending explicit amendment.

| Programme | Directory | Current State & Frozen/Active SHA | Active Blockers / Holds | Historical 4-Reviewer Score (SHA-Pinned Only) |
| --- | --- | --- | --- | --- |
| **LANSA (v6)** | [`paper/jomission_lansa_v6/`](paper/jomission_lansa_v6/) | **FROZEN** (`a540020a`; verifier `b8d9aca7`) | Owner metadata, venue, `main` push | `99.25` (`99/99/100/99`) at `a540020a` |
| **LANSA-SCZ** | [`paper/jomission_scz/`](paper/jomission_scz/) | **QUALIFIED** (`4fb2dc60`; verifier `b8d9aca7`) | `media-2.xlsx` (`SCZ-P0–P3`), metadata, `main` push | `99.25` (`99/99/100/99`) at `4fb2dc60` |
| **Fixation-GLO** | [`paper/jomission_fixation_glo_v2_wx/`](paper/jomission_fixation_glo_v2_wx/) | **FROZEN** (`2f8b1ac9`; `25/25` SHA-256 manifest) | Owner decision packet `D1–D4` (metadata, venue, `main`) | *Unscored post-freeze* (stale pre-overhaul: `77.3` at `0eb0d40`) |
| **AGSDR** | [`paper/jomission_agsdr/`](paper/jomission_agsdr/) | **QUALIFIED** (`4fb2dc60`; fix `5da126c7`) | Owner metadata, venue, `main` push | `99.00` (`98/99/100/99`) at `4fb2dc60` |
| **Fixation-OGLO** | *(no manuscript yet)* | **3-Area Confirm v1 Complete (`de7dcba5`, retired) · 5-Area Stage 3 Schmitt-IOI Complete (`fedfd70a`, `4/4` admissible, `sel = +0.48/+0.36/+0.12`)** | Owner auth for `OGLO5_CONF_SEEDS_8` (`m ≤ 6`), `/mnt/f/nwb-omission`, `D-OM-1..3` | *N/A — milestone tracking only (no inferred numeric score)* |
| **Multiscale Propofol** | [`paper/jomission_propofol_multiscale/`](paper/jomission_propofol_multiscale/) | **Exploratory Draft v2** (`eac4e01f`) | Primary data (`J8`/`J7` empirical unclosed) | *Not scored under `>97` gate* |

Historical and frozen snapshots (`22` lineages, including frozen `jomission_lansa_v5`) are preserved verbatim in [`paper/_archive/`](paper/_archive/) for SHA-256 reproducibility; see [`paper/README.md`](paper/README.md).

---

## Repository Structure

```text
jaxfne-research/
  jomission/        Core research Python package (retained internal namespace)
    paradigm/       Authoritative oddball & omission trial geometry (531 + 500 ms / 500 + 500 ms)
    anatomy/        Chen et al. (2023) macaque cortical cell-type & laminar tensors
    laminar/        3D Rall-cable LFP/LSA operators, AdEx columns, Campbell & ephaptic modules
    fixation_boat/  Closed-loop visuomotor fixation & multi-area GLO hierarchy (B8_A frozen)
    fixation_oglo/  Blind 12-condition omission screening (Stages 0–2, disjoint seeds)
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
  tests/            Tiered pytest suites (`manifests/test_tiers.json`)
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

- **Project Policy & Stack:** [`AGENTS.md`](AGENTS.md), [`manifests/current_state.json`](manifests/current_state.json), [`manifests/todo.json`](manifests/todo.json), [`docs/PROGRAMME_COVERAGE_MATRIX.md`](docs/PROGRAMME_COVERAGE_MATRIX.md), [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md).
- **Branches:** Active verified development integrates onto `dev`; pushes to `main` and releases/publications require explicit per-SHA owner approval.
- **Preserved Holds:** Omission firewall (`Fixation-OGLO`), `OGLO5_CONF_SEEDS_8`, Fixation-GLO frozen seeds (`2018..2042`) & freeze (`2f8b1ac9`), Mulvey `media-2.xlsx` provenance check (no synthetic substitution), and immutable sealed files listed in [`manifests/sealed_artifacts.json`](manifests/sealed_artifacts.json).
