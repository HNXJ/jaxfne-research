# Autonomous Discovery Contests (`JDNA` Contests 2–4) — Specification (v1)

**Status:** `DESIGN_SPEC_READY` · **Date:** 2026-12-23  
**Engine:** pinned `jaxfne==0.5.18` (`jaxfne.jdna` + `jaxfne.experimental_hpc.fractal_jdna` watchlist on `jaxfne@dev@26153e68`)  
**Predecessor:** [`docs/subprojects/jdna-contest/README.md`](../subprojects/jdna-contest/README.md) (Contest 1: 266 B winner, 7/7 hidden seeds; exposed `d >= 8` Fano fluctuation blowup and inhibition-as-clock gaming)

---

## 1. Shared Anti-Gaming & Scientific Protocol (All Contests)

- **Open append-only ledger:** Every submission (JSON genome + SHA-256 + commit/author + note + parent genome) is public immediately upon test.
- **Public vs hidden evaluation:** `2` public development seeds + **`7` hash-derived hidden seeds** computed after contest close. Only top-3 finalists per contestant enter the hidden round.
- **Model diversity:** Heterogeneous autonomous swarm portfolio (Opus, Sonnet, Haiku, Gemini) using `jchat` for short progress pointers and `suite_lock.py` (`<= 4 GiB`, `<= 2 CPUs` per runner) for safe shared compute.
- **Mandatory scale-up gate (`d -> d + 2`):** Fixes Contest 1's `d >= 8` flaw — a genome must preserve calm rates **and** bounded group Fano factor (`FF < 8.0`) with paired `t >= 4.0` when grown two tree levels deeper (with local inhibition `rho = 0` or balanced `1/sqrt(N)` scaling).
- **Strict firewalls:** No empirical omission data (`/mnt/f/nwb-omission` locked), zero retired/locked seeds (`1377`, `2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`).

---

## 2. Contest Ladder (Progressive Complexity Toward Full Multi-Species Brain)

| Contest | Scientific Objective | Required Pass Gates (Noncompensatory) | Tie-Break Score |
| --- | --- | --- | --- |
| **Contest 2** | *Smallest Biophysical JDNA Genome Solving Distractor-Resistant `Fixation-DMS`* | Clean delay decoding `acc >= 0.70`, distractor `acc >= 0.45`, match/non-match `ROC-AUC >= 0.75` (shuffled `AUC ∈ [0.40, 0.60]`), calm rates `[1, 20] Hz`, `d -> d+2` `FF < 8.0` | Compact structural bytes → fewer numeric constants → earliest submission |
| **Contest 3** | *Smallest Biophysical JDNA Genome Reproducing Laminar Spectrolaminar Motif + 4-Modality (`MEG/EEG/LFP/SPK`) Pharmacology* | Positive `SL` motif correlation, Kirchhoff `< 1e-12`, Sarvas radial MEG null `< 1e-15`, `Propofol_High ΔE < -2 Hz`, **`Ketamine` subanesthetic > anesthetic disinhibition (`ΔE_sub > ΔE_anes`)** | Compact bytes → physics margin → earliest submission |
| **Contest 4** | *Smallest Multi-Region (`fractal_jdna` `region_levels`) JDNA Genome Across `Mouse → Macaque → Human`* | Simultaneous passing scores on `GLO + Blind OGLO + FourGLO + DMS` without task-specific oracle flags or trial resets, across all 3 decompressed species scaffolds (`jomission/integrated/jdna_species.py`) | Compact bytes → cross-species robustness → earliest submission |

---

## 3. Ready-to-Use Infrastructure
- `jomission/integrated/jdna_species.py`: `mouse`, `macaque`, `human` `PseudoGenome` compression/decompression + deterministic replay + `IntegratedColumnConfig` bridge.
- `jomission/integrated/{core,pharmacology,city_benchmarks}.py`: 4-modality forward stack (`SPK + LFP/CSD + EEG + MEG`) + composable `Propofol/Ketamine/ACh/DA` receptor engine.
- `jomission/fixation_hierarchy/`, `jomission/fixation_fourglo/`, `jomission/fixation_dms/`: unified 7-area task evaluators.
