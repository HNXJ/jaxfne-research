# Primary Data Request — Macaque Propofol Multiscale Calibration (`DATA_REQUEST_ANDRE_PROPOFOL_V1`)

**To:** André Bastos, Jason Sherfey, and Earl Miller Lab (`ekmiller@mit.edu`)
**From:** HN (`HNXJ/jaxfne-research`)
**Purpose:** Replace literature-range constraints with session-level empirical calibration and validation for `SCI-PROPOFOL-MULTISCALE`.
**Firewall:** This document requests data only. No unpublished data have been accessed or assumed.

---

## Minimum Viable Request (Ordered by Scientific Impact)

| Priority | Item | Required Fields / Units | Why It Unlocks Identifiability |
|---|---|---|---|
| **P1** | **Continuous Infusion Logs & Bolus Timestamps** | Per-session time-series `(t_s, rate_mg_kg_min, bolus_mg_kg)`, drug concentration, pump start/stop/change events | Separates PK allometry/delay uncertainty ($k_{e0}, k_{12}, k_{21}$) from neural PD parameters (`EC50`, `n_H`). |
| **P2** | **Behavioral LOC / ROC Timestamps & Markers** | Per-session `t_LOC_s`, `t_ROC_s`, scoring criterion (eyelid, response to tone/puff, task accuracy), trial-by-trial performance | Directly constrains hysteresis between induction and recovery (`Stage 5` predictions). |
| **P3** | **Animal Metadata & Session Table** | `animal_id`, `sex`, `age_yr`, `weight_kg`, `session_id`, prior propofol exposure/interval, concurrent agents (if any) | Explains the 2–4× dose difference between `NHP1` (`0.58/0.32`) and `NHP2` (`0.285/0.075 mg/kg/min`). |
| **P4** | **Multi-Area Electrophysiology (LFP + MUA/Spikes)** | Continuous LFP (`fs >= 1000 Hz`, filter passband, reference scheme, units `uV` or `mV`) and spike times / MUA per area (`PFC, FEF, PPC, STG, TPT`, thalamus if available) | Replaces coarse band summaries with full cross-spectral, coherence, Granger, and DeLASE `VAR(1)` observables (`Stage 3` & `Stage 4`). |
| **P5** | **Recording Geometry & Laminar Coordinates** | Probe type (Utah 256-ch vs laminar U-probe 16-ch), area assignments, contact spacing (`um`), estimated cortical depth / layer (`L2/3, L4, L5/6`) | Constrains the laminar CSD/LFP forward operator and regional heterogeneity hypothesis (`H6`). |
| **P6** | **Plasma / Effect-Site Propofol Assays** *(if collected)* | `(t_s, C_plasma_ug_ml)`, assay method and LOQ | Directly decouples PK error from PD sensitivity (`EC50` vs `k_e0`). |
| **P7** | **Numeric Figure Summaries** *(fallback if raw transfer is delayed)* | Per-area DeLASE $\mathrm{Re}(\lambda)$ (`s^-1`), baseline/LOC PSD arrays, tone-puff decay constants, putative E/I waveform classes | Enables immediate quantitative calibration while NWB packaging proceeds. |

## Preferred Minimal File Format & Access Boundaries
- **Preferred:** NWB 2.x (one file per session) with `processing/behavior` (LOC/ROC, infusion table) and `acquisition/LFP`, or paired Parquet/CSV metadata + HDF5/MAT arrays with explicit units.
- **Storage & Access:** Read-only institutional/restricted transfer only; raw files remain outside the public Git repository. Only anonymized derived summary receipts enter `jaxfne-research` with owner approval.
- **Explicit Scope:** Academic computational neuroscience calibration only; no clinical protocol or human translation claims.
