# Residual Primary-Data Request — Multiscale Propofol v8 (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`  
**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**  
**Package:** Document 3 of 3 — Residual Primary-Data Request & Traceability Brief  
**Companion Documents:** [Doc 1 of 3 — Executive Email Draft (`EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md`)](EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md) · [Doc 2 of 3 — Technical Package (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md`)](COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md) · [Traceability Matrix (`TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`)](TRACEABILITY_JASON_PROPOFOL_REQUESTS.md)  
**Baseline:** `HNXJ/jaxfne-research@dev` (`v8 @ 519fa1cf`, `v7 @ 092fcb32`, v8 spec `298ecf65`)  
**Supersedes:** `DATA_REQUEST_ANDRE_PROPOFOL_V1.md` (shrunk from 7 items to **4 minimal residual items** after exhausting public repositories)

---

## 1. Minimum Necessary Request (`R1–R4`)

| ID | Priority | Requested Measurement | Exact v8 Model Question Unlocked |
| --- | --- | --- | --- |
| **R1** | **Essential** | Simultaneous **thalamic LFP/MUA** (MD/ILN/VPL) paired with cortical arrays in a subset of sessions | Breaks the **open- vs. closed-loop TC–RE degeneracy**: on cortical-only coherence, `M5b` (closed-loop) and `M5a` (open-loop) are statistically indistinguishable (`Δ = +0.0035`, paired `t`-CI `[-0.00005, +0.0043]`, exact `p_sf = 0.09375`). |
| **R2** | **Essential** | **Raw continuous IV pump-flow logs** + exact session animal body weights | Replaces `sessionInfo` stepped metadata schedules; resolves the structural **`k_e0` ridge** (`0.05` vs `0.456 min⁻¹`), tests allometric scaling (`b = 0.50`, `M→J = 1.531`, `J→M = 7.091`), and validates `P7b_dopt_6seg` predictions. |
| **R3** | **Essential** | **Raw continuous unbinned cortical LFP** (+ laminar depth coordinates if U-probe) for 2–3 representative sessions per animal | Enables physical `A/m³ → V` CSD/spectrolaminar coupling, single-trial phase-amplitude coupling (PAC), `DeLASE` dynamics, and awake baseline validation without 5 s bin aggregation. |
| **R4** | *Optional* | Sparse **blood/plasma propofol concentration assays** collected during those sessions | Breaks PK volume/clearance vs `EC50` degeneracy (`3.82 vs 3.30 µg/mL` at `b = 0.50`) independently of body-weight allometry. |

---

## 2. Public Data Acquired & Current v8 Closure Table

| Category | Exact Status & Provenance |
| --- | --- |
| **Data acquired (public)** | (1) `ABastos/Propofol-unconscious-NHP` (`0f758828`, **21 SUA + 21 DBS-cohort Coherence MATLAB v7.3 HDF5 files**, ~40 MB, `Mary` + `MrJones`). (2) `johntauber/propofol_sensory` (`6f232f1e`, MIT, 64 files: code/pickles/figs only). (3) Eisen et al. (2024) Zenodo `11167883` (`CC-BY-4.0`, code/submitit `.pkl` outputs, 0 `.mat`). (4) `PMC8079153` & `PMC11161138` XML protocols. *Unavailable:* NeuroTycho `PF` host timed out (`HTTP/2 404` on main mirror). *Excluded:* DANDI `001285` (human EEG). |
| **Data qualified** | All 42 Bastos HDF5 files verified (`public_preprocessed_empirical`, `session_metadata_schedule`): 4-area `spike_rates` (`421` bins × `5 s`, LOC-locked `-900..+1200 s`), `cx_coh_matrix` `(79, 42, 4, 4)` (`0.2..199.6 Hz`), plus per-session `drugStart`, `drugStart2`, `drugEnd`, `drugDose`, `drugDuration`, `LOC`, `ROC`. **Area ordering harmonized:** `10/21` Mary coherence files transposed (`[vlPFC, FEF, 7b, CPB]` vs `[vlPFC, FEF, CPB, 7b]`). **Recovery gap:** `0/21` sessions include ROC/drug-offset within `[-900, +1200] s`. |
| **Computational verification (complete)** | Augmented `(K+3)×(K+3)` PK mass balance `1.56e-15` (`30 s`); `GH-15` vs `GH-31` `3.30e-5 Hz`; v7 `M3` paired-Brownian SDE mean `6.09e-5`; v8 `M5b` paired-Brownian SDE mean `6.27e-4` (max `1.02e-3`); matched-PRNG zero-drive nulls exact `0.00e+00`; Kirchhoff thalamic dipole `net_current_nA == 0` & Parseval error `< 1e-13`. |
| **Empirical correspondence (v8)** | Train-only `F_local = 2.068` + NB silence (`3.144`, `96.0%` train / `93.0%` held-out LOC nonstationary). Endogenous TC–RE rebound (`α_T = 1.25`, `f_d = 1.62 Hz`, `Q_LOC = 1.21`, white noise only) reproduces held-out bandpass peak (`emp: 1.80 Hz, R_bp = 1.199`): `M5a` (`RMSE = 0.0122, R_bp = 1.159, r_sw = +0.752`) and `M5b` (`0.0158, 1.141, +0.753`). Causal awake anchoring + allometry `b = 0.50` lowers `M→J` (`3.111 → 1.531`) and `J→M` (`11.723 → 7.091`, `EC50: 3.82 vs 3.30 µg/mL`); `+1-scalar EC50` gives `1.347 / 5.514`. |
| **Mechanistic identification & OED (v8)** | Purely cortical E–adaptation (`M4`, no shared thalamic drive) fails (`0.1101, ΔSW = -0.0118`). `M5b` vs `M5a` remains degenerate on cortical-only coherence (`p_sf = 0.09375`). Robust D-optimal `P7b_dopt_6seg` (`[0.373, 0.008, 0.213, 0.087, 0.330, 0.330] mg/kg/min`, `B = 30` CI `[-15.19, -13.54] dB`) wins **both** `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, mean `16.74`) inside `INTERPOLATION` on both (`train_ce_p95 = 5.63 µg/mL`). |
| **Remaining blocker** | **`R1–R4`** above — sole empirical blocker preventing closure of `J7`/`J8` in `TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`. |

---

## 3. Provenance & Ethical Holds
- Preprocessed empirical data (`public_preprocessed_empirical`) are **never** described as raw recordings.
- `sessionInfo` stepped dosing schedules (`session_metadata_schedule`) are **never** described as measured continuous pump-flow logs.
- No human clinical dosing recommendations or monkey-to-human translations are made.
- Preserved negative results: Liang (2015) permutation entropy flat across 5 controls; `M4` cortical-only failure; `M2` adapt-only collapse (`ΔSW = -0.0105`); single-seed `1.73×` PAC non-replication across 5 seeds; `M5b` vs `M5a` cortical-only degeneracy (`p_sf = 0.09375`).
