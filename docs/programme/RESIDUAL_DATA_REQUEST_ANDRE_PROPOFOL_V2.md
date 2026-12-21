# Residual Primary-Data Request — Multiscale Propofol (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`
**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**
**Supersedes:** `DATA_REQUEST_ANDRE_PROPOFOL_V1.md` (shrunk from 7 items to **4 minimal residual items** after exhausting public repositories!)

---

## 1. Exact Priority-4 Closure Table

| Category | Exact Details |
|---|---|
| **Data acquired** | (1) `ABastos/Propofol-unconscious-NHP` (`0f758828`, **21 SUA + 21 DBS-cohort Coherence MATLAB v7.3 HDF5 files**, ~40 MB, `Mary` + `MrJones`). (2) `johntauber/propofol_sensory` (`6f232f1e`, MIT, 64 files: code/pickles/figs only). (3) Eisen et al. (2024) Zenodo `11167883` (`CC-BY-4.0`, 5,227 files / 1,884 `.pkl` outputs, 0 `.mat`). (4) `PMC8079153` & `PMC11161138` XML protocols. *Unavailable:* NeuroTycho `PF` host (`neurotycho.brain.riken.jp`, `134.160.174.77`) timed out on HTTP:80 & HTTPS:443 (`neurotycho.org/download/2014/...` -> `HTTP/2 404`). *Excluded:* DANDI `001285` (human EEG). |
| **Data qualified** | All 42 Bastos HDF5 files verified (`data_source_class="public_preprocessed_empirical"`, `dosing_schedule_provenance="session_metadata_schedule"`): 4-area `spike_rates` (`PFC, FEF, PPC, STG`, `421` bins × `5 s`, LOC-locked `-900..+1200 s`), `cx_coh_matrix` `(79, 42, 4, 4)` (`0.2..199.6 Hz`), plus per-session `drugStart`, `drugStart2`, `drugEnd`, `drugDose`, `drugDuration`, `LOC`, `ROC`. `Mary` (`6.6 kg`, `[0.58, 0.32] mg/kg/min` SUA; `[0.58, 0.34]` DBS cohort); `MrJones` (`13.0 kg`, `[0.285, 0.070]` first 5 / `[0.285, 0.085]` last 6 SUA). |
| **Calibration completed** | `results/propofol/propofol_empirical_calibration_v1.json`: **3 strict partitions** — Part A (`Mary → MrJones` zero-shot: `RMSE=2.233 Hz, r=0.713, R²=0.425`), Part B (`MrJones → Mary` zero-shot: `RMSE=2.318 Hz, r=0.771, R²=0.468`), Part C (70/30 within-animal chronological: `RMSE=2.160 Hz, r=0.876, R²=0.598`, **full Fisher rank `6/6`, `cond=25,764` — `84×` better than literature summary `2.17e6`**). 21-session coherence audit (`slow 0.5–4 Hz`: `0.100→0.195, Δ=+0.095±0.016`). Nested model comparison (`M2` vs `M4` vs `M5`) on held-out rates. 20-member session bootstrap + empirically constrained `P1..P6` IV dosing predictions (*lower-bound spread caveat*: under the bounded `maxfev=45` Powell budget, 4/6 parameters — `hill_n`, `i_drive_cort`, `reg_hetero`, `k_e0_per_min` — remained frozen at their point estimates, yielding zero-width `peak C_e` intervals; only `ec50_ug_ml` SD=`0.082` and `nmm_lambda_max_add` SD=`0.215` varied). |
| **Scientific claims supported** | (1) Mass-conserving PK + 4-region cortical NMM generalizes across unseen macaques (`r=0.713–0.771`) and held-out sessions (`r=0.876`) using `sessionInfo` stepped schedules. (2) Two concrete model defects diagnosed empirically: sigmoid silencing floor (`-3.9 dB` pred vs `-9.7..-11.0 dB` obs) and missing slow-wave synchrony (`+0.0007` pred vs `+0.095` obs coherence surge). (3) On cortical-only mean rates, `M2_nmm_only` (`LOC RMSE=1.489 Hz`) matches/slightly beats all thalamic models (`M5=1.570 Hz`), so closed-loop TC necessity is **not** established by cortical mean rates alone. |
| **Remaining unavailable measurements** | (1) Simultaneous **thalamic LFP/spikes** (MD/ILN/VPL) during propofol-only & DBS sessions. (2) **Measured continuous IV pump-flow logs** (actual time-varying delivery vs programmed `sessionInfo` stepped metadata). (3) **Raw unbinned continuous cortical LFP / laminar probe depth coordinates** (needed for physical `A/m³ → V` CSD & PAC fitting). (4) **Blood / plasma propofol concentration assays** (optional, breaks PK volume/clearance vs `EC50` degeneracy). |
| **Minimum necessary request to André** | **4 focused items (down from 7):** (R1) Simultaneous thalamic LFP/MUA paired with cortical arrays in a subset of sessions (breaks `M2`/`M4_dc` vs `M5_closed_loop` degeneracy); (R2) Raw continuous pump-flow logs + exact animal weights per session (replaces `sessionInfo` stepped schedules); (R3) Raw continuous unbinned cortical LFP (with laminar depth coords if U-probe) for at least 2–3 representative sessions per animal (enables direct `PAC`, `DeLASE`, and physical CSD fitting); (R4) *(Optional)* Any sparse blood/plasma propofol assays collected during those sessions. |

---

## 2. v2 Residual-Driven Mechanistic Discovery Addendum
- **DBS timing audit across 21 coherence sessions:** `0/21` DBS trials in awake `[-900, -300] s` windows; first post-LOC DBS occurs at min `+561.9 s` (median `+695.8 s`). Slow-wave (`0.5–4 Hz`) coherence shift is `+0.0948` (full `[120, 900] s`) vs `+0.0947` (strictly pre-DBS), confirming pre-DBS propofol physiology.
- **Tonic `GABA_A` cortical silencing repair (`propofol_v2_mechanistic_discovery_v1.json`):** Closed the `-3.9 dB` v1 floor to `-9.66 dB` vs `-10.47 dB` observed (`R²`: Part A `0.425 → 0.619`, Part B `0.468 → 0.572`, Part C `0.598 → 0.757`).
- **Competing `M0–M4` ladder:** `M1` shared slow OU drive matches slow-wave magnitude (`+0.1078` vs `+0.0947`), while alpha-spindle `M3/M4` TC–RE improves firing-rate/joint fit (`M4` wins SSE `613.60`, AIC, pair RMSE `0.1113`; `M0` wins BIC `643.38`) without generating the `0.5–4 Hz` surge.
- **Converged `B=50` L-BFGS-B + 1D profile likelihood (`propofol_v2_bootstrap_and_dosing_v1.json`):** `50/50 (100%)` converged (`median_pg = 3.34e-7`); `ec50_ug_ml` identifiable (`PL95=[5.062, 5.552]`), `nmm_lambda_max_add` flat (`[0.050, 3.000]`) — proving firing-rate trajectories alone cannot separate tonic vs phasic `GABA_A` potentiation.
- **3-way decomposed `P1–P6` uncertainty:** PK/schedule (`±25%`) dominates `P1/P2/P4` (`98%/92%/63%`), parameter uncertainty dominates `P3/P5/P6` (`87%/91%/61%`), and structural `M0–M4` contributes `0–5%` (`3–5%` on `P3/P5/P6`).

## 3. Provenance & Ethical Holds
- Preprocessed empirical data (`public_preprocessed_empirical`) are **never** described as raw recordings.
- `sessionInfo` stepped dosing schedules (`session_metadata_schedule`) are **never** described as measured continuous pump-flow logs.
- No human clinical dosing recommendations or monkey-to-human translations are made.
