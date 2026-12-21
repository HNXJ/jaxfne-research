# Public Macaque Propofol Dataset Inventory (`INVENTORY_PROPOFOL_PUBLIC_DATASETS_V1`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`
**Cache Directory (outside git):** `/mnt/f/propofol_public_data/`
**Provenance Rule:** Preprocessed empirical data are **never** labeled as raw recordings, and `sessionInfo` stepped infusion schedules are **never** labeled as measured continuous pump-flow logs.

---

## 1. Acquired Public Datasets

| Dataset | Source & Pin | License | Files & Size | Source Class | Dosing Provenance |
|---|---|---|---|---|---|
| **Bastos et al. (2021)** *eLife* 10:e60824 | `ABastos/Propofol-unconscious-NHP` (`0f758828`) | Repo: none declared (paper: CC-BY-4.0) | 21 SUA `.mat` + 21 Coherence `.mat` (`MATLAB v7.3 HDF5`, ~40 MB) | `public_preprocessed_empirical` | `session_metadata_schedule` (`drugDose`, `drugDuration`, `drugStart`, `drugStart2`, `drugEnd` inside every file) |
| **Tauber et al. (2024)** PMC11161138 | `johntauber/propofol_sensory` (`6f232f1e`) | MIT | 64 files (notebooks, freq pickles, figures; 0 `.mat`) | `code_and_summary_only` | Raw/LFP arrays available upon request only |
| **Eisen et al. (2024)** *Neuron* 112:2799 | Zenodo `11167883` (`ChaoticConsciousness-v1.0.0.zip`) | CC-BY-4.0 | 5,227 files (`27 MB`; 1,884 `.pkl` submitit results, 0 `.mat`) | `code_and_summary_only` | Reference code & Hydra multirun outputs (no raw LFP/spikes) |
| **Literature XML** | `PMC8079153` (Bastos 2021) + `PMC11161138` (Tauber 2024) | Open Access | 258 KB + 13 KB XML | Reference text | Verbatim protocol cross-check |

---

## 2. Exact Animal, Session & Dose Mapping (Verified from HDF5)

| Animal | Weight (kg, pub.) | SUA Sessions (propofol-only) | `drugDose` (mg/kg/min) | `drugDuration` (min) | Coherence Sessions (DBS cohort) |
|---|---|---|---|---|---|
| **Mary** | `6.6` | 10 (`20160809`–`20160916`) | `[0.58, 0.32]` (all 10) | `[30.0, 30.0]` | 10 (`20161229`–`20170203`; e.g., `[0.58, 0.34]`, `[15, 81]` min) |
| **MrJones** | `13.0` | 11 (`20160105`–`20160301`) | `[0.285, 0.070]` (first 5), `[0.285, 0.085]` (last 6) | `[30.0, 30.0]` | 11 (`20160412`–`20160601`) |

- **SUA array variables:** `spike_rates` (`1×4` cell array: `PFC`, `FEF`, `PPC`, `STG`, each `(421, n_units)` in `Hz` on `timevec_seconds = -900..+1200 s`, `5 s` integration window, puff/tone excluded, locked to `LOC = 0`), plus `drugStart`, `drugStart2`, `drugEnd`, `LOC`, `ROC`, and `sessionInfo`.
- **Coherence array variables:** `cx_coh_matrix` `(79, 42, 4, 4)` across `toi_coherence` (`-1170..+1170 s`, `30 s` steps) and log-spaced `freqaxis` (`0.2..199.6 Hz`, 42 bins), plus `trialInfo.dbs_*` and `sessionInfo`.

---

## 3. Priority 2 Registry Audit (Other Public Sources)

| Repository / Dataset | Status | Finding |
|---|---|---|
| **NeuroTycho (`anesthesia-and-sleep-task`, `PF`)** | **HOST UNREACHABLE** | 4 propofol 128-ch 1 kHz ECoG sessions listed (`Chibi 20120730PF/0802PF`, `George 20120731PF/0803PF`, nominal `5.2 mg/kg` IV bolus). Direct host `http(s)://neurotycho.brain.riken.jp/download/2014/...` (`134.160.174.77`) **timed out** on both HTTP:80 and HTTPS:443; `https://neurotycho.org/download/2014/...` returned **HTTP/2 404**. Zero files downloaded; no access controls bypassed. |
| **Figshare `26980630` (Xiong et al. 2024)** | Public metadata verified | `TFR_all.mat` (590.85 MB, `md5=fea31a7446464fa7456d76d55ff35da`): processed time-frequency representations only (no raw LFP/spikes). |
| **Zenodo `11168145` (Eisen DeLASE)** | Public metadata verified | `DeLASE-v1.0.0.zip` (17 KB): algorithm source code only. |
| **DANDI `001285` (Yousefi)** | **EXCLUDED** | Human (`Homo sapiens`, Purdon et al. 2013 PNAS) EEG dataset; excluded by macaque-only species firewall. |
| **Dryad / OSF / OpenNeuro APIs** | Audited | 0 additional open macaque propofol simultaneous thalamus + LFP + blood-assay datasets returned. |
