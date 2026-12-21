# Formal Primary-Data Calibration Specification (`SPEC_PROPOFOL_PRIMARY_CALIBRATION_V1`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`
**Status:** **READY FOR DATA INGRESS — BLOCKED ON AUTHORIZED PRIMARY MACAQUE RECORDINGS (`J8`, `J7` empirical)**
**Code Interface:** `jomission/propofol_primary_data.py`
**Empirical Firewall:** `"literature_summary"` is **hard-rejected**; `"synthetic_schema_test"` is strictly quarantined from empirical fitting claims. **No clinical dosing claims or monkey-to-human translation claims are permitted.**

---

## 1. Exact Primary-Data Inventory: Essential vs Optional Measurements

| Tier | Field / Modality | Column / Key | Units | Min Sampling | Status | Purpose / Degeneracy Broken |
|---|---|---|---|---|---|---|
| **Essential (Tier 1)** | Continuous IV pump infusion log | `infusion_mg_s` on `t_s` | `mg/s` vs `s` | <= 1 s | **Mandatory** | Exact mass-conserving PK input `u(t)` |
| **Essential (Tier 1)** | Animal weight & metadata | `animal_id`, `weight_kg`, `session_id` | `kg`, string IDs | per session | **Mandatory** | Allometric PK scaling + disjoint animal holdout |
| **Essential (Tier 1)** | Multi-area cortical firing rate / MUA | `firing_rate_hz` | `Hz` | >= 0.005 Hz (<= 200 s bins; prefer 1–10 s) | **Mandatory** | Cortical suppression curve & EC50/Hill-n |
| **Essential (Tier 1)** | Dynamical stability timescale (DeLASE / VAR(1)) | `tau_dom_ms` | `ms` | matched windows | **Mandatory** | GABA_A prolongation & slowing (`tau_slow_gain`) |
| **Essential (Tier 1)** | Behavioral LOC / ROC timestamps | `t_loc_s`, `t_roc_s` | `s` | event markers | **Mandatory** | Independent state-transition validation |
| **Essential (Tier 1)** | Observation uncertainty | `obs_rate_sd_hz`, `obs_tau_sd_ms` | `Hz`, `ms` | positive finite | **Mandatory** | Proper weighted least-squares & Fisher scaling |
| **Essential (Tier 1)** | Disjoint holdout split | `train_sessions`, `heldout_sessions` | disjoint `session_id` & `animal_id` | >= 1 held-out animal | **Mandatory** | Prevents session/animal leakage |
| **Essential (Tier 1)** | Data provenance tag | `data_source_class="authorized_primary"` | enum string | per session | **Mandatory** | Enforced by `validate_primary_session` |
| **Optional (Tier 2)** | Blood / plasma propofol assays | `plasma_conc_ug_ml` | `ug/mL` | sparse (5–15/session) | Optional | Breaks PK volume/clearance vs PD `EC50` degeneracy |
| **Optional (Tier 2)** | Laminar probe depth / U-probe coordinates | `laminar_depth_mm` | `mm` | per contact | Optional | Enables physical `A/m^3 -> V` laminar CSD fitting |
| **Optional (Tier 2)** | Simultaneous thalamic LFP/spikes (MD/VL/TRN) | `thalamic_lfp_or_rate` | `V` or `Hz` | >= 250 Hz | Optional | Directly separates `M5_closed_loop` from `M4_matched_dc` |
| **Optional (Tier 2)** | Putative E/I cell-type waveforms | `ei_class` | enum (`RS`/`FS`) | per unit | Optional | Breaks `w_ei`/`w_ii` vs `tau_slow_gain` trade-off |
| **Optional (Tier 2)** | Simultaneous scalp EEG | `scalp_eeg_V` | `V` | >= 250 Hz | Optional | Calibrates cortical proxy dipole scale (`A·m/mV`) |

---

## 2. Automated Coverage Gate (`validate_essential_vs_optional_coverage`)

The validator in `jomission/propofol_primary_data.py` checks every Essential (Tier 1) and Optional (Tier 2) field on a bundle of `(train_sessions, heldout_sessions)` and computes:

- `essential_coverage`: exact boolean map for all 8 Tier 1 requirements.
- `optional_coverage`: exact boolean map for the 5 Tier 2 degeneracy-breaking modalities.
- `ready_for_empirical_fit`: `True` **if and only if** every Tier 1 requirement passes **and** `data_source_class == "authorized_primary"`. For `"synthetic_schema_test"`, `ready_for_empirical_fit` is **guaranteed `False`**.

---

## 3. Five-Stage Calibration & Nested Model-Selection Protocol

Once authorized primary macaque recordings are transferred under `DATA_REQUEST_ANDRE_PROPOFOL_V1.md`:

1. **Stage P1 — PK Verification:** Fix mass-conserving 3-compartment matrix (`V_j/V_i` ratios intact, non-conservation norm `< 1e-12 L/s`). If `plasma_conc_ug_ml` is available, fit `(CL_1, V_1, k_12, k_21)` first; otherwise freeze allometrically scaled Schnider parameters and propagate ensemble uncertainty.
2. **Stage P2 — Awake Baseline Locking:** Fit awake baseline excitability `(i_drive_cort, w_ee)` to pre-infusion baseline windows (`t_s < t_infusion_start`), holding drug parameters (`ec50_ug_ml`, `hill_n`, `nmm_lambda_max_add`, `tau_slow_gain`, `k_e0_per_min`) fixed.
3. **Stage P3 — Staged PD/Cortical Fit & Identifiability:** Optimize `(ec50_ug_ml, nmm_lambda_max_add, tau_slow_gain, k_e0_per_min)` (plus `hill_n` if multi-protocol data are present, e.g., OED-preferred `P1_single_bolus + P2_slow_infusion` or `P4_repeated_pulsed + P6_steady_state_plus_recovery`) strictly on `train_sessions`. Report full local Fisher spectrum, condition number, and 1D profile-loss intervals.
4. **Stage P4 — Held-Out Animal & Nested Model Selection:** On strictly disjoint `heldout_sessions` (never used in Stages P1–P3), compare:
   - `M2_nmm_only` (no thalamic input),
   - `M4_matched_dc` (constant DC matched to mean TC drive),
   - `M4_phase_shuffled_tc` / `M4_spectrum_matched_iaaft` (PSD-matched surrogates),
   - `M4_open_loop_biophys_tc` (unidirectional autonomous Soplata TC–RE),
   - `M5_true_closed_loop` (bidirectional 8 ms delayed Soplata TC–RE ↔ 4-region NMM).
   Do **not** claim biophysical closed-loop superiority unless `M5_true_closed_loop` outperforms the simpler comparators on held-out sessions with 95% paired CIs excluding zero across the declared observable (firing rate, DeLASE timescale, alpha coherence, or PAC).
5. **Stage P5 — Empirically Constrained IV Dosing Predictions:** Propagate posterior/bootstrap parameter uncertainty through protocols `P1..P6`. Label all outputs strictly as *macaque model predictions*; **never** extrapolate to human clinical dosing.

---

## 4. Acceptance Criteria to Unblock `J8` and `J7 (empirical)`

Both `J8` and `J7 (empirical)` remain `BLOCKED_ON_PRIMARY_DATA` until ALL of the following pass:
1. `validate_essential_vs_optional_coverage` returns `ready_for_empirical_fit == True` on real authorized recordings.
2. Held-out animal calibration receipt is committed with SHA provenance, residual diagnostics, and Fisher/profile-loss intervals.
3. Nested model comparison (`M2` through `M5`) is archived verbatim, preserving all null/negative outcomes.
4. Independent non-writer reviewer audits provenance, firewall compliance, and non-clinical framing.
