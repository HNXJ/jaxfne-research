# Collaborator Technical Package — Multiscale Propofol (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1`)

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**
**Prepared for:** Jason Sherfey, André Bastos, and Earl Miller Lab (upon owner approval)
**From:** HN (`HNXJ/jaxfne-research`)
**Baseline Engine:** Read-only `HNXJ/jaxfne@dev@c9d1c144e0b57539167d85e09bbaae2ac9e8a372`

---

## 1. Established Findings (Verified & Reproducible Now)
- **Exact PK conservation & bug repair:** Restoring volume-ratio factors ($V_j/V_i$) eliminated the concentration-coordinate mass-balance error (`2.03e-3 -> 3.23e-19 L/s` column-sum norm; `1677.2 -> 0.0245 mg` / `97.6% -> 0.058%` max mass-balance error).
- **Reconciled Soplata (2017) TC–RE:** Eliminated prototype `k3_p`/`v_t_re` bugs that caused spurious awake firing (`1.16 Hz` → canonical silent `0.0 Hz`; `10.5 Hz` alpha peak, `alpha_frac = 0.781` at `spm=2`).
- **Rigorous preservation of Liang (2015) negative result:** Permutation entropy remained flat across awake/LOC/recovery under all 5 controls (bandpass, embedding/sampling, noise sweep, and 2nd-order synaptic PSPs `0.939/0.945/0.932` raw).
- **Physical observation separation:** Kirchhoff-conserved thalamic dipoles (`net_current_nA == 0`) are strictly separated from cortical neural-mass dipole proxies inside spherical-leadfield scalp EEG (`Parseval error < 1e-13`).
- **Clean-room executable notebook & OED integration:** `notebooks/propofol_multiscale_workflow.ipynb` (read-only receipt inspection) executes cleanly from an isolated temp CWD (`scripts/verify_propofol_notebook.py`), and reusable Fisher OED ranks IV dosing protocols (`P1..P6`) using a reduced smooth proxy with zero duplicated infrastructure.

## 2. Exploratory Predictions (Literature-Constrained, NOT Primary-Data Fits)
- **Staged `NHP1` summary calibration & held-out `NHP2` check:** `NHP1` dev-seed optimization point estimate `tau_ratio = 1.998x` (8-seed `nhp1_calibrated_summary = 2.755 ± 0.538x`); strictly held-out `NHP2` 4-seed `M5` ablation `2.33 ± 0.52x` (`2.33–2.41x` across all ablations; 8-seed `nhp2_heldout_summary = 2.393 ± 0.481x`).
- **7-mechanism dissection:** Cortical $\mathrm{GABA_A}$ drives slowing (`30.57 -> 69.16 ms`); mean rate/slowing alone cannot distinguish dynamic TC feedback from matched-DC (`d_rate = +0.022 Hz`, `d_tau = +0.001`).
- **Open-loop biophysical TC vs matched-DC (`propofol_lane_a_audit_and_dynamic_tc_v1.json`):** Mean firing rate (`1.587` vs `1.586 Hz`) and `VAR(1)` slowing (`96.8` vs `96.1 ms`) are indistinguishable, whereas **Tort PAC Modulation Index is `1.73×` higher** with precomputed biophysical TC drive (`0.01247` vs `0.00722`).
- **Scalp EEG provenance separation:** Kirchhoff-conserved thalamic dipole power (`3.72e-23 V^2`) is **`3.70e8×` smaller** than cortical neural-mass proxy dipole power (`1.37e-14 V^2`), with Parseval error `4.36e-16`.
- **Reusable propofol IV protocol OED (`P1..P6`, reduced proxy):** `P4_repeated_pulsed` is the top single protocol (`logdet_F = 33.05`, `11.8×` better `lam_min` than `P1_single_bolus`), and `(P2_slow_infusion, P4_repeated_pulsed)` wins both D- and A-optimality (`36.17` / `0.0120`).
- **6 IV dosing protocols (`P1..P6`):** Matched-total-dose fast infusion yields `3.42×` higher peak $C_e$ than slow infusion (`P5/P2`); `P6` shows `t_LOC = 1.0 min` vs `t_ROC = 81.5 min` under propagated PK/PD uncertainty. *(No human clinical dosing or monkey-to-human translation claims.)*

## 3. Missing Empirical Evidence & Blocked Gates
- **Primary-data blocker (request item `J8` in traceability matrix):** Raw continuous macaque LFP/MUA/spikes, pump logs, per-session LOC/ROC timestamps, and plasma propofol assays are absent locally and unavailable publicly. See **`docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`** for the prioritized 7-item request.
- **Ready-to-run intake infrastructure:** `jomission/propofol_primary_data.py` enforces a strict firewall rejecting `"literature_summary"`, disjoint `session_id`/`animal_id` splits, and no mixed source classes; verified end-to-end on synthetic schema mock sessions.

## 4. Separate Five-Axis Assessment

| Axis | Assessment | Rationale |
|---|---|---|
| **Scientific validity** | **Strong (component) / Conditional (empirical)** | Exact conservation, canonical TC, strict OOS/firewall, honest negatives. |
| **Evidential strength** | **Moderate (literature-constrained)** | No primary macaque recordings yet; cross-paper summary pairing flagged explicitly. |
| **Established contribution** | **High diagnostic & engineering value** | Repaired 97.6% PK bug, awake TC bug, PE dissection, reusable OED & EEG provenance. |
| **Communication** | **Ready for owner review** | 5 clean figures, verified clean-CWD notebook, LaTeX update package, traceability matrix. |
| **Request coverage** | **Noncompensatory: 9 fulfilled (with `J7` exploratory-only), 1 preserved negative, 1 blocked on primary data (`J8` + empirical `J7`)** | See `TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`. |
