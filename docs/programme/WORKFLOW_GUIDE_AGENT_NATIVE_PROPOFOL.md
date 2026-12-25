# Agent-Native Multiscale Modeling Workflow Guide (`WORKFLOW_GUIDE_AGENT_NATIVE_PROPOFOL`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`
**Engine:** Installed `jaxfne>=0.5.19` (`HNXJ/jaxfne`, `v0.5.19@835f816a`, `main@2a361d86`; historical execution note: `c9d1c144`)
**Research Repo:** `HNXJ/jaxfne-research` (`dev`)

This guide allows any fresh researcher or agent — with zero hidden implementation context — to inspect archived evidence **or** execute full computational reproduction from scratch using only public interfaces and documented commands.

**Environment:** Python `>= 3.11` with `jax`, `numpy`, `scipy`, `matplotlib`, and `pytest`. Set `JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `PYTHONPATH=<jaxfne_root>:<research_root>` for **every** command below.

---

## Two Reproducibility Entry Points

| Mode | Entry Point | Reads Archived JSON? | Runtime | Purpose |
|---|---|---|---|---|
| **Rapid Evidence Inspection** | `notebooks/propofol_multiscale_workflow.ipynb` | Yes | `< 5 s` | Fast review of archived Stage 1–5 & Lane A/C receipts |
| **Full Computational Reproduction** | `scripts/run_propofol_full_reproduction.py` or `notebooks/propofol_full_reproduction.ipynb` | **No** (from scratch) | `~11–18 s` | Constructs models, simulates PK/TC/NMM/closed-loop/EEG, tests firewall & synthetic calibration, predicts IV protocols |

### Quick Commands (run from repository root)

1. **Rapid inspection notebook (isolated clean CWD):**
   ```bash
   python scripts/verify_propofol_notebook.py
   ```
2. **Full from-scratch reproduction script:**
   ```bash
   python scripts/run_propofol_full_reproduction.py --out-json ~/.cache/claude-tmp/propofol_repro_receipt.json
   ```
3. **Both rapid and full notebooks from isolated clean CWD:**
   ```bash
   python scripts/verify_propofol_notebook.py --full
   ```

---

## Full Research Pipeline (Stages 1–5 + Final Closure Controls)

1. **Canonical Reference & Noncompensatory Matrix:**
   - Read `docs/programme/REF_PROPOFOL_MULTISCALE_CANONICAL.md` and `docs/programme/TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`.
2. **Component Qualification (PK/PD, Soplata TC–RE, Liang PE Dissection):**
   - Module: `jomission/propofol_multiscale.py` (reuses `jaxfne.multiscale.pkpd.{CompartmentPKParams, step_compartment_pk, hill_occupancy}`).
   - Script: `scripts/run_propofol_stage1_component_qual.py` -> `results/propofol/propofol_stage1_component_qual_v1.json`.
3. **Empirical Target Prep & Primary-Data Firewall:**
   - Script: `scripts/run_propofol_stage2_empirical_prep.py` -> `results/propofol/propofol_stage2_empirical_targets_v1.json`.
   - Primary-data spec: `docs/programme/SPEC_PROPOFOL_PRIMARY_CALIBRATION_V1.md`.
   - Ingress: `jomission/propofol_primary_data.py` (`validate_primary_session`, `validate_essential_vs_optional_coverage`, `run_staged_primary_calibration`). Strictly rejects `"literature_summary"` and marks `"synthetic_schema_test"` as `ready_for_empirical_fit == False`.
4. **Staged Calibration, Held-Out Evaluation & 7-Mechanism Discrimination:**
   - `scripts/run_propofol_stage3_multiscale_calibration.py` (`NHP1` fit / `NHP2` strictly held out).
   - `scripts/run_propofol_stage4_mechanistic_discrimination.py` (linearized Jacobian + 7-mechanism ablations).
5. **Final Closure Controls (Closed-Loop, Surrogates, Pop-Size, EEG Audit) & OED:**
   - `scripts/run_propofol_lane_a_audit_and_dynamic_tc.py` (open-loop baseline & IV protocol OED ranking `P1..P6`).
   - `scripts/run_propofol_final_closure_controls.py` (5-seed true closed-loop `TC <-> NMM` vs exact replay, autonomous open-loop, FFT phase-shuffled, IAAFT, matched-DC, and NMM-only; `N_TC = N_RE in {10, 20, 50}`; exact EEG scale/depth/orientation/conductivity audit).
6. **IV Dosing Predictions & Figures:**
   - `scripts/run_propofol_stage5_dosing_predictions.py`.
   - `scripts/build_propofol_figures.py`, `scripts/build_propofol_fig5_lane_ac.py`, and `scripts/build_propofol_final_closure_figures.py`.

---

## Expected Invariants (Verified by Full Reproduction)

- `pk_exact_mass_conservation_lt_1e12`: exact PK `||(V^T A)_{1:}||_2 < 1e-12 L/s` (legacy matrix `> 1e-4`).
- `pk_rk4_vs_exp_lt_1e7`: max `|Delta C_e| < 1e-7 ug/mL`.
- `hill_grad_err_lt_1e14`: autodiff gradient error at `EC50` `< 1e-14`.
- `soplata_awake_silent`: `L1_clean` awake TC rate `< 1e-6 Hz` (`spm=2` peak in `8–14 Hz`).
- `closed_loop_replay_err_lt_1e12`: open-loop replay of closed-loop `s_ampa` matches `he` to `< 1e-12`.
- `phase_shuffle_amp_err_lt_1e12`: FFT phase-shuffled surrogate preserves exact amplitude spectrum to `< 1e-12`.
- `eeg_kirchhoff_exact_zero` & `eeg_parseval_err_lt_1e12`: conserved dipolar currents and Parseval-exact PSD.
- `firewall_rejects_literature_summary` & `synthetic_not_ready_for_empirical_fit`.

---

## Human Dependencies

- **Computational reproduction (Stages 1–5 + final controls):** **0 human dependencies** (fully automated, CPU `float64`).
- **Primary empirical calibration (`J8`, `J7` empirical):** **1 external dependency** — authorized session-level macaque data transfer (`docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`).
