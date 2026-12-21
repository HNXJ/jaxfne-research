# Agent-Native Multiscale Modeling Workflow Guide (`WORKFLOW_GUIDE_AGENT_NATIVE_PROPOFOL`)

**Programme:** `SCI-PROPOFOL-MULTISCALE`
**Engine:** Read-only `HNXJ/jaxfne@dev@c9d1c144`
**Research Repo:** `HNXJ/jaxfne-research` (`_temp_propofol_oed_closure` off `dev@8b1a0afd`)

This guide allows any fresh researcher or agent — with zero hidden implementation context — to reproduce the complete multiscale propofol workflow using only public interfaces and documented receipts.

**Environment:** Python `>= 3.11` with `jax`, `numpy`, `scipy`, `matplotlib`, and `pytest`. Set `JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu` and `PYTHONPATH=<jaxfne_root>:<research_root>` for **every** command below.

---

## Step-by-Step Reproducible Pipeline

1. **Source Reconciliation & Canonical Reference:**
   - Read `docs/programme/REF_PROPOFOL_MULTISCALE_CANONICAL.md` (equations, units, parameter bounds, prototype bug audit, 7 competing hypotheses) and `docs/programme/TRACEABILITY_JASON_PROPOFOL_REQUESTS.md` (noncompensatory request matrix & dataset inventory).
2. **Component Qualification (PK/PD, Soplata TC–RE, Liang PE Dissection):**
   - Module: `jomission/propofol_multiscale.py` (reuses `jaxfne.multiscale.pkpd.{CompartmentPKParams, step_compartment_pk, hill_occupancy}`).
   - Command:
     ```bash
     PYTHONPATH=<jaxfne_root>:<research_root> python scripts/run_propofol_stage1_component_qual.py
     ```
   - Outputs: `results/propofol/propofol_stage1_component_qual_v1.json` (`~24s` CPU).
3. **Literature Targets & Primary-Data Firewall:**
   - Run `scripts/run_propofol_stage2_empirical_prep.py` -> `results/propofol/propofol_stage2_empirical_targets_v1.json`.
   - When authorized primary macaque data arrive (`docs/programme/DATA_REQUEST_ANDRE_PROPOFOL_V1.md`), pass validated `PrimaryMacaqueSession` bundles into `jomission/propofol_primary_data.py:run_staged_primary_calibration` (strictly rejects `"literature_summary"`).
4. **Staged Calibration, Held-Out Evaluation & 7-Mechanism Discrimination:**
   - `scripts/run_propofol_stage3_multiscale_calibration.py` (`~350s` CPU, `NHP1` fit / `NHP2` strictly held out).
   - `scripts/run_propofol_stage4_mechanistic_discrimination.py` (`~14s` CPU, linearized Jacobian + 7-mechanism ablations).
5. **Dynamic Biophysical TC–NMM, EEG Provenance & Propofol OED:**
   - `scripts/run_propofol_lane_a_audit_and_dynamic_tc.py` (compares coupled biophysical `10 TC + 10 RE` vs `matched_dc`/`static`/`NMM-only` on PAC, spectra, transients, coherence; qualifies `jaxfne.multiscale.observation` EEG vs LFP/CSD; ranks IV protocols `P1..P6` by D/E/A-optimality).
6. **IV Dosing Predictions, Figures & Clean-Room Notebook Verification:**
   - `scripts/run_propofol_stage5_dosing_predictions.py` (`~23s` CPU, hoisted `@jax.jit`+`vmap`).
   - `scripts/build_propofol_figures.py` and `scripts/build_propofol_fig5_lane_ac.py` -> `results/propofol/figures/fig1..fig5.png`.
   - `scripts/verify_propofol_notebook.py` (verifies read-only receipt inspection in `notebooks/propofol_multiscale_workflow.ipynb` from an isolated temp CWD; injects `REPO_ROOT_OVERRIDE`).

---

## Reusable Gaps Found Through Actual Execution (No Premature Core Edits)
1. **Concentration-coordinate PK builder helper:** Research prototypes easily omit $V_j/V_i$ factors when assembling `CompartmentPKParams.rate_matrix_per_s`; `make_macaque_pk_params_exact` in `jomission` solves this cleanly without altering core `jaxfne`.
2. **CWD-independent notebook harness:** `scripts/verify_propofol_notebook.py` enforces isolated-CWD execution in a shared namespace.
3. **Split-half Wishart null control for stochastic Fisher traces:** Implemented in `scripts/run_biophys_lane_b_symmetry_and_cov_audit.py` to separate real covariance-derivative information from finite-sample upward bias.

## Measured Resource & Intervention Summary
- **Total Propofol Stage 1–5 compute:** `~412s` CPU (`float64`, capped at 4 CPUs / 8 GiB via host resource-board wrapper `suite_lock.py`).
- **Human interventions required to unlock primary-data calibration (`J8`):** Authorized primary-data transfer from André Bastos / Earl Miller lab (`DATA_REQUEST_ANDRE_PROPOFOL_V1.md`).
