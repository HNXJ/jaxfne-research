# Jomission handoff

Routing document. Values in the generated block come from the manifests and a
tier-0 test fails if they drift. When a manifest and a sealed result disagree,
STOP and surface both.

Startup (AGENTS.md): run `python scripts/project_check.py`, read
`manifests/current_state.json` and the next item in `manifests/todo.json`, open
only the artifacts it names, follow `jomission-gate-runner`. This page is for
routing and contradictions.

Latest handout (seal of `dev`, 2026-11-28): `docs/HANDOFF_2026-11-28.md`.

## Verify first

```bash
python scripts/project_check.py
```

It must end `PROJECT_CHECK_PASS`: workspace, tree, branch ancestry, remote over
SSH, JaxFNE identity, editable install, all manifests, tier-0 tests. Flags:
`--allow-dirty`, `--offline`, `--no-tests`.

## Objective

Generic cortical operation → functional recurrence → zero-tonic active basin →
propagation → T_R → functional hierarchy → Gen-2 freeze → blind omission.
Retired axes and interpretation rules: `docs/project-sources/SUBSTRATE_PROGRAM.md`.

## State

<!-- generated:state:begin (python -m jomission.harness.handoff) -->

### Authority

- scientific head: main `be0db96`
- execution: jaxfne 0.5.19 (`results/jaxfne_0519_migration.json`)
- program: Closeout program (owner 2026-09-19): empty the todo and problem stacks — harness closeout, context/pages overhaul, code overhaul, and the authorized SCI-EI-REGIME-1 diagnosis; the V2 chain and the coupled-background program are retired with recorded reasons

### Current state

- gate `V2_LOCAL_OPERATION` = **FAIL** (definition `manifests/gates/v2_local_operation.json`)
- stopped because: owner assessment 2026-09-19 accepted the terminal state at 100/100 and ordered the scientific program. SCI-EI-NATIVE-STATE-1 completed and sealed with verdict MIXED_STATE_MECHANISM (PV silence = DYNAMIC_RECRUITMENT_DEFICIT, VIP silence = INTRINSIC_STATE_VETO, SST hyperactivity = SST_STATE_ADVANTAGE; qualification status FAIL). Lineage classification accepted, final state reconciled; STOP for review; the STOP recorded here is superseded by next_authorized_task below; awaiting reviewer direction before downstream work beyond it

- V2.1: **FAIL** — `results/v21_lineage.json`
- V2.1b: **FAIL** — `results/v21b_lineage.json`
- E_TEMPORAL_IRREGULARITY: **PARTIAL** (component of V2.1b) — `results/v21b_isi_classes.json`
- E_RATE_HETEROGENEITY: **FAIL** (component of V2.1b) — `results/v21b_lineage.json`
- H5_PRIVATE_STOCHASTIC_DRIVE: **INSUFFICIENT_ALONE** (component of V2.1b) — `results/v21b_lineage.json`
- V2.1c_INTRINSIC_DESIGN: **INFEASIBLE** — `results/v21c_boundary.json`
- V2.1_COUPLED_BACKGROUND: **UNRESOLVED** — `results/v21_coupled_background.json`
- V2.1_PV_STATIONARITY: **FAIL** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_stationarity.json`
- V2.1_BACKGROUND: **FAIL** (evidence reads BKG_DESIGN_UNRESOLVED; held until a lineage that changes or explains the mechanism producing PV state dependence) — `results/v21_background_design_r2.json`
- V2.1_PV_PREDECESSOR: **UNRESOLVED** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_predecessor.json`
- V2.1_PV_MICROSTATE: **UNRESOLVED** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_microstate.json`
- V2.1_PV_M0_DECOMPOSITION: **PASS** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_m0_r2.json`
- V2.1_PV_M1_TRANSPLANT: **FAIL** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_m1.json`
- V2.1_PV_M2_PAIR_TRANSPLANT: **PASS** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_m2.json`
- PV_INTRINSIC_VU_PAIR_SUFFICIENT: **PASS** (component of V2.1_COUPLED_BACKGROUND) — `results/v21_pv_m2.json`
- WHOLE_SYSTEM_PROPAGATION: **UNRESOLVED** — `results/whole_system_causal_propagation.json`
- WHOLE_SYSTEM_PROPAGATION_HISTORICAL: **QUARANTINED** (component of WHOLE_SYSTEM_PROPAGATION) — `results/whole_system_causal_propagation.json`
- WHOLE_SYSTEM_PERIODIC_MODE: **PASS** — `results/whole_system_oscillator_comparison.json`
- WHOLE_SYSTEM_BURST_STRUCTURE: **UNRESOLVED** (component of WHOLE_SYSTEM_PERIODIC_MODE) — `results/whole_system_oscillator_comparison.json`
- WHOLE_SYSTEM_PERIOD_MEASURED: **PASS** (component of WHOLE_SYSTEM_PERIODIC_MODE) — `results/whole_system_oscillator_comparison.json`
- WHOLE_SYSTEM_PERIOD_HISTORICAL: **QUARANTINED** (component of WHOLE_SYSTEM_PERIOD_MEASURED) — `results/whole_system_oscillator_comparison.json`
- WHOLE_SYSTEM_INTRINSIC_GENERATOR: **PASS** — `results/whole_system_isolated_comparison.json`
- E_RATE_AND_PERIOD_ARE_ONE_DOF: **PASS** (component of WHOLE_SYSTEM_INTRINSIC_GENERATOR) — `results/whole_system_isolated_pop.json`
- INTERNEURON_RATE_REGIME: **FAIL** (component of WHOLE_SYSTEM_INTRINSIC_GENERATOR) — `results/whole_system_oscillator_single_area.json`
- EI_NATIVE_STATE: **FAIL** (component of INTERNEURON_RATE_REGIME) — `results/whole_system_ei_native_state.json`

### Latest evidence (observed, with receipts)

- SCI-LANSA-T8B: check 1 determinism: t8b_ref s1 under 11-way load is bitwise equal to the solo port run (no differing npz array) — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-T8B: check 2 synthetic checks pass on t8b_ref seeds 1-3 — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-T8B: check 3: all five required cells keep T8's sign on vlix — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-T8B: dflat r_gm change reproduced by per-unit gains: phi seed 1 = 1.0137 — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-T8B: rflat r_ab change only partly reproduced by per-unit gains: phi seed 1 = 0.372 — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-T8B: rrev within-depth band ratio G not reproduced by gains: residual e_G seed 1 = 5.507 — `1453925:results/laminar_e2/t8b_summary.json`
- SCI-LANSA-EPH-1: stage A gate passes: provenance clean, off s1-3 bitwise equal to t8b_ref, rec bitwise equal to off, no off stop state — `62b323e:results/laminar_e2/eph1_stage_a.json`
- SCI-LANSA-EPH-1: in vivo field check inside the band; D p99 — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: positive control: stop excess k = 0, p = 1.0 — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: positive control interval S upper bound (mean -0.0005, interval includes 0) — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: positive control interval M upper bound (mean -0.013, interval includes 0) — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: positive control interval D upper bound (mean -0.072, interval includes 0) — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: stage B STOP: positive control failed; stages C-F not run — `62b323e:results/laminar_e2/eph1_stage_b.json`
- SCI-LANSA-EPH-1: alpha 0 seed-1 smoke pair before any run: 7 of 10 declared onset windows show an excursion (limitation of recovery specificity) — `62b323e:docs/laminar_motif/SEAL_EPH1.md`
- OM-SPK-1: run time in seconds, from the start record — `ef60d0c3:results/omission_theory/om_spk1_pilot_seed8018.json`
- OM-SPK-1: cue_and_force d_A, one seed — `ef60d0c3:results/omission_theory/om_spk1_pilot_seed8018.json`
- OM-SPK-1: cue_and_force d_B, one seed — `ef60d0c3:results/omission_theory/om_spk1_pilot_seed8018.json`
- OM-SPK-1: force_only d_A, one seed — `ef60d0c3:results/omission_theory/om_spk1_pilot_seed8018.json`
- OM-SPK-1: force_only d_B, one seed — `ef60d0c3:results/omission_theory/om_spk1_pilot_seed8018.json`

### Next authorized task

- `SCI-LANSA-GEOM-R2` (OPEN): test whether an anatomically placed readout (fixed depths, fixed sigma) of unit spectra generated without any Y-informed parameter reproduces each held-out area's gamma depth profile (LOAO over 11 LANSA areas)
- stop: any pre-seal bitwise difference blocks the seal; a P0 motif failure is a result, not a reason to retune; any change of parameter or criterion is a new lineage

### Locked gates

- 

### Critical invariants

- `ONE_DELTA`, `PRE_EXECUTION_SEAL`, `NO_RETUNE_AFTER_RESULTS`, `DRIVE_ADDITIVITY`, `ESTIMATOR_METADATA`, `CONFIGURED_REALIZED_EXECUTED_EFFECTIVE`, `OMISSION_FIREWALL`, `SEALED_ARTIFACT_IMMUTABILITY`, `WORKSPACE_PROVENANCE`, `NATIVE_NOISE_DEFAULT`, `VISUALIZATION_CONTRACT` — definitions in `docs/project-sources/SUBSTRATE_PROGRAM.md`

### Open uncertainties

- E b_crit at I=0 lies below the linear rest-state instability (bistability); boundary shifts ~1e-5 with initial state, duration, dt → record only
- only single-parameter lognormal E dispersions were tested; joint or other-distribution intrinsic dispersion is untested and not authorized → record only
- low_sm2p0 VIP ~130 Hz exceeds the prospective VIP [1,80] band; the shot background is not class-generic → SCI-V21-BACKGROUND
- silent E cells escape the ISI gate but raise E rate-CV → SCI-V21-GATE-REPAIR
- VIP->E pathway (8400 edges) omitted from the V2.1 battery's recorded currents → record only
- PV single-cell threshold lies between F-table grid points at I=2.8; tonic derivation uses exact assays → record only
- HDP re-entry point unspecified beyond 'after the basin gate'; V2-ACTIVE-BASIN retired 2026-09-19, so the route is closed → record only
- shot parameters outside the sealed 9-cell family untested (no new brackets authorized) → SHOT_NOISE_BRACKETS retired
- whether SST-c/VIP-c single-cell bursting entrains E irregularity (secondary hypothesis) → record only
- cross-process float32 floor ~1e-4 on active-motif w/I means (rates exact) → record only
- Pages had no V2.1b/V2.1c entry; resolved 2026-09-19 by PUB-V21B-PAGES (V2.1b, ISI and V2.1c panels live on the activity page) → record only

<!-- generated:state:end -->

## Stage-1 review conditions and open stack (hand-written; home of each fact named)

- R1 to R6 (AGSDR stage 1): table in `checklist-score.md` ("Review conditions before stage 1"). Status 2026-11-05: R1, R2, R3 PARTIAL; R4 RECORDED; R5 RULED; R6 BLOCKED (viable-regime verdict ruled Q16; still needs selection rule OPEN-18/23, shortfall OPEN-33 (4 feasible vs 8 slots)).
- OPEN-25 evidence 2026-11-05: `docs/receipts/vip_drive_probe/summary.json` (VIABLE_BRANCH_ON_VIP_DRIVE_AXIS), accepted as the viable-regime verdict (Q16); amendment 4 (frozen VIP drive x2.25) in effect; stage 0 under it: `docs/receipts/agsdr_stage0_a4/summary.json` (4 of 24 feasible after H11).
- H07: ruled Q18 (term 4 >= 0.9 x canonical); H07 PASS 24 of 24; final hard-feasible set 4 of 24 under amendment 4 (`docs/receipts/agsdr_h07h11/h07_q18_summary.json`, OPEN-29).
- Problems, blockers, decision queue: `docs/OPEN.md`. Plan: `docs/PROGRESS_REVIEW_2026-11-05.md`. Score: `checklist-score.md`.

## Recent Sealed Milestones (`2026-12-07..14`)

- **`cl1-t3` Stage 1 (`eb315e6` / `b43222a`):** `STAGE1_FF_ENHANCEMENT_SUPPORTED` (`16 × 8 s`, `results/lansa_nulls/cl1_tier3_stage1/stage1_summary.json`).
- **`cl1-t3` Stage 2A (`1327309` / `bb8ba48`):** `STAGE2A_NO_SHIELDING_INTERACTION_NULL` (`results/lansa_nulls/cl1_tier3_stage2a/stage2a_summary.json`; `2 × 2` `A × C`, `i_som_s = 700 pA`, `I_log_G_FF p_holm = 1.0`, `I_DAI_MS p_holm = 1.0`, `sst_manipulation_ok = true`).
- **`cl1-t3` Stage 2B (`c7573b2` / `904bc61`):** `STAGE2B_FB_ATTENUATION_NO_DIPOLE_FLIP` (`results/lansa_nulls/cl1_tier3_stage2b/stage2b_summary.json`; `2 × 2` `A × B` at `C0`, `Delta_G_FB_ab = -0.21594 Hz/pA`, `Delta_DAI_SM_ab = -0.63636`, `p_holm = 0.0234375`, `Cos_Dipole_Flip_ab = +0.30345 > 0`, `m_soma_ampa_ok = true`, `gates.all_ok = true`). Completes `H_CL1_T3` Stage 1 + 2A + 2B (`OCMA` `2de0c1e`).
- **Goal stack & `task-pbtransfer` (`2026-12-07`):** Hamm ratified `P-01..P-06` into `artifacts/goal_stack.md` (`G-1..G-7`, preserving `Auth N0`, `Auth C`, `EPH-2`, `main`); `artifacts/JAXFNE_STACK_TRANSFER_2026-12-01.md` accepted byte-for-byte from `84ae3144` (`24` CS/EX rows + `O-1..O-9`).
- **Two-manuscript deep assessment, Fixation Boat zero-sim foundation & LANSA `v2` candidate (`2026-12-08`):** Assessed frozen LANSA `b34caa5` (**49/100** canonical final score: raw 9-dim sum 49.5/100 capped at 49/100 under `quality_rubric.md`) and Fixation Boat (Manuscript quality: **`NOT SCORABLE (N/A; 0% manuscript completion)`**; Programme Maturity: `26->42/100`) in `docs/manuscript_assessment/TWO_MANUSCRIPT_DEEP_ASSESSMENT_2026-12-08.md`; delivered Fixation Boat zero-sim foundation (`jomission/fixation_boat/{env,stats}.py`, `tests/test_fixation_boat_env.py`, `scripts/audit_fixation_boat_receipts.py`, `FIXATION_BOAT_CONSOLIDATED_FOUNDATIONS_AND_DECISIONS_2026-12-08.md`, `seed 2026` locked); built and mechanically verified separate LANSA `v2` candidate (`paper/_archive/jomission_lansa_v2/main.pdf`, `scripts/verify_lansa_v2_m3.py`, `tests/test_lansa_v2_candidate.py`) while preserving frozen `paper/_archive/jomission_lansa/main.pdf` (`abb150e5...`). Logged `OPEN-81..83` in `docs/OPEN.md`.
- **Chen et al. (2023) PREE+GDSS anatomical integration (`2026-12-08`):** Extracted all 143 macaque cortical regions from `mmc1–5.xlsx` (`CC BY 4.0`, `257/264` spatially assigned types) and `monkey_f001` (`n=1` provisional `S/M/D` ratios, `r=0.9634` vs 3-monkey `mmc5`) in `jomission/anatomy/chen2023.py` -> `results/anatomy/chen2023_summary.json`; audited LANSA/Fixation/JaxFNE scaffolds in `docs/anatomy/CHEN2023_ANATOMICAL_AUDIT_AND_REFINEMENTS_2026-12-08.md`; transferred `CC BY 4.0` population constraints to sibling repo `jaxfne/anatomy_chen2023.py`; integrated Figure 3 & `P-T4-1/P-SST-1/P-M-1` into `paper/_archive/jomission_lansa_v2/main.pdf` and Fixation Programme Maturity (`48/100`); logged `OPEN-84` and `CHEN2023-ANATOMY-INTEGRATION`.
- **Factorized 6-layer macaque architecture, prospective `H_CL1_T4` theory, `JaxFNE` 6L presets & Fixation `v1` candidate (`2026-12-08`):** Built 18 canonical (+4 `CONFLICT_7A` quarantined) 6L + `S/M/D` tensors with `FactorizedCorticalArchitecture` (`jomission/anatomy/macaque_tensor.py`) and zero-sim prospective proofs (`jomission/anatomy/prospective_analysis.py`: `Theorem T4-A` max `r_ab=0.2283 < 0.60`, `Theorem T4-B` `26` passing dipole configs, `P-SST-1` `38.36%` vs `7.16%` = `5.36x`, Fixation multi-area symmetry null `all_exact_zero=true`); added `JaxFNE` 6-layer macaque builders (`build_macaque_laminar_column`, `build_macaque_multi_area_columns`, `45 passed` without changing generic defaults); built Fixation pre-execution candidate `paper/_archive/jomission_fixation_v1/main.pdf` (`VERIFY_FIXATION_V1_PASS`, Programme Maturity `48->58/100`, `seed 2026` locked); refined `paper/_archive/jomission_lansa_v2/main.pdf` with Tables 1–2 (`VERIFY_LANSA_V2_M3_PASS`); logged `OPEN-85` and `CHEN2023-MACAQUE-ARCHITECTURE`.
- **Two-track peak checkpoint: `T4-A/B` scope audit, Fixation closed-loop theory & 4-item `OPEN-83` (`2026-12-08`):** Audited `T4-A` exact KKT cone (`0.2283` vs `0.8936` signed) vs `T4-B` finite search (`26/66`, coherent `0.6031->0.4905`) vs `H_CL1_T4` biological hypothesis (`DEEP_DIPOLE_MORPHOLOGY_EPHYS_CONSTRAINTS_2026-12-08.md`), quantified tensor uncertainty (`n=1 vs n=3` $r=0.9519$, CI `0.0665`, `V4 0.4068`), and upgraded `paper/_archive/jomission_lansa_v2/main.pdf` (`86.5/100`, `VERIFY_LANSA_V2_M3_PASS`). Derived Fixation closed-loop theory (`jomission/fixation_boat/theory.py`: `tau_max=0.8048s`, `rank=4`, Case 3 active probing `0%->100%`, `tau_e*=0.351s`, `MDE_80=0.166`, small-$n$ `FWER=0.090`), reduced `OPEN-83` to `D-FIX-1..4`, upgraded `paper/_archive/jomission_fixation_v1/main.pdf` (`Programme 58->66/100`, `VERIFY_FIXATION_V1_PASS`, `seed 2026` locked), exposed `jaxfne.anatomy_chen2023` outside `__all__` (`CONFLICT_7A` guard), and transferred to `OCMA-1` (`JOMISSION_PEAK_CHECKPOINT_TRANSFER_2026-12-08.md`).
- **GitHub Pages Scientific Atlas & Manuscript Companion (`2026-12-08`, DEPLOYED LIVE on `main @ ba541d0`):** Unified canonical `index.html` (`Dashboard` + live firewall-screened `project_status`) and 6 interactive sections (`LANSA`, `Anatomy`, `Circuitry`, `Biophysics`, `Fixation`, `Publications`) deployed live to `https://hnxj.github.io/jomission/index.html` (`pages.yml` `main` run `48203538207`, `LIVE_PAGES_QA_PASS`). Both unpublished manuscript PDFs (`MS-LANSA-V2`, `MS-FIXATION-V1`) are metadata-only (`hosted: false`, moved to owner-only Drive folder `1K9aXq3Ov0SHEdAcWYXKUR6cxZhlTbjXA`, incognito-blocked), while the 6 authorized companion PNGs live in `ReadOnly/jomission-atlas` (`1R5X1PxUkVj6Y26NL6dF7uZZ0RWdAQU-N`, `7/7` public targets HTTP 200 OK). Maintained naturally alongside LANSA and Fixation scientific progress (`OPEN-07`).
- **LANSA v2 & Fixation v1 Post-Deployment Scientific Advancement (`2026-12-08`, zero simulations, `seed 2026` locked):**
  - **Fixation v1 (`results/fixation_boat/fwer_and_noise_margins.json`, `confirmatory_inference_and_escape.json`):** Added exact/Monte Carlo paired sign-flip permutation + Holm (`evaluate_paired_sign_flip_holm`, `FWER = 0.0375 <= 0.05` vs bootstrap `0.085`; 2000-MC Clopper–Pearson 95% CIs across symmetric Gaussian `0.0515`, `t_3` `0.0505`, exchangeable `Beta(2,2)` `0.0460`, plus asymmetric `Exp(1)-1` negative control `0.1690`), noisy/saturated escape/FPT (`max_sigma_u_behavioral = 4.0 < max_sigma_u_rms = 12.0` Regime II gap), Theorem 7 (3-regime separation), and Figure 3 (`VERIFY_FIXATION_V1_PASS`).
  - **LANSA v2 (`results/anatomy/lansa_hierarchy_and_t4_bounds.json`, `lansa_t4_coherence_and_asymmetry.json`):** Proved Theorem `T4-A` deep-dipole bottleneck is universal across all `12` empirical targets (`0/12` pass `r_ab >= 0.60`, median `0.2234`, max `0.4491` in `V3`), derived exact coherence envelope $[r_{\min}, r_{\max}]$ and Kirchhoff-exact (`0.0 pA`) `arsinh` distributed-return asymmetry law (`1.384x -> 7.560x`, moderate `L_ap = 0.30 mm` peaking at `r_incoh = 0.5768` / `4/11` areas vs long-trunk correlation drop `0.3446`), and added Figure 5 (`VERIFY_LANSA_V2_M3_PASS`).
  - **Fixation v1 Learning, Survival & Inference (`results/fixation_boat/learning_survival_and_inference.json`, `jomission/fixation_boat/{confirmatory_inference,survival_and_boundedness,plasticity_learning}.py`):** Qualified design-based exchangeability (`Beta(0.5, 2.0)` FWER `0.0453` `[0.0354, 0.0571]`, noting CI compatibility is not proof) vs. asymmetric `Exp(1)-1` weak-null inflation across all 4 methods (`studentized_boot_t_holm` `0.0913` at `n=20`, `0.0680` at `n=40` vs. `0.1253-0.3533`); added right-censored KM survival & RMST (`RMST = 10.00 s -> 3.33 +/- 0.11 s` across `sigma_u = 0.5..16.0`) and 4-way boundedness separation (intrinsic linear `4.9985` / limit cycle `5.7363` vs. unboxed drift `11.5050` / box `10.0`); proved Theorem 8 two-sided eligibility window (`tau_e** = 0.5656 s`, `J_clean = 0.8732`, admissible `[0.1803, 0.7971] s`) and evaluated zero-sim `S1-S7` reduced plasticity (`S3/S4` `kp_eff = +0.2313`, `0.40` acquisition, with homeostatic cap `1.60` unengaged at `||W||_F = 0.9098`; `S2` drift `-0.0724`; `S5` 20 ms degradation `+0.0938`; `S6/S7` nulls `0.0000`); added Figure 4 (`VERIFY_FIXATION_V1_PASS`, independent critic `VERDICT: ACCEPT`). Held-out `seed 2026` untouched.
  - **LANSA v2 Attainability, Heterogeneity & Kirchhoff Non-Uniqueness (`results/anatomy/lansa_heterogeneity_and_coherence.json`, `jomission/anatomy/lansa_heterogeneity_and_coherence.py`):** Mapped 11-area coherence attainability under working bound `|xi|_req <= 0.40, xi < 0` (`4 INCOHERENT_PASS`, `2 PHYS_COHERENCE_PASS`: `PFC` `0.2367`, `8A` `0.3455`, `3 EXTREME_COHERENCE_ONLY`, `2 UNATTAINABLE`: `7A`, `V3`); ran 8-area heterogeneity OLS (`7A` quarantined per `OPEN-84`; `SST/PV` `r=-0.5610, p=0.1480`; `E` `r=0.1949, p=0.6438`; none significant at `alpha=0.05`) and 1-DOF sink-adaptation negative/null result (`4/11` unchanged); proved Kirchhoff non-uniqueness (`0.0 pA` residual, LFP potential `r=0.9873` & power `r=0.9044` vs. 1D CSD `r=0.6423`, gap `0.2621`); refined `F-T4-1..3` (`H_CL1_T4` held) and added Figure 6 (`VERIFY_LANSA_V2_M3_PASS`, independent critic `VERDICT: ACCEPT`).
  - **Fixation v1 Experimental Readiness & Single-Signature Package (`results/fixation_boat/experimental_readiness_and_plasticity_phase.json`, `jomission/fixation_boat/experimental_readiness.py`, `docs/subprojects/plasticity-boat/FIXATION_CONFIRMATORY_AUTHORIZATION_PACKAGE_2026-12-08.md`):** Proved Theorem 8 optimality (`J'(u*)=0`, `J''(u*)=-0.1079 < 0`) and separated raw gain peak (`0.04 s`, `kp_eff=0.6799`, acq `0.15`, occ `0.0293`) from behavioral acquisition/occupancy peak (`0.80 s`, `0.95` / `0.2013`) and trace optimum (`0.5656 s`) under cross-episode ITI bleed-through; mapped `5x6` `(tau_loop, tau_e)` phase diagram (`F-FIX-PHASE-1..3`); qualified engaged homeostasis at `eta=0.80` (`H2` cap `0.60`: `17.73%` engagement, acq `0.05 -> 0.65`, occ `0.0030 -> 0.1073` vs `H3` `0.15` over-tight `0.00`); proved Theorem 9 FHB vs UUB vs GAS across `T=10..200 s` (`GAS` `2.48e-77`, `UUB` `5.71->5.74`, `FHB` drift `1.28->31.68` & weak exp `0.12->749.38`); consolidated `OPEN-83` into a single-signature 3-stage path (`Stage 0 -> Stage 1 -> Stage 2`, `seed 2026` locked); added Figure 5 (`VERIFY_FIXATION_V1_PASS`, fresh critic `18427f38...` `VERDICT: ACCEPT`).
  - **LANSA v2 Identifiability & Joint Constraint Funnel (`results/anatomy/lansa_identifiability_and_constraints.json`, `jomission/anatomy/lansa_identifiability_and_constraints.py`):** Proved Kirchhoff-LFP SVD/Laplacian non-identifiability on `H_0` (`kappa(A_LFP)=535.82` vs `19-D` `kappa(A_CSD)=14.86`, `36.06x` ratio; `4.11x` CSD-to-LFP quadrupolar discrimination gain at `Delta z = 0.06 mm`); evaluated non-circular joint constraint funnel (`1512 -> 24 -> 24 -> 24 -> 4`); separated mathematical attainability (`9/11` at `|xi|<=1.0`) from physiological plausibility (`6/11` at `|xi|<=0.40`; `4/11` incoherent) while preserving negative `1-DOF` sink-only (`4/11`) and `8-area` heterogeneity results; added Figure 7 (`VERIFY_LANSA_V2_M3_PASS`, fresh critic `3150c412...` `VERDICT: ACCEPT`). Shortest Paper-1 path: owner `OPEN-81` sign-off + stage-13 metadata (zero additional sims).
  - **LANSA v2 Publication Qualification & `OPEN-81` Package (`results/anatomy/lansa_noise_and_identifiability.json`, `docs/laminar_motif/LANSA_V2_OPEN81_OWNER_REVIEW_PACKAGE_2026-12-09.md`):** Separated exact algebraic sub-grid non-identifiability (`dim ker = 19`, silent unit current `||K_LFP I||_2 = 1.54e-15`) from full-rank numerical ill-conditioning (`kappa = 535.82`, `nullspace_dim = 0`), qualified propagated LFP noise (`Sigma_CSD = D_2 Sigma_Phi D_2^T`; whitened DPI `<= 1.0` everywhere, unwhitened crossover `ell_c* = 0.2005 mm`), formalized the epistemic constraint taxonomy (`Table 3`), updated Figure 7 and `paper/_archive/jomission_lansa_v2/main.pdf` (sha256 `16e2677d...`), passed `VERIFY_LANSA_V2_M3_PASS` and fresh critic `b04b7a45...` (`REVISE -> ACCEPT`).
  - **Fixation Stage 0 Development Calibration (`results/fixation_boat/dev_calibration_r1_r4_and_v1.json`, `scripts/run_fixation_dev_calibration.py`, `JaxFNE 0.5.13` `8e601272`, `seed 2025` ONLY):** Retired `dev100` (`g_d=24.0`, `250/325 Hz` saturation) in favor of calibrated `g_d* = 2.0` (`R1-R4` PASS, `V0/V1` recorded, `P1` `20/20` vs `N1` `0/20`, steady `42.79 s/ep` on GPU -> `~1.90 h` per 8-arm stage), added Figure 6 (`paper/_archive/jomission_fixation_v1/main.pdf`), passed `VERIFY_FIXATION_V1_PASS` and fresh critic `416a311a...` (`REVISE -> ACCEPT`). Held-out `seed 2026` remains locked awaiting `OPEN-83` (`D-FIX-1..4`).
  - **LANSA v2 Final Manuscript & Programmatic Supplement (`paper/_archive/jomission_lansa_v2/main.pdf` [13 pp., sha256 `41d535be...`] + `supplement.pdf` [3 pp., sha256 `8babc06f...`], `scripts/build_lansa_v2_supplement.py`):** Sharpened exact sub-grid non-identifiability (`dim ker=19`) vs. ill-conditioning (`kappa=535.82`), covariance-aware DPI (`<= 1.0`, `ell_c*=0.2005 mm`), Table 3 epistemic separation, and Supplementary Notes S1-S2 / Tables S1-S4; passed `VERIFY_LANSA_V2_M3_PASS` and fresh critic `7345c98b...` (`VERDICT: ACCEPT`).
  - **Fixation Stage 1 Spiking Qualification (`results/fixation_boat/stage1_dev_qualification_2025.json`, `scripts/run_fixation_stage1_dev_qualification.py`, `JaxFNE 0.5.13` `8e601272`, `seed 2025` ONLY):** Bit-identical JIT LIF (`max_spike_diff=0`, `~1.55 s/10s-ep`); Stage 1a (`k_v=0.0`, `783.0 s` GPU) diagnosed omitted `-k_v v_t` damping (`S4` `acq=0.10, sust=0.00`); Stage 1b (`k_v=1.2`, `eta=4.50`, `854.14 s` GPU, `10.0 s` eval) separated `P1` (`acq=1.00, sust=1.00, occ=0.306, RMST=10.00 s`), `N1` (`0.00`), `S4` (`kp_eff=+0.6259, cap=0.066, acq=0.50, sust=0.40, occ=0.111, esc|acq=0.20, RMST=4.311 s`, `p_holm=0.0189..0.0235` vs `S1/S2/S7`, `0.1004` vs `S3/S5/S6`), `S3` overshoot (`+1.9617, sust=0.25`), `S5` (`0.10`), `S6` (`0.10`), `S7` (`0.00`), and `Case3_active_probe` (`acq=0.05`); added Figure 7 (`V2` raster), passed `VERIFY_FIXATION_V1_PASS` and fresh critic `fe0ac83f...` (`VERDICT: ACCEPT`). Held-out `seed 2026` stays locked under `D-FIX-4`.
  - **Fixation Stage 1 Mechanistic Dissection & JaxFNE `jchat` (`results/fixation_boat/stage1_mechanistic_dissection_2025.json`, `1,887.57 s` GPU, `seed 2025` ONLY):** Dissected `S4` vs `S3`: `S3` develops `2.76x` larger rotational curl (`1.081` vs `0.391`), `30.8%` actuator clipping (vs `0.78%`), and `30.9%` firing `>100 Hz` (vs `0%`); scaling `S3` down to `S4`'s gain fails (`sust=0.20`), whereas symmetrizing off-diagonal weights lifts BOTH `S3_sym` and `S4_sym` to `1.00/1.00`. `k_v=0.0` collapses `P1/S4/S3` to `0.00` sustained, and zero-`k_v` learning yields `S4_pos_only_kv0` (`occ=0.045`) and `S4_neural_vel_kv0` (`kd=-0.3438`, `acq=0.00`), proving the network learns restoring position gain inside an engineered `-k_v v_t` decoder. Coordinated JIT LIF findings with `jaxfne` via `jchat` (`2aec1765a23344c08b43bac231632f9c`).
  - **LANSA v2 OCMA Actor–Critic Peer Review & Forensic Adjudication (`docs/laminar_motif/LANSA_V2_OCMA_PEER_REVIEW_DOSSIER_2026-12-09.md`, `docs/laminar_motif/LANSA_V2_FINDINGS_ADJUDICATION_2026-12-09.md`, `results/anatomy/lansa_v2_referee_adjudication.json`):** Frozen `main.pdf` (`41d535be...`) and `supplement.pdf` (`8babc06f...`) reviewed by two orthogonal referees (`86c9cf5c` `83/100 MINOR_REVISION`, `efb88b63` `83/100 MAJOR_REVISION`). Forensic adjudication of all `9` findings confirms `0/9` require re-simulation (`432` vs `324` ANOVA $\eta^2_R = 0.6485 \to 0.6766$; referenced SVD/DPI invariant; exact root $\ell_c^* = 0.200458\text{ mm}$; `F1–F2` transcription-only; `F3, F8, F9` disclosures), verified by fresh critic `73da99df...` (`VERDICT: ACCEPT`). Candidate `v2` stays frozen awaiting owner `v2.1` authorization.
  - **LANSA Bounded `v2.1` Errata Candidate (`paper/_archive/jomission_lansa_v2_1/{main,supplement}.pdf`, `scripts/verify_lansa_v2_1.py`):** Authorized bounded `v2.1` correction resolving all `9` adjudicated referee findings (`F1–F9`) with zero re-simulations (`VERIFY_LANSA_V2_1_PASS`, fresh critic `9dbf3fd2...` `VERDICT: ACCEPT`), explicitly stating `22.3%` $n=8$ OLS power is not evidence of absence while keeping frozen `paper/_archive/jomission_lansa_v2/{main,supplement}.pdf` (`41d535be...`, `8babc06f...`) byte-identical.
  - **Fixation `3x3` Reward- vs. Eligibility-Timescale Factorial (`results/fixation_boat/stage1_timescale_factorial_2025.json`, `1,490.72 s` GPU, `seed 2025` ONLY, `k_v = 0.0` strictly):** Benchmarked `lyap_av1p0`, `lyap_av0p15`, and `task_integral` across `tau_e in {0.15, 0.40, 0.80} s` against continuous CARE LQR ($k_p^*=1.000, k_d^*=1.081, \tau_{\mathrm{slow}}^*=1.265\text{ s}, J^*=40.16, \mathrm{sust}=1.00, \mathrm{occ}=0.306$). All 9 spiking arms incur higher cost ($J = 239.46$--$514.20$) and late-episode parameter drift; `lyap_av0p15` (`alpha_v = 0.15`) is the sole regime unlocking autonomous $k_v=0$ fixation (`tau_e = 0.15 s`: $J=239.46, \mathrm{sust}=0.05$; `tau_e = 0.80 s`: $\tau_{\mathrm{slow}} = 4.00\text{ s}$ across ep 40--100, $\mathrm{acq}=0.10, \mathrm{sust}=0.10$, ep-120 drift `eig=+0.171`).
  - **Fixation Learning-Dynamics Vector Field & Exit Forensics (`results/fixation_boat/stage1_learning_dynamics_forensics_2025.json`, `109.21 s` GPU, exact replay parity `0.00`, `seed 2025` ONLY):** Reconstructed $20$-ep vector field across all `15` sealed `4x8` arms (`5/11 = 45.5%` stable blocks exit, `mean_dkp_given_stable = -0.1026`) and episode-by-episode (`n=0..120`) replays of `lyap_av0p15_0p8` and `A5` ($\mathrm{Pe}_{k_p}=0.014$--$0.044$, $83.1\%$ decoder-nullspace common-mode energy $W_{\mathrm{cm}}$, `W_negx_pospx` hitting nonnegative clip $W=0$ at ep `97` -> single-axis collapse $K_{xx}=-0.174$). Tightened §5.6 qualifications (nonnegative $W=0$ is not absorbing; common-mode couples only via clipping/capping/plasticity/nonlinearity; local scalar Péclet; descriptive `5/11`).
  - **Fixation Pre-Sealed Controlled Learning-Stability Interventions `L0–L4` (CLOSED) + Priorities 1–5 Projection/Reserve Audit (`results/fixation_boat/stage1_learning_stability_study_2025.json`, `435.63 s` GPU; `results/fixation_boat/stage1_projection_and_reserve_audit_2025.json`, `490.86 s` GPU; `seed 2025` ONLY, `k_v = 0.0` strictly):** Exact replay parity (`0.00`) and algebraic closure (`<= 3.47e-18`) across all 5 arms `L0–L4`. (1) Projection (`clip + cap`) damps differential variance in every arm (`0.11x–0.97x`; `L1` `var_raw=1.4941`, `var_proj=1.0786`, `2*cov=-2.3909`, `var_tot=0.1818`). (2) $\mathcal{B}_n^{\min}$ predicts zero clipping ($\rho=-0.8118, p=7.98\times 10^{-142}$; $\mathcal{B}_n^{\min}<1$ has `19.4x` clipping and `3.30x` next-probe $\alpha\ge 0$). (3) `10/26` in $\mathcal{S}$, `0/26` task $\mathcal{F}$ ($P_{\mathrm{sust}}\ge 0.50$), `4/26` exploratory $\mathcal{F}$ ($P_{\mathrm{sust}}\ge 0.10$). (4) `L2` hits `acq=0.40, sust=0.35, J=211.7` at `ep=100` before $\eta_{\mathrm{eff}}/\eta_0$ relaxes (`0.810`) and loses competence by `ep=120`. (5) Pre-entry ($\alpha\ge 0$) vs inside-$\mathcal{S}$ ($\alpha<0$) shifts $\|\Delta d^{\mathrm{raw}}\|$ `7.7x` (`0.6539 -> 0.0848`). Updated `paper/_archive/jomission_fixation_v1/main.pdf` (§5.7 tightened, §5.8 + Table 7 + Figure 13 added, `VERIFY_FIXATION_V1_PASS`, fresh critic `73d675cd...` `VERDICT: ACCEPT`). Held-out `seed 2026` strictly locked.
  - **Three-Lane Advancement (LANSA `v2.1` Checklist, Fixation Lagged Reserve + `L2@ep100` Deficit + `L0`/`L1` Feedback Audit, Omission Paper III Math Spec):** (1) **LANSA:** created the v2.1 submission checklist (since removed; latest is `docs/laminar_motif/LANSA_V2_6_REPRODUCIBILITY_AND_CHECKLIST_2026-12-10.md`, see `docs/LINEAGE_INDEX.md`) preserving anonymous `[OWNER_METADATA_PENDING]` blocks and frozen SHA-256s. (2) **Fixation (`596.24 s` GPU, `parity=0.00` `L0–L4`, `seed 2025`):** lagged $\mathcal{B}_n^{\mathrm{pred}}$ (`rho=-0.7989, p_block=0.0005`) and denominator-free $h_{\min}$ (`rho=-0.7943, p_block=0.0005`) confirm pre-episode boundary prediction (`stage1_lagged_reserve_audit_2025.json`); `L2@ep100` (`sust=0.35`) reaches `1.00` in both `linear_ode` and `nonlinear_det_ode` and `0.70` at `2.0x` spiking gain (`0.40` half-space symm.), isolating a noise-limited regime (`stage1_l2_deficit_and_raw_variance_2025.json`); matched-trajectory counterfactual proves `0%` direct operator diff (`<= 1.67e-16`), while closed-loop feedback drives `65.44x` `E[||dd_raw||^2]` (`34.7%` occupancy / `65.3%` within-regime); added §5.9, Table 8, and Figure 12 to `paper/_archive/jomission_fixation_v1/main.pdf` (`VERIFY_FIXATION_V1_PASS`). (3) **Omission (Firewall Intact):** created `docs/subprojects/omission/OMISSION_MATHEMATICAL_SPEC_2026-12-09.md` (`D-OM-1..3` reserved) and verified Theorems 1–3 numerically (`scripts/verify_omission_math_spec.py`, `OMISSION_MATH_SPEC_OK`, `empirical_omission_data_accessed=false`).
  - **Gain–Noise Mechanism, `h_min` LOAO-AUC, & Omission Two-Context LANSA Substrate (`stage1_gain_noise_mechanism_2025.json`, `367.43 s` GPU; `stage1_hmin_vs_bpred_and_normalizers_2025.json`; `omission_two_context_and_lansa_substrate.json`):** (1) **Fixation:** `sigma_eff` scales weakly with gain (`gamma=0.076`); `C5_2x` (`0.70`, McNemar `p=0.0156`) is a positive control only; `C6` stationary AR(1) colored noise achieves `1.00` (`p=0.00024`), falsifying stationary additive noise as sole cause and implicating non-additive LIF realization, while `w_norm_target=1.60` blocks `2.0x` row norms (`2.858/2.771`). `h_min` beats `B_pred` for clipping LOAO-AUC (`0.8975` vs `0.8685`, partial `p_block=0.601`), while 3-ep `B_pred3` aids instability (`0.8234` vs `0.7831`, `p_block=0.0005`). Tightened §5.8–§5.9 and added §5.10, Table 9, and Figure 13 (`VERIFY_FIXATION_V1_PASS`, `seed 2026` locked). (2) **Omission (Firewall Intact):** refined Theorem 1 (expectation-conditioned null) and Theorem 3 (constructive sufficiency), added Two-Context `AAAA`/`AAAB -> AAAO` `M_ij`, and showed canonical LANSA fast-only decays in `0.0198 s` (`delta_I=0`), whereas AdEx adaptation + slow feedback yields `M_AA=1.570, M_BB=1.570, R^2=0.395` (causal slow ablation `-55.6%`, shuffle `R^2=-0.352`).
  - **Option C Three-Lane Closure (LANSA `v2.2`, Fixation `T0–T4` Ablations, Omission Theorem Repairs):** (1) **LANSA `v2.2` (`paper/_archive/jomission_lansa_v2_2/{main,supplement}.pdf`, `VERIFY_LANSA_V2_2_PASS`):** Editorial reconstruction with calibrated title *Physical Constraints on the Generation of Spectrolaminar Motifs in Cortical Circuits*, 244-word jargon-free abstract, zero internal codenames, expanded Discussion & Methods, and anonymous `[OWNER_METADATA_PENDING]` (v2.2 checklist since removed; see `docs/LINEAGE_INDEX.md`); frozen `v2`, `v2.1`, and `b34caa5` untouched. (2) **Fixation `T0–T4` (`stage1_three_part_learning_study_2025.json`, `1705.15 s` GPU, protocol `e21fc84`, `seed 2025`, `k_v=0.0`):** `T0_baseline_L0` hits `0.00` parity (`occ_S=0.76`, `sust=0.40` at ep80); `T1_headroom_only` (`w_norm=3.20`) hits `sust=0.35` at ep100 (`max_row=2.906`) but drops `occ_S=0.24`; `T2`/`T4` (`tanh(mod/2)`) bias `kd < 0` (`occ_S=0.08`); `T3` misses consolidation trigger (`q_peak=0.066 < 0.35`). Preserved `50%` as intermediate dev target, frozen criteria unchanged, `seed 2026` locked. (3) **Omission (`omission_theorem_repairs_and_shared_context_2026-12-10.json`, firewall intact):** Verified Theorem 1 parameter-memory counterexample (`0.0339` vs `0.00`), Theorem 2 invariant-subspace & overdamped/underdamped kernel sign counterexamples, and single shared frozen-weight circuit inferring $H_A$/$H_B$ from 3-trial history (`M_AA=1.720, M_BB=1.091, delta_I=1.542`, zero oracle).
- **Programme Phases 1–7 (`G-LANSA` & `G-FIXATION-GLO`, `8ed4488`, `2026-12-12..14`):** Reconstructed Herrera-aligned macaque-ephaptic column and omission-free closed-loop Fixation-GLO through Phase 7 Fable P0 controls (`lansa_herrera_phase7_fable_p0_v1.json`, `fixation_glo_phase7_fable_p0_v1.json`), regenerated 12 publication figures, and reconstructed `paper/_archive/jomission_lansa_v3_herrera/main.pdf` and `paper/_archive/jomission_fixation_glo_v1/main.pdf` (`0` `[?]` citations, audited in `docs/receipts/PREE_GDSS_SCAN_IMPROVE_TOURNAMENT_2026-12-14.md`). Full receipts in `docs/PROGRAMME_COVERAGE_MATRIX.md`; `seed 2026` was used once on 2026-12-20 with Hamm's authorization (`results/fixation_boat/fixation_glo_confirmatory_2026_v2_receipt.json`) and is retired: no rerun; `G-FIXATION-OGLO` was unlocked by the owner on 2026-12-21 (`docs/AUTHORITY_RULING_2026-12-21_OGLO_CONFIRM.md`).

## Repository map

| need | owner |
|---|---|
| state, verdicts, locked gates, uncertainties | `manifests/current_state.json` |
| work items (one next task) | `manifests/todo.json` |
| objective, retired axes, invariants, interpretation rules | `docs/project-sources/SUBSTRATE_PROGRAM.md` |
| gate thresholds and estimators | `manifests/gates/v2_local_operation.json` via `jomission.harness.gates` |
| lineage edges with receipts | `manifests/lineage_registry.json` |
| immutable files | `manifests/sealed_artifacts.json` |
| status labels vs evidence classes | `manifests/vocabulary.json` |
| which tests for which change | `manifests/test_tiers.json` |
| known environment failures | `manifests/harness/environment_failures.json` |
| procedures | `.claude/skills/jomission-gate-runner`, `.claude/skills/jomission-lineage-review` |
| publication | `site-src/manifest.json`, `scripts/build_pages.py` |

Historical only: `docs/PROJECT_HANDOFF.md`, `docs/sessions/`,
`manifests/project_truth_ledger.json`, `manifests/environment.json`. The
narrative handoff this page replaced is `a488348:docs/HANDOFF_CURRENT.md`;
superseded V2.1 wording is listed in `results/v21_provenance_correction.json`.

## Fresh-Actor instruction

> Reconstruct the state from repository evidence before acting. Treat this handoff as a routing map, not authority over executed artifacts. Independently challenge the current conclusion before implementing the next step. If repository evidence contradicts this handoff, STOP and surface the conflict. Make the smallest authorized scientific delta, verify it, seal it, and stop at the first failed gate.

Work only in `$JAXFNE_RESEARCH_CHECKOUT` (legacy `$JOMISSION_CHECKOUT`). Push with
`git push git@github.com:HNXJ/jaxfne-research.git <branch>:refs/heads/<branch>`.
