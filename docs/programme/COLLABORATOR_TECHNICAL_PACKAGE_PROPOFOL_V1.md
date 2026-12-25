# Collaborator Technical Package — Multiscale Propofol v8 (`COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1`)

**Status:** **DRAFT FOR OWNER REVIEW ONLY — DO NOT SEND EXTERNALLY**  
**Package:** Document 2 of 3 — Consolidated Technical Summary & Verification Package  
**Companion Documents:** [Doc 1 of 3 — Executive Email Draft (`EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md`)](EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md) · [Doc 3 of 3 — Residual Data Request (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`)](RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md) · [Traceability Matrix (`TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`)](TRACEABILITY_JASON_PROPOFOL_REQUESTS.md)  
**Prepared for:** Jason Sherfey, André Bastos, and Earl Miller Lab (upon owner approval)  
**From:** HN (`HNXJ/jaxfne-research`)  
**Ecosystem Provenance:** `HNXJ/ocma v0.1.0` (`main@a9eb7217` / `dev@a2ef60f9`) → `HNXJ/jaxfne v0.5.19` published authority (`v0.5.19@835f816a`, `main@2a361d86`; historical v7/v8 execution ran on `v0.5.17@13d516db` / dev `c9d1c144` / `v0.5.18` tag `d03407ab`) → `HNXJ/jaxfne-research` (`v7 @ 092fcb32`, v8 spec `298ecf65`, `v8 @ 519fa1cf`)

---

## 1. Integrated Architecture & Multiscale Model

The multiscale propofol programme connects methodology, simulation substrate, and empirical application across three distinct repositories:

1. **Methodology (`OCMA-Research`, `HNXJ/ocma v0.1.0`):** Pre-registered automata qualification cycles, noncompensatory gating, evidence-class vs status-label separation, and strict empirical/omission firewalls.
2. **Computational Framework (`JaxFNE`, `HNXJ/jaxfne`):** JAX-native biophysics engine providing volume-conserved compartmental PK–PD (`jaxfne.multiscale.pkpd`), reconciled Soplata (2017) TC–RE dynamics, neural mass models, autodiff/FIM tooling, and exact numerical integrators.
3. **Scientific Application (`JaxFNE-Research`, internal package `jomission==0.1.0`):** Couples `IV schedule → 3-compartment PK → Hill PD → endogenous TC–RE rebound oscillator (α_T · occ) → 4-area macaque cortical NMM (vlPFC, FEF, 7b, CPB) → Poisson SUA / debiased Welch coherence / Kirchhoff-conserved dipolar EEG`.

**Scope & Ethics:** Non-clinical macaque modeling built on the public Bastos et al. (2021) *eLife* dataset (`data_source_class = "public_preprocessed_empirical"`, `dosing_schedule_provenance = "session_metadata_schedule"`). **No human clinical dosing claims.** Manuscript PDF (`paper/jomission_propofol_multiscale/main.pdf`, Figures 1–17, Tables S1–S7) remains **`PENDING_OWNER_MANUSCRIPT_RELEASE`** (metadata-only).

---

## 2. Three-Tier Verification Breakdown

| Tier | What It Establishes | Verified Evidence (Exact Receipts) |
| --- | --- | --- |
| **2.1 Computational Verification** | Mathematical & numerical fidelity (conservation, convergence, quadrature, nulls). Does *not* establish biological validity. | Augmented `(K+3)×(K+3)` PK mass balance `1.41e-14` (`dt = 1 s`) / `1.56e-15` (`dt = 30 s`); `expm` vs `rk4` `2.42e-10` (`1 s`); `GH-15` vs `GH-31` `3.30e-5 Hz`; Kirchhoff thalamic dipole `net_current_nA == 0` & EEG Parseval error `< 1e-13`; v7 `M3` paired-Brownian SDE mean `6.09e-5` (max `1.18e-3`); v8 `M5b` paired-Brownian SDE mean `6.27e-4` (max `1.02e-3`); matched-PRNG zero-drive null exact `0.00e+00` (`propofol_v7_block4_exact_checks_v1.json`, `propofol_v8_automata_qual_v1.json`). |
| **2.2 Empirical Correspondence** | Out-of-sample fit to public macaque data under strict leakage-free train/held-out splits. Does *not* uniquely identify hidden generators. | Bastos et al. (2021) *eLife* (`21` SUA + `21` disjoint coherence sessions, `n = 2` animals, `0/21` recovery): train-only `F_local = 2.068` + NB silence (`3.144`, `96.0%` train / `93.0%` held-out LOC unit-epochs nonstationary); white-noise-only endogenous TC–RE bandpass (`f_d = 1.62 Hz`, `Q_LOC = 1.21`; `M5a` RMSE `0.0122`, `R_bp = 1.159`, `r_sw = +0.752`; `M5b` `0.0158`, `1.141`, `+0.753` vs held-out emp `f_pk = 1.80 Hz`, `R_bp = 1.199`); causal awake-anchored allometry `b = 0.50` (`M→J: 3.111 → 1.531`, `J→M: 11.723 → 7.091`, `EC50: 3.82 vs 3.30 µg/mL`, `1.16×`; +1-scalar `EC50`: `1.347 / 5.514`). |
| **2.3 Mechanistic Identification** | Causal discrimination & honest nonidentifiability boundaries under matched budgets. | Endogenous TC–RE rebound (`M5a`/`M5b`) separates sharply from purely cortical E-adaptation (`M4`: RMSE `0.1101`, `ΔSW = -0.0118`, worse than `M0` `0.1039`; `M5b − M4`: `p_sf = 0.03125`, `p_Holm = 0.09375` discrete floor at `n = 6`). **Crucial honest limit:** bidirectional closed-loop `M5b` vs open-loop `M5a` are statistically indistinguishable on cortical-only coherence (`Δ = +0.0035`, paired `t`-CI `[-0.00005, +0.0043]`, `p_sf = 0.09375`), directly proving simultaneous thalamic recordings (`R1`) are required. |

---

## 3. Principal Findings Across Lineages (`v1–v8`) & Preserved Negatives

- **Component repairs (`v1`, `propofol_stage1_component_qual_v1.json`):** Restored volume-ratio factors ($V_j/V_i$) in concentration-coordinate PK (`97.6% → 0.058%` max error; `3.23e-19 L/s` column-sum norm). Reconciled Soplata (2017) TC–RE prototype `k3_p`/`v_t_re` bugs (awake TC `1.16 Hz → 0.0 Hz`, `10.5 Hz` alpha peak, `alpha_frac = 0.781` at `spm=2`).
- **Preserved Liang (2015) negative result:** Permutation entropy remained flat across awake/LOC/recovery under all 5 controls (bandpass, embedding/sampling, noise sweep, and 2nd-order synaptic PSPs `0.939/0.945/0.932` raw).
- **Closed-loop vs surrogate revision (`propofol_final_closure_controls_v1.json`):** Earlier single-seed `1.73×` open-loop PAC difference did **not** replicate across 5 independent seeds (`0/4` paired 95% CIs exclude zero). Thalamic dipole power (`3.72e-23 V²`) is `3.70e8×` smaller than cortical proxy dipole power (`1.37e-14 V²`), with exact `V·σ` and `P·σ²` scaling.
- **Public empirical calibration & area-ordering audit (`v2–v6b`):** Discovered and repaired `10/21` Mary coherence area-label transpositions (`[vlPFC, FEF, 7b, CPB]` vs `[vlPFC, FEF, CPB, 7b]`); repaired the `-3.9 dB` cortical silencing floor via extrasynaptic tonic `GABA_A` (`E_Cl = -75 mV`); proved `0/21` awake DBS trials and disjoint post-DBS null (`+0.0012`, CI `[-0.0025, +0.0050]`); showed unclamped LOC latency regression (`b_latency = +0.975 ± 0.139`, `R² = 0.938`, `0/21` at bounds) proving `k_e0 = 0.05 min⁻¹` was an alignment artifact.
- **v7 OCMA Automata Qualification (`092fcb32`, Figure 16):** Leakage-free train-only `F_local = 2.068` + matched NB silence (`3.144`, `p_sf = 0.03125` vs `fano_raw_exp`); `M2` (OU+adapt, `0.0299`) is monotonically low-pass and collapses to `ΔSW = -0.0105` without shared OU (`M2_adapt_only_no_shared`); exact `Block 4b` convergence and zero-drive nulls.
- **v8 OCMA Automata Qualification (`519fa1cf`, Figure 17):** Endogenous T-current rebound oscillator (`α_T = 1.25`, `f_d = 1.62 Hz`, `Q_LOC = 1.21`, white noise only) generates a true bandpass peak matching held-out data (`R_bp = 1.159 / 1.141` vs empirical `1.199`), while `M4` fails (`0.1101`, `ΔSW = -0.0118`) and `M1c` over-peaks (`R_bp = 2.106`). Robust D-optimal protocol **`P7b_dopt_6seg`** (`[0.373, 0.008, 0.213, 0.087, 0.330, 0.330] mg/kg/min`, `B = 30` suppression CI `[-15.19, -13.54] dB`) achieves the highest normalized 4-parameter FIM `log det(F)` across **both** `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, mean `16.74`), staying strictly inside `INTERPOLATION` on both (`train_ce_p95 = 5.63 µg/mL`).

---

## 4. Reproducibility Entry Points & Primary Receipts

| Mode | Command / Path | Reads Archived JSON? | Runtime |
| --- | --- | --- | --- |
| **Rapid Evidence Inspection** | `python scripts/verify_propofol_notebook.py` (`notebooks/propofol_multiscale_workflow.ipynb`) | Yes | `< 5 s` |
| **Full From-Scratch Reproduction** | `python scripts/run_propofol_full_reproduction.py` (`notebooks/propofol_full_reproduction.ipynb`) | **No** (0 human deps) | `~11–18 s` |
| **v7 / v8 Automata Receipts** | `results/propofol/propofol_v7_automata_qual_v1.json`, `propofol_v7_block4_exact_checks_v1.json`, `propofol_v8_automata_qual_v1.json` | Sealed outputs | — |
| **Atlas & Interactive Dashboard** | `site-src/pages/propofol.html` (Figures 16–17) · `dashboards/jomission/index.html` (`Propofol v8` tab) | Derived from receipts | `< 2 s` |

---

## 5. Noncompensatory Assessment & Holds

| Axis | Assessment | Rationale |
| --- | --- | --- |
| **Computational verification** | **Strong / Verified** | Exact conservation (`1.56e-15`), SDE convergence, zero-drive nulls (`0.00e+00`), Kirchhoff/Parseval invariants. |
| **Empirical correspondence** | **Qualified (public data only)** | Verified on 42 public Bastos et al. (2021) HDF5 files (`n = 2` macaques, `0/21` recovery, stepped schedules). |
| **Mechanistic identification** | **Partial / Honest limit** | Endogenous TC–RE separates from cortical-only `M4`, but `M5b` vs `M5a` degeneracy requires simultaneous thalamic data (`R1`). |
| **Communication & package** | **Ready for owner review** | Figures 1–17, Tables S1–S7, Atlas page, tabbed dashboard, and Docs 1–3 aligned to `519fa1cf`. |
| **Request coverage** | **NOT CLOSED (`R1–R4` blocked)** | See Doc 3 (`RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md`) and `TRACEABILITY_JASON_PROPOFOL_REQUESTS.md`. |

**Holds:** Preprocessed empirical data (`public_preprocessed_empirical`) are never described as raw recordings; `sessionInfo` stepped dosing schedules (`session_metadata_schedule`) are never described as continuous pump-flow logs; `main.pdf` remains `PENDING_OWNER_MANUSCRIPT_RELEASE`; no human clinical claims, `main` promotion, or external sharing without owner authorization.
