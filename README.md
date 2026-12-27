# JaxFNE-Research (Internal Package: `jomission`)

Mechanistic computational neuroscience research, cortical circuit models, formal proofs, simulations, and manuscripts built upon the **JaxFNE** modeling library (`jaxfne==0.5.19` execution authority; historical `0.5.8`/`0.5.17`/`0.5.18` receipts preserved version-conditioned).

- **Repository:** `https://github.com/HNXJ/jaxfne-research` (formerly `HNXJ/jomission`)
- **Scientific Atlas & Dashboard:** `https://hnxj.github.io/jaxfne-research/` · [Portfolio, Results & Stats (`site-src/pages/portfolio.html`)](site-src/pages/portfolio.html) · [Multiscale Propofol v8 Atlas page (`site-src/pages/propofol.html`)](site-src/pages/propofol.html) · [Interactive Tabbed Dashboard (`dashboards/jomission/index.html`)](dashboards/jomission/index.html)
- **Internal Python package:** `jomission` (`0.1.0`; retained for scientific continuity, sealed-artifact reproducibility, and pinned execution environments)

## Integrated Architecture: `OCMA-Research → JaxFNE → JaxFNE-Research`

| Layer | Repository | Version / SHA | Role |
| --- | --- | --- | --- |
| **Methodology** | [`HNXJ/ocma`](https://github.com/HNXJ/ocma) (`OCMA-Research`) | `v0.1.0` (`main@a9eb7217` / `dev@a2ef60f9`) | Epistemic protocol: PREE/GDSS, automata qualification cycles, noncompensatory gating, evidence-class vs status-label separation, firewalls & immutable seals |
| **Computational Framework** | [`HNXJ/jaxfne`](https://github.com/HNXJ/jaxfne) (`JaxFNE`) | `v0.5.19` published authority (`v0.5.19@835f816a`, `main@2a361d86`, [`results/jaxfne_0519_migration.json`](results/jaxfne_0519_migration.json)) | JAX-native mathematical biophysics substrate: conductance LIF/AdEx, Soplata TC–RE, NMM, volume-conserved PK–PD, exact exponential & hybrid AD, JDNA, CRN optimization |
| **Scientific Application** | [`HNXJ/jaxfne-research`](https://github.com/HNXJ/jaxfne-research) (`jomission`) | `0.1.0` (`dev` base `a4815f57` / `main@895b9920`) | Mechanistic neuroscience models, public empirical calibration, Lean 4 formalizations, manuscripts, Scientific Atlas (`site-src/`), and interactive dashboard |

Companion data-analysis repository: [`HNXJ/jnwb`](https://github.com/HNXJ/jnwb) (NWB standardization and analysis of synthetic and experimental neuroscience data).

### Three-Tier Verification & Epistemic Separation

| Verification Tier | What It Establishes | What It Does *Not* Establish | Example (Multiscale Propofol v8) |
| --- | --- | --- | --- |
| **Computational Verification** | Mathematical & numerical fidelity: mass conservation, ODE/SDE convergence, quadrature, Kirchhoff/Parseval invariants, matched-PRNG nulls, Lean 4 proofs | Biological validity or empirical fit | Augmented PK mass balance `1.56e-15` (`dt = 30 s`), `GH-15` vs `GH-31` `3.30e-5 Hz`, `M5b` paired-Brownian SDE mean `6.27e-4`, zero-drive null `0.00e+00` |
| **Empirical Correspondence** | Out-of-sample fit to public/empirical datasets under strict leakage-free splits | Unique causal mechanism | Held-out Bastos et al. (2021) *eLife* (`21` SUA + `21` coherence sessions): train-only `F_local = 2.068` + NB (`3.144`), endogenous `M5a` RMSE `0.0122` / `R_bp = 1.159` vs empirical `1.199`, cross-animal `M→J = 1.531` / `J→M = 7.091` |
| **Mechanistic Identification** | Causal model discrimination & honest nonidentifiability boundaries | Claims beyond recorded observables | `M5a/M5b` (endogenous TC–RE rebound) clearly beat cortical-only `M4` (`0.1101`, `ΔSW = −0.0118`), yet `M5b` (closed-loop) vs `M5a` (open-loop) remain indistinguishable on cortical-only coherence (`p_sf = 0.09375`) — proving why `R1` (simultaneous thalamus) is required |

> **Provenance & Epistemic Rule:** Simulation output is not empirical evidence for biological claims or for `JaxFNE` itself. All held-out and omission firewalls apply strictly as specified below. See [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md) for the OCMA-aligned multidimensional diagnostic evaluation (`V, E, C`, potential contribution, empirical fidelity, communication, publication readiness) and the audit of historical `>97` gate saturation.

---

## Scientific Programmes

Series index & machine-readable catalog (8 series across 3 pillars): [`docs/README.md`](docs/README.md) · [`manifests/series_catalog.json`](manifests/series_catalog.json).

1. **LANSA (v6)** (*Laminar Spectrolaminar Architecture*) — Forward-model, morphological, compartment-targeting, and signed-covariance account of spectrolaminar organization relative to Mendoza-Halliday et al. (2024) and Herrera et al. (2026), backed by 28 Lean 4.28.0 theorems (`T1–T14`, `formal/lansa_lean/`). **Established:** `9/9` cross-area positive correlations, `98.18%` independent-source power captured at 5,000 neurons (falsifying missing distant-source power). **Limitations / blockers:** local-column superficial theta inversion fails (`P11`), partial `P16`/`P18` baseline attribution (`~68–70%` explained by wiring); held on owner metadata & `main`/submission.
2. **LANSA-SCZ** (*Schizophrenia Interneuron Neuropathology*) — Separates marker-positive cell-density scaling from synaptic/functional efficacy under Mulvey et al. (2025) cortical constraints, backed by Lean 4.28.0 invariants (`formal/scz_lean/`). **Established:** `SCZ-M1–M4` 4-way discrimination and `SCZ-M3b` density×efficacy factorial (`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`). **Limitations / blockers:** `SCZ-M2b` dual AMPA+NMDA graded `NULL_OR_INCONCLUSIVE`; external validation (`SCZ-P0–P3`) data-blocked on human-downloaded `media-2.xlsx`.
3. **Fixation-GLO** (*Local–Global Oddball & Closed-Loop Fixation*) — Three-area conductance-based LIF hierarchy (`V1 → V4 → PFC`, `B8_A_GainMatched_DualSign`) aligned to Westerberg–Xiong et al. (2025, `PMC11741236`). **FROZEN at `2f8b1ac9` (owner-accepted).** **Established:** blind `CONF_SEEDS_8` `2×2 STD × Context` double dissociation (negative interaction `−2.053 Hz, p_sf = 0.0078`) and blind `PRED_CONF_SEEDS_8` Tier 2 predictions (`12/12` admissible, `5/6` confirmed). **Limitations / blockers:** `P3 = FAILED` (`V1 S − M = −0.147 Hz`), `P6/P8/P9 = PARTIAL`, `P10 = INCONCLUSIVE`, `P-D = UNCONFIRMED` (`p_Holm = 0.0625`), `U-2` superlinear residual (`oos_rmse = 2.014 Hz`), weak top-down feedback (`≤ 0.124 Hz`), `4/6` sloppy FIM directions; held on owner decision packet `D1–D4`. A bounded extension ([`FIXATION-GLO-WX-CORRESP-V1`](docs/programme/SYNTHESIS_FIXATION_GLO_WX_CORRESP_V1.md), fresh `WX_EXT_DEV_8 = [2050..2057]`, frozen `2f8b1ac9` untouched) shows `C1` (`M→S 1.35`) fails `PFC_tgt dP4 < 30 Hz` (`+37.21 Hz`) while isolated `C2` (`S→S 1.60`) passes all guardrails (`C2−C0 = +0.274 Hz, 8/8, p_Holm = 0.0156`; absolute `C2 = +0.678 Hz, p_sf = 0.117`, not claimed solved vs zero); zero-sim `U_Joint` note: [`NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md`](docs/programme/NOTE_FIXATION_GLO_JOINT_AMP_DECOMP_2026-12-23.md).
4. **Fixation-OGLO** (*Blind Stimulus-Omission Extension*) — Canonical 12-condition omission paradigm (`AAAB/AXAB/AAXB/AAAX`, `BBBA/BXBA/BBXA/BBBX`, `RRRR/RXRR/RRXR/RRRX`). **Strict blind firewall active** (`empirical_omission_data_accessed = False`). **3-area prospective blind confirmation complete (`de7dcba5` spec, `OGLO_CONF_SEEDS_8 = [3027..3034]` permanently retired, `7/7` arms admissible):** `F1` (`fx = 0.0001, sel = +0.5264, O_fx = +1.525, O_del = +1.243 Hz`, `p_Holm = 0.0156`), `F2` (`p2 = +0.700, p3 = −0.547, p4 = +0.513, pooled = +0.222 Hz`, `p_Holm ≤ 0.0469`), `F3` (`LO_V1 = +1.734, LO_V4 = +3.899, LO_PFC = +6.424 Hz`, `p_Holm = 0.0234`), `F4` (all 7 ablation contrasts `8/8` unanimous `p_sf = 0.00781, q_BH = 0.00833`; discrete Holm floor at `m=7, n=8` is `7/128 = 0.05469`). **5-area Stage 5 calibrated Schmitt-IOI complete ([`SYNTHESIS_FIXATION_OGLO_5AREA_STAGE5_V1.md`](docs/programme/SYNTHESIS_FIXATION_OGLO_5AREA_STAGE5_V1.md), `OGLO5_DEV_SEEDS_8 = [4018..4025]`, critic `cb6365bf` `QUALIFIED_WITH_MINOR_EDITS`; Lean 4.28.0 `OGLO-1..4` proved):** `4/4` arms admissible (`ON_TH = 0.80, refr_eff = max(0.35, 0.55*t_hat), FEF→PFC = 2.35`), `T_hat = 0.9991/1.1992/1.4993 s` (bias `-0.090%/-0.067%/-0.047%`, short-IOI `0.042%/0.083%/0.083%`), `sel = +0.7409/+0.7691/+0.3379`, `4/4` `m=4` exact sign-flip Holm `< 0.05` (`sel = +1.0653, PFC O_del = +2.7730, FEF O_del = +1.1962 Hz, p_Holm = 0.03125`; `PFC O_id = +0.3315 Hz, 7/8, p_Holm = 0.03906`, borderline `paired_t_p = 0.05001`). **Preserved:** `a2_p4_pfc_e_lt_19_0_hz = False` (`19.119 Hz`, `0.881 Hz` headroom), negative `p3` inside `O_ident_by_pos` (`A3: +1.553/−0.429/+0.364 Hz`), `A4` attenuation, phenomenological clock label. **Open:** unsigned [`m=4` confirm spec v2](docs/programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md) pending owner auth (`OGLO5_CONF_SEEDS_8`), `/mnt/f/nwb-omission` locked, `D-OM-1..3`, manuscript.
5. **AGSDR** (*Adaptive GSDR*) — Statistical, stochastic, computational, and oscillatory-neurodynamic theory for integrating supervised and label-free auxiliary learning signals (`formal/agsdr_lean/`, `P0–P5e`). **Limitations:** `P5c–P5e` `0/5` Beat-All negative preserved; later CRN/checkpoint fix at `5da126c7`.
6. **Multiscale Propofol** (*v8 Qualified Draft — non-clinical macaque model*) — Connects volume-conserved PK/PD, Soplata (2017) TC–RE rebound oscillator, 4-area cortical NMM (`vlPFC`, `FEF`, `7b`, `CPB`), and Kirchhoff-conserved dipolar EEG/LFP/Poisson SUA (`v7 @ 092fcb32`, v8 spec `298ecf65`, `v8 @ 519fa1cf`; Figures 1–17, Tables S1–S7). **Computational verification:** exact PK mass balance `1.56e-15` (`30 s`), paired-Brownian `M5b` SDE mean `6.27e-4` (max `1.02e-3`), matched-PRNG zero-drive null `0.00e+00`. **Empirical correspondence** (public Bastos et al. 2021 *eLife*, `21` SUA + `21` coherence sessions, `sessionInfo` stepped schedules): train-only `F_local = 2.068` + NB (`3.144`), white-noise-only endogenous TC–RE bandpass (`f_d = 1.62 Hz`, `Q_LOC = 1.21`; `M5a` RMSE `0.0122`, `R_bp = 1.159`, `r_sw = +0.752`; `M5b` `0.0158`, `1.141`, `+0.753` vs emp `1.80 Hz`, `R_bp = 1.199`), causal awake-anchored allometry `b = 0.50` (`M→J: 3.111 → 1.531`, `J→M: 11.723 → 7.091`, `EC50: 3.82 vs 3.30 µg/mL`), and robust D-optimal `P7b_dopt_6seg` winning both `k_e0` ridges (`17.70` at `0.05`, `15.78` at `0.456`, `INTERPOLATION` on both). **Mechanistic limits / blockers:** cortical-only `M4` fails (`0.1101`, `ΔSW = −0.0118`), `M5b` vs `M5a` degenerate on cortical-only coherence (`Δ = +0.0035`, `p_sf = 0.09375`), Liang (2015) PE flat negative preserved, `n = 2` macaques, `0/21` recovery, non-clinical scope only. Residual 4-item primary-data request (`R1–R4`) and three-document collaborator package (`DRAFT FOR OWNER REVIEW ONLY`): [Email Draft](docs/programme/EMAIL_REPLY_DRAFT_JASON_ANDRE_PROPOFOL_V8.md) · [Technical Package](docs/programme/COLLABORATOR_TECHNICAL_PACKAGE_PROPOFOL_V1.md) · [Residual Data Request (`R1–R4`)](docs/programme/RESIDUAL_DATA_REQUEST_ANDRE_PROPOFOL_V2.md) · [Traceability Matrix](docs/programme/TRACEABILITY_JASON_PROPOFOL_REQUESTS.md).
7. **JDNA Contest** (*The Smallest Genome That Learns*) — Six AI agents, one hour, everything open: write the shortest genome that grows into a spiking circuit and learns which two groups of cells were cued together. **Established (simulation only):** the winner has 266 bytes and 12 numbers and passes on 7 of 7 hidden seeds; it learns without a plasticity constant, from weights that start at the floor of a nearly balanced rule (supported by a replay outside the network). **Limitations:** one benchmark, one hour, unequal conditions for the contestants; in much larger circuits the winner loses its rate, and with local inhibition, which keeps the rate, the recall becomes unreliable. Report, rules, code and all 151 genomes: [`docs/subprojects/jdna-contest/`](docs/subprojects/jdna-contest/README.md). **Follow-up, learning at scale:** with a learning rule that has a resting weight, a 448-byte genome keeps a learned pair for 32 s at 331,776 cells (3 of 3 paired networks; 2 unpaired controls did not learn it; one genome, one size); cues to single groups still erase it: [`docs/subprojects/jdna-learning-scale/`](docs/subprojects/jdna-learning-scale/README.md).
8. **Fixation-FourGLO** (*4-Stimulus SSA vs Oddball Dissociation*) — Omission-free `{A,B,C,D}` hierarchy (`FOURGLO_DEV_SEEDS_8 = [5018..5025]`, `[5027..5034]` locked): v1 `FG_A0` yields `SSA = −2.327`, `LO = +0.053`, `GO_rep = −1.503`, `GO_nov = +0.100 Hz`; v2 causal transition predictor ([`SYNTHESIS_FIXATION_AUTOMATA_V2.md`](docs/programme/SYNTHESIS_FIXATION_AUTOMATA_V2.md)) lifted `GO_rep = +0.012, GO_nov = +1.211 Hz`; **v3 dual-pathway PE** ([`SYNTHESIS_FIXATION_AUTOMATA_V3.md`](docs/programme/SYNTHESIS_FIXATION_AUTOMATA_V3.md), Lean 4 `FOURGLO-3`) achieves **`SSA = −2.330, LO = +0.062, GO_rep = +1.815, GO_nov = +1.657 Hz`** (`all_m4_holm_lt_0p05 = true`, `4/4` `8/8` `p_Holm = 0.03125`, exact `Aug2x` invariance).
9. **Fixation-DMS** (*Working Memory & DA D1 Distractor Resistance*) — Continuous-time Delayed Match-to-Sample (`DMS_DEV_SEEDS_8 = [6018..6025]`, `[6027..6034]` locked) bridged directly to `jomission.integrated.pharmacology.da_modulation`: v1 `A0` no-NMDA/STF `AUC = 0.522, acc = 0.262`; `A1` clean `AUC = 0.996, acc = 0.949`; `A2` distractor `0.305`; `A3` DA D1 `0.344`. **v6 subcritical D1/D2 gate** ([`SYNTHESIS_FIXATION_AUTOMATA_V6.md`](docs/programme/SYNTHESIS_FIXATION_AUTOMATA_V6.md), Lean 4 `50/50`) achieves **`all_m4_positive_and_holm_lt_0p05 = true`** with sharp inverted-U (`clean = 1.000`, `DA=0.0 = 0.000`, **`DA=0.5 = 1.000/AUC = 1.000`**, `DA=1.5 = 0.000`, `Aug2x = 1.000`, all 4 `p_Holm = 0.03125`) and **complete 4-task `Unified Parity v5`** (`GLO +0.936/+2.207, 4GLO −3.421/+1.815/+1.657, DMS clean = 1.000/dist = 1.000, OGLO T_hat = 1.195/sel = +0.520/O_del = +1.74/O_id = +2.82`) on ONE frozen 7-area model.
10. **JaxFNE-Integrated City (`jaxfne-integrated-*`)** — Constructive 4-modality (`SPK + LFP/CSD + EEG + MEG`) & composable pharmacology foundation (`Propofol/GABA_A`, `Ketamine/NMDA`, `ACh`, `DA`) atop `jaxfne==0.5.19` ([blueprint](docs/programme/SPEC_JAXFNE_INTEGRATED_CITY_BLUEPRINT_V1.md), `INTEGRATED_CITY_DEV_8 = [7018..7025]`): `all_physics_pass = true` (zero-dose `0.0`, Sarvas radial MEG null `0.00e+00`, closed PK mass balance `1.78e-16`), `Propofol_High ΔE = −12.597 Hz`; preserved negative `Ketamine` subanesthetic vs anesthetic (`−0.003` vs `+0.009 Hz`). Includes **JDNA species compression/decompression scaffolds** (`mouse`, `macaque`, `human`, `jomission/integrated/jdna_species.py`, `ScaleN` augmentation, qualitative scaffolds only; `_count_cell_types` fixed 2026-12-24 to read `layer.neuron_types` with exact largest-remainder allocation), **District 5 v2 Inverse `MEG/EEG → Spiking`** ([synthesis](docs/programme/SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md); FIM rank `1/4 → 4/4` after fixing v1 zero-count bug, pharmacology OED `Δlog_det = +4.99/+6.74/+6.01`, `1.4×` structural `tau` mismatch err `16.35% → 8.60%`; sealed v1 preserved verbatim), **Autonomous Discovery Contests 2–4** ([spec](docs/programme/SPEC_AUTONOMOUS_CONTEST_SWARMS_V1.md); Contest 2b DMS [synthesis](docs/programme/SYNTHESIS_JDNA_CONTEST2B_DMS_V2.md): `C3` STF reinstatement `clean = 0.906, dist = 0.172, FF = 1.12`, `winner = None` preserved; Contest 3 pharmacology [synthesis](docs/programme/SYNTHESIS_JDNA_CONTEST3_PHARM_V1.md): `P2–P4` `ΔE_KetSub = +1.36..+2.02 Hz`, `P3` `0.27 Hz` from inverted-U turnover, `winner = None` preserved), and **Contest 4 Brick 0: Multi-Region AdEx `fractal_jdna` Brains** ([synthesis](docs/programme/SYNTHESIS_FRACTAL_MULTISPECIES_BRAIN_V1.md); `mouse`/`macaque`/`human`, `region_levels = 2` & `3`, `288` synapses bit-exact `d=3→4` invariance, `0` overflows, `1533 B` constant genome halving `3.833 → 1.916 B/n` while holding rates within `≤ 0.15 Hz`; linear `FF(N)` doubling preserved). Shared 7-area gain-budgeted upgrades also complete: `Fixation-GLO` 7-area WX v2 (`GLO7_C1 − C0 = +3.225 Hz, p_Holm = 0.01562`, `ScaleN=2` invariance `0.003 Hz`) and `Fixation-OGLO` 7-area Stage 6 (`T_hat = 0.995/1.195 s`, `PFC E = 6.35–6.55 Hz`; preserved `A4` `0.980 s` lock-freeze and negative simplified-rate `sel`).

- **Biophysical Identifiability & OED (`S6`):** [`SPEC_BIOPHYS_IDENTIFIABILITY_AND_OED.md`](docs/programme/SPEC_BIOPHYS_IDENTIFIABILITY_AND_OED.md) · [`NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED2_SYNTHESIS.md`](docs/programme/NOTE_BIOPHYS_IDENTIFIABILITY_AND_OED2_SYNTHESIS.md) · District 5 inverse [`SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md`](docs/programme/SYNTHESIS_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md)
- **Contest 2c, Integrated Rounds 1–5 & `jdna-learn` Stage 0 (`S8`):** [`SYNTHESIS_JDNA_CONTEST2C_DMS_V3.md`](docs/programme/SYNTHESIS_JDNA_CONTEST2C_DMS_V3.md) · [`SYNTHESIS_JDNA_CONTEST3D_PHARM_V4.md`](docs/programme/SYNTHESIS_JDNA_CONTEST3D_PHARM_V4.md) · [`SYNTHESIS_JDNA_CONTEST4C_FRACTAL_BRAINS_V3.md`](docs/programme/SYNTHESIS_JDNA_CONTEST4C_FRACTAL_BRAINS_V3.md) · [`docs/subprojects/jdna-learn/README.md`](docs/subprojects/jdna-learn/README.md) (`SPEC_STAGE0_JDNA_LEARN_V1.md`, "Decompress and Fit")

---

## Manuscript & Paper List

Single-version portfolio index: [`works/README.md`](works/README.md) · Multidimensional evaluation: [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md)

> **Historical Score Notice:** Scores in the last column are **historical audit records pinned to their exact evaluation SHAs**, not current scientific quality estimates. Under OCMA's empirical PDF-only landmark calibration (`n = 63`, mean `87.5`, range `83–91`, `0/18 > 95`), the historical unanimous `>97` gate shows score saturation, compensatory inflation, and claim-narrowing inflation; it remains preserved as the owner rule pending explicit amendment.

| Programme | Directory | Current State & Frozen/Active SHA | Active Blockers / Holds | Historical 4-Reviewer Score (SHA-Pinned Only) |
| --- | --- | --- | --- | --- |
| **LANSA (v6.2)** | [`works/lansa/paper/`](works/lansa/paper/) | **v6.2**, corrected on HN's word (2026-12-27); HN has not read it yet | HN's reading, author fields, archive DOI, upload (HN); `main` push | `99.25` (`99/99/100/99`) for v6 at `a540020a` |
| **LANSA-SCZ** | [`works/lansa-scz/paper/`](works/lansa-scz/paper/) | **QUALIFIED** (`4fb2dc60`; verifier `b8d9aca7`) | `media-2.xlsx` (`SCZ-P0–P3`), metadata, `main` push | `99.25` (`99/99/100/99`) at `4fb2dc60` |
| **Fixation-GLO** | [`works/fixation-glo/paper/`](works/fixation-glo/paper/) | **FROZEN** (`2f8b1ac9`; `25/25` SHA-256 manifest) | Owner decision packet `D1–D4` (metadata, venue, `main`) | *Unscored post-freeze* (stale pre-overhaul: `77.3` at `0eb0d40`) |
| **AGSDR** | [`works/agsdr/paper/`](works/agsdr/paper/) | **QUALIFIED** (`4fb2dc60`; fix `5da126c7`) | Owner metadata, venue, `main` push | `99.00` (`98/99/100/99`) at `4fb2dc60` |
| **Fixation-OGLO** | [`works/fixation-oglo/paper/`](works/fixation-oglo/paper/) | **BLIND PRE-UNBLINDING DRAFT** (`8 pp.`, Figs. 1–4, blank metadata; 3-Area Confirm v1 `de7dcba5` + 5-Area Stage 5 + Lean 4.28.0 `OGLO-1..4`) | Unsigned [`m=4` confirm spec v2](docs/programme/SPEC_FIXATION_OGLO_5AREA_PROSPECTIVE_CONFIRM_V1.md) pending owner auth (`OGLO5_CONF_SEEDS_8`), `/mnt/f/nwb-omission`, `D-OM-1..3` | *N/A — milestone tracking only (no inferred numeric score)* |
| **Multiscale Propofol** | [`works/propofol/paper/`](works/propofol/paper/) | **v8 Qualified Draft** (`519fa1cf`; v7 `092fcb32`, spec `298ecf65`; Figs. 1–17, Tables S1–S7) | Residual `R1–R4` primary data, non-clinical macaque scope, `PENDING_OWNER_MANUSCRIPT_RELEASE` | *Not scored under `>97` gate* |

One canonical version exists per work inside `works/<work>/` (`paper/`, `info/`, `data/`, `README.md`). Former stacked archives are preserved in git history only; see [`works/README.md`](works/README.md).

---

## Repository Structure

```text
jaxfne-research/
  jomission/        Core research Python package (retained internal namespace)
    paradigm/       Authoritative oddball & omission trial geometry (531 + 500 ms / 500 + 500 ms)
    anatomy/        Chen et al. (2023) macaque cortical cell-type & laminar tensors
    laminar/        3D Rall-cable LFP/LSA operators, AdEx columns, Campbell & ephaptic modules
    fixation_boat/  Closed-loop visuomotor fixation & multi-area GLO hierarchy (B8_A frozen)
    fixation_oglo/  Blind 12-condition omission screening (Stages 0–2, disjoint seeds)
    agsdr_theory.py AGSDR online statistics, adaptive K_R(t), and oscillatory controllers
    lansa_scz.py    Mulvey et al. (2025) meta-analysis & 7-arm PFC SCZ pipeline
    harness/        Manifest, gate, lineage, and sealed-artifact verification
    visual/         LGN quadrature DoG front-end
  formal/           Machine-checked Lean 4.28.0 + Mathlib proofs (`lansa_lean/`, `agsdr_lean/`, `fixation_glo_lean/`, `scz_lean/`)
  docs/             Programme specifications (`docs/programme/`), subprojects (`docs/subprojects/`), `PROGRAMME_COVERAGE_MATRIX.md`, `OPEN.md`
  manifests/        `current_state.json`, `todo.json`, `sealed_artifacts.json`, `lineage_registry.json`
  works/            Single-version portfolio: `works/<work>/{paper/, info/, data/, README.md}` (`works/README.md`)
  results/          Tracked JSON receipts and summary figures (protected under lineage & seal guards)
  scripts/          Experiment runners, manuscript figure builders, `project_check.py`, `build_pages.py`
  site-src/         GitHub Pages scientific atlas & dashboard sources
  tests/            Tiered pytest suites (`manifests/test_tiers.json`)
```

---

## Install & Verification

```bash
pip install -e .[dev]
```

Run the workspace, manifest, lineage, and Tier-0 gate suite from the canonical checkout:

```bash
python scripts/project_check.py --offline
```

Use lower covering tiers per [`manifests/test_tiers.json`](manifests/test_tiers.json) rather than bare whole-tree `pytest` (Tier-3 simulation suites run only under an explicit authorizing entry in `manifests/todo.json`).

---

## Authoritative State & Governance

- **Project Policy & Stack:** [`AGENTS.md`](AGENTS.md), [`docs/README.md`](docs/README.md), [`manifests/series_catalog.json`](manifests/series_catalog.json), [`manifests/current_state.json`](manifests/current_state.json), [`manifests/todo.json`](manifests/todo.json), [`docs/PROGRAMME_COVERAGE_MATRIX.md`](docs/PROGRAMME_COVERAGE_MATRIX.md), [`docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md`](docs/programme/PORTFOLIO_EVALUATION_RECONCILIATION_2026-12-21.md).
- **Branches:** Active verified development integrates onto `dev`; pushes to `main` and releases/publications require explicit per-SHA owner approval.
- **Preserved Holds:** Omission firewall (`Fixation-OGLO`), `OGLO5_CONF_SEEDS_8`, Fixation-GLO frozen seeds (`2018..2042`) & freeze (`2f8b1ac9`), Mulvey `media-2.xlsx` provenance check (no synthetic substitution), and immutable sealed files listed in [`manifests/sealed_artifacts.json`](manifests/sealed_artifacts.json).
