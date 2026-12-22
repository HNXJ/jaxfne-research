# JaxFNE-Research — Portfolio Evaluation Reconciliation (2026-12-21)

- **Reconciled Baseline:** `dev@4fce9318` · `Fixation-OGLO` 3-area Prospective Blind Confirm v1 complete (`de7dcba5`, retired) · 5-area Stage 0 (`dba0fbb9`) & Opus-revised Stage 1 (`4fce9318`, `A5_S1_A1_M1_FF2p5` admissible, `OGLO5_CONF_SEEDS_8` locked)
- **Canonical Evaluation Authority:** `/home/hamm/workspace/dev/ocma/method/review_rubric.md` (prospective multidimensional $\mathcal{Q} = (V, E, C)$ + Communication; empirical PDF-only landmark calibration `n = 63`, Round 3 mean `87.5`, range `83–91`, `0/18 > 95`)
- **Governance:** No new universal numerical acceptance thresholds introduced; no retrospective portfolio rescoring; no iterative score-improvement loops; existing owner unanimous `>97` gate preserved pending explicit owner amendment.

---

## 1. Separate 7-Axis Diagnostic Evaluation (`LANSA v6`, `LANSA-SCZ`, `Fixation-GLO`)

*Evaluated qualitatively using OCMA's noncompensatory separation of validity ($V$), evidential strength ($E$), established contribution ($C$), potential contribution, empirical replication fidelity, communication, and publication readiness.*

| Dimension | **LANSA (v6)** (`a540020a`, verifier `b8d9aca7`) | **LANSA-SCZ** (`4fb2dc60`, verifier `b8d9aca7`) | **Fixation-GLO** (`2f8b1ac9`, frozen packet) |
|---|---|---|---|
| **1. Scientific validity ($V$)** | **`ACCEPT` (within biophysical forward-model scope).** Claims separate analytical identities, finite LSA/Kirchhoff forward operators, and empirical comparisons; 28 Lean 4.28.0 theorems (`T1–T14`) verify core linear/rank/spectral propositions; negative results (`P11` local-column theta, `P10` spatial-expansion null) preserved. | **`ACCEPT` (within mechanistic computational scope).** Marker-density vs synaptic-efficacy hypotheses cleanly separated; `SCZ-M2b` dual AMPA+NMDA graded `NULL_OR_INCONCLUSIVE` verbatim; external clinical validation (`SCZ-P0–P3`) held on missing `media-2.xlsx` rather than substituted. | **`ACCEPT` (within 288-neuron LIF computational scope).** Zero-shortcut causal architecture (`use_is_stim_flag=False`, `v4_direct_bypass=0.0`, `k_v=0.0`), independent seed-level inference (`n = 8`), retired blind confirmation seeds (`CONF_SEEDS_8`, `PRED_CONF_SEEDS_8`), and verbatim preservation of `P3 = FAILED`, `P-D = UNCONFIRMED`, `U-2` linear OOS failure (`oos_rmse = 2.014 Hz`), and `4/6` sloppy parameters. |
| **2. Evidential strength ($E$)** | **Strong computationally / bounded empirically.** Independent multi-seed mechanistic decompositions (`P0–P19`), 250-draw robustness (`94.8%` joint positive, `86.8%` positive slope), causal ablations (`P17c`), and cross-species Allen mouse vs macaque comparison (`P19`). Still limited by `P11` local-column theta gap, `P16`/`P18` partial baseline-shift attribution (`~68–70%` explained by per-seed wiring), and unmeasured endogenous ephaptic/recurrent sheet convergence. | **Moderate computationally / absent clinically.** Strong internal 4-way discrimination (`SCZ-M1–M4`) and `M3b` density×efficacy factorial (`MEAN_CONDUCTANCE_DOMINANT_WITH_DENSITY_SIGNATURE`). Weakened by `SCZ-M2b` `NULL_OR_INCONCLUSIVE` (`n = 5` underpowered/mixed charge attribution) and zero primary-data empirical validation (`media-2.xlsx` missing). | **Strong prospective computational evidence.** Two separate blind single-shot confirmations (`CONF_SEEDS_8`: `2×2 STD × Context` double dissociation & negative interaction `−2.053 Hz, p_sf = 0.0078`; `PRED_CONF_SEEDS_8`: `12/12` admissible, `5/6` predictions confirmed, within-seed `U-1` `r = −0.877 / ρ = −0.919, p_sf = 0.0078`). Bounded by `P-D` (`p_Holm = 0.0625`), `U-2` superlinear residual (`+7.37` vs `+4.20 Hz`), weak top-down feedback (`≤ 0.124 Hz`), and `4/6` sloppy FIM directions (`tau_STD` lower-bounded only). |
| **3. Established scientific contribution ($C$)** | **High.** Establishes that cytoarchitecture, dendritic morphology, compartment targeting, and signed collective current covariance jointly shape spectrolaminar organization — and falsifies missing distant-source power (`98.18%` captured at 5,000 neurons) as the dominant error source in the independent-source model. | **Moderate.** Demonstrates cleanly that superficial PV/SST density loss and synaptic efficacy reduction produce dissociable gamma vs coherence signatures in a cortical model, and isolates what remains indistinguishable (`M2b`). | **Substantial computational-mechanistic contribution.** Demonstrates a prospectively confirmed double dissociation in one autonomous spiking hierarchy: local STD generates sensory LO while antagonizing PFC GO (`−2.053 Hz`), and smooth contextual trace + plasticity generates sparse PFC GO. Generates falsifiable SOA, repetition-count, ITI, and joint-perturbation predictions. |
| **4. Potential scientific contribution** | **High** (transferable forward-model and formal-proof framework for laminar ephys across species, cell-type perturbations, and interareal loops). | **High if clinically validated** (direct bridge from Mulvey et al. postmortem cell-type findings to noninvasive/laminar electrophysiology once `media-2.xlsx` and healthy narrowband gamma are resolved). | **High if empirically tested** (novel bandpass SOA, non-monotonic `N_rep`, and superlinear joint-perturbation predictions; direct bridge to omission paradigms via `Fixation-OGLO`). |
| **5. Empirical replication fidelity** | **Partial / cross-area positive.** Positive `α/β` and `γ` correlations across `9/9` tested areas (Mendoza-Halliday et al. 2024) and qualitative Herrera et al. (2026) alignments, but superficial theta inversion (`P11`) fails in local columns and monkey-vs-mouse transfer relies on mixed species kinetics. | **Unvalidated against primary SCZ dataset.** Uses literature-level directional constraints; `SCZ-P0–P3` data-blocked on human-downloaded `media-2.xlsx`. | **Partial replication of `PMC11741236`.** Blind `CONF_SEEDS_8`: `5 REPRODUCED` (`P1, P2, P4, P5, P7`), `3 PARTIAL` (`P6, P8, P9`), `1 FAILED` (`P3`: `V1 S − M = −0.147 Hz`), `1 INCONCLUSIVE` (`P10`). Zero in vivo validation yet of the novel Block 10 predictions. |
| **6. Communication** | **High.** Mature `v6` manuscript + supplement, 12 main + 12+ supplementary figures, clear separation of machine-checked proofs from physical assumptions, zero Type-3/JSON leaks (`PUBLICATION_MANIFEST.json`). | **High.** Concise, transparent 4-figure manuscript with explicit `M2b` inconclusive framing and preserved negative/null bounds (`PUBLICATION_MANIFEST.json`). | **High.** Clean 15-page PDF (`0` unresolved refs/citations, blank metadata, 4 visually verified 300-DPI figures, `25/25` SHA-256 manifest). |
| **7. Publication readiness** | **Scientifically frozen (`a540020a`).** Ready for owner decisions on authorship/metadata, venue, and per-SHA `origin/main` promotion. | **Qualified for computational-model submission** (held separately on whether external `media-2.xlsx` validation is required prior to submission, plus owner metadata / `main` hold). | **Scientifically frozen (`2f8b1ac9`).** Ready for owner decision packet `D1–D4` (metadata, venue/preprint, per-SHA `main`, optional post-freeze extensions). |

---

## 2. Audit of the Historical Unanimous `>97` Gate (Preserved Pending Owner Amendment)

*Historical records preserved verbatim with exact SHAs — **not** presented as current scientific quality estimates:*
- `LANSA v6`: `99.25` mean (`99 / 99 / 100 / 99`, `min = 99`) at `a540020a` (PASS).
- `LANSA-SCZ`: `99.25` mean (`99 / 99 / 100 / 99`, `min = 99`) at `4fb2dc60` (PASS).
- `AGSDR`: `99.00` mean (`98 / 99 / 100 / 99`, `min = 98`) at `4fb2dc60` (PASS; later CRN/checkpoint fix at `5da126c7`).
- `Fixation-GLO`: Pre-overhaul `77.3` at `0eb0d40` (stale; **UNSCORED** under the unanimous `>97` gate after freeze at `2f8b1ac9`).

### Diagnostic Comparison Against OCMA Empirical Landmark Calibration
Under OCMA's strict PDF-only landmark calibration (`n = 63` high-effort reviews across 6 published landmarks: `Deistler 2025`, `Kriegeskorte 2009`, `Mendoza-Halliday 2024`, `Kopell 2000`, `Miller 2018`, `Bastos 2012`), Round 3 scored mean **`87.5`**, range **`83–91`**, with **`0/18` scores `> 95`**.

| Failure Mode | Observed Evidence in Historical `>97` Gate | Assessment |
|---|---|---|
| **Score saturation (ceiling collapse)** | Three distinct programmes with sharply different evidential completeness (`LANSA v6` cross-area + 28 Lean theorems vs `LANSA-SCZ` unvalidated clinically + `M2b` inconclusive vs `AGSDR` `0/5` Beat-All negative) all clustered in `98–100` (`99.25 / 99.25 / 99.00`), exceeding every landmark paper by `+8–12` points. | **Strongly present.** A `98–100` band compresses away meaningful differences in evidential strength ($E$) and empirical replication. |
| **Compensatory inflation** | High editorial polish, Lean proof counts, and transparent limitation disclosures appear to offset missing empirical validation (`SCZ-P0–P3`) or inconclusive discrimination (`SCZ-M2b`), allowing all axes to reach `19–20/20`. | **Present.** Violates OCMA's noncompensatory rule separating validity ($V$), evidence ($E$), and contribution ($C$). |
| **Claim-narrowing inflation** | Explicitly bounding claims around `NULL_OR_INCONCLUSIVE` (`SCZ-M2b`) or `0/5` Beat-All (`AGSDR P5c–P5e`) repairs validity ($V$), yet under the `>97` gate ("zero known defects") also lifted total scores to `99.00–99.25` — treating corrective scoping as equivalent to landmark positive discovery. | **Present.** Matches the exact claim-narrowing risk identified in `review_rubric.md` §"Evaluation Rules & Guardrails" #2. |

**Rule status:** Per owner authority, the existing unanimous `>97` gate remains **preserved verbatim** as a historical/owner rule pending an explicit owner amendment. No replacement numeric threshold is enacted here.

---

## 3. Fixation-OGLO — Concrete Milestones & Open Scientific Questions

*(Replaces the prior inferred `~32/100` maturity estimate with verifiable milestone state. Strict blind firewall active: `empirical_omission_data_accessed = False`, `OGLO_CONF_SEEDS_8 = [3027..3034]` reserved.)*

### Completed Milestones
- [x] **Canonical 12-condition paradigm & disjoint seed guards** (`jomission/fixation_oglo/oglo_paradigm.py`, `OGLO_DEV_SEEDS_8 = [3018..3025]`, `OGLO_CONF_SEEDS_8 = [3027..3034]` blocked, Fixation-GLO `[2018..2042]` blocked).
- [x] **Stage 0 pre-execution spec & blind omission screen (`66444151` → `e385ab34`, critic `fa23300f`: `QUALIFIED_WITH_MINOR_EDITS`):**
  - Confirmed Sensory-Gating Paradox (`M0_Frozen_B8A`: `gate_O = 0.012`, `O_temp_PFC = −0.09 Hz`) and Blank-Delay False-Alarm Trap (`M1_Ungated_NegPE`: `gate_D = 1.000`, `sel = 0.000`).
  - Demonstrated selective omission gating over blank delays in both `M2_EntrainedOsc_Gate` (`gate_D = 0.123, gate_O = 0.651, sel = +0.528, O_temp_del = +1.44 Hz`) and `M3_CascadeRatio_Gate` (`gate_D = 0.001, gate_O = 0.338, sel = +0.337, O_temp_del = +0.84 Hz`) while preserving intact `LO_V1 = +1.70 Hz`.
- [x] **Stage 1 pre-execution spec, convex PE, ITI quench & detune ablation (`8252849c` → `94ec3342`, critic `5269a72a`: `QUALIFIED_WITH_MINOR_EDITS`):**
  - **Theorem OGLO-1 verified analytically** (linear L1 blind at matched drive and negative under STD `−0.0600`; `quad +0.2232`, `thresh +0.3800`).
  - **Causal frequency entrainment confirmed (8/8 seeds):** `S1_M2_Quench_Quad − S1_M2_Detune_Ablation` gives `selectivity = +0.7125` (`p_sf = 0.0078`) and `O_temp_vs_delay_PFC = +2.4454 Hz` (`p_sf = 0.0078`).
  - **Position-dependent identity split discovered:** Convexity boosts `p2` `O_ident_PFC` 4–5× (`+0.159 → +0.800 Hz` Quad, `+0.650 Hz` Thresh) while deepening negative `p3` (`−0.595 → −1.111 / −1.132 Hz`). `S1_M3_Cascade_Quad` is positive at all 3 positions (`+0.036 / +0.139 / +0.222`, pooled `+0.132 Hz, p_sf = 0.1016`).
  - **Diagnosed `fx` carryover (`0.629` vs analytical `0.000`):** asymmetric ITI decay of `prev_ev` (`→ 0`) vs un-decayed `r_v4_ab`.

- [x] **Stage 2 blind screen (`d7cc9902` → completed `415.0 s`, critic `28df4033`: `QUALIFIED_WITH_MINOR_EDITS`):**
  - **Dynamic-vs-static STD (`S2_D − S2_C`) resolves `p3` negative `O_ident_PFC` (8/8 seeds):** Removing dynamic V1 STD (`x_std=0.7517, x_ms=0.4361`) flips `p3` `O_ident_PFC` from `−1.113` to **`+0.521 Hz`** (`+1.6343 Hz, p_sf = 0.0078`) and pooled `O_ident_PFC` from `−0.203` to **`+0.568 Hz`** (`+0.7714 Hz, p_sf = 0.0078`), tracking `diff_pred_l2_sq` (`p3: −0.192 → +0.066`, shift `+0.2581, p_sf = 0.0078`) while intentionally collapsing `LO_V1` (`+1.70 → +0.04 Hz`). Same mechanistic antagonism as Fixation-GLO!
  - **`p4` remains negative even without STD (`S2_D: −0.466 Hz`):** `main_sum = 0.889` vs `ctrl_sum = 1.185` (`diff_sum = −0.296`, `diff_l2 = −0.121`, `ctrl_h_norm = 1.584 > main_h_norm = 1.356`) despite higher `main_sharp` (`0.890` vs `0.592`).
  - **Stage 1 `fx` step-kick hypothesis cleanly falsified:** Symmetric ITI decay drives `fx_t0_ev_sum = 0.0`, and `gate_pos`-gated smooth onset gives exact null `S2_C − S2_B = 0.0000 (p_sf = 1.0000)`, yet `fx_t0_amp = 0.568` (`S2_C`, nearly 5× `amp_th = 0.12`) because `(ox, oy)` oscillator carryover returns **in phase** across the integer-multiple `2.0 s` ITI (`= 2 × 1.0 s`).
  - **Causal frequency entrainment re-confirmed (8/8 seeds):** `S2_C − S2_E` gives `selectivity = +0.7114` (`p_sf = 0.0078`) and `O_temp_vs_delay_PFC = +2.4457 Hz` (`p_sf = 0.0078`).

- [x] **Stage 3 blind screen (`552f9654` → completed `485.4 s`, critic `e364d7e3`: `QUALIFIED`):**
  - **Scale-free `fx` quenching (`S3_B`):** `fx_mean_gate_neg = 0.000` (zero trial-boundary resets!), flipping `O_temp_vs_fx_PFC` from `−2.42 Hz` (Stage 2) to **`+1.99 Hz`** (`S3_B`), **`+1.82 Hz`** (`S3_C`), and **`+3.71 Hz`** (`S3_D`).
  - **Theorem OGLO-2 divisive basis normalization (`S3_C − S3_B`, 8/8 seeds, all `p_sf = 0.0078`):** `p2 +0.183 Hz`, `p3 +0.625 Hz`, `p4 +0.749 Hz`, `pooled +0.519 Hz`, `diff_pred_sum_p4 +0.1004` — lifting `S3_C` (dynamic STD intact, `LO_V1 = +1.70 Hz`) to `O_ident_PFC = +1.00 / −0.49 / +0.46 / +0.32 Hz` (`fx = 0.000, D = 0.117, O = 0.658, sel = +0.541, O_fx = +1.82, O_del = +1.48 Hz`).
  - **All-positive `p2/p3/p4` under static STD (`S3_D`):** `O_ident_PFC = +2.23 / +0.94 / +0.77 Hz` (pooled **`+1.31 Hz`**; `S3_D − S3_C`: `p2 +1.233, p3 +1.433, pooled +0.992 Hz, p_sf = 0.0078`), confirming dynamic V1 STD as the remaining source of `p3` negativity.
  - **Causal frequency entrainment (`S3_C − S3_E`, 8/8 seeds, all `p_sf = 0.0078`):** `selectivity = +0.7870`, `O_temp_vs_fx_PFC = +1.1052 Hz`, `O_temp_vs_delay_PFC = +2.3895 Hz`.

- [x] **Stage 4 final blind dev qualification (`29022e6f` → completed `673.1 s`, `SYNTHESIS_FIXATION_OGLO_STAGE4_DEV_QUAL_V1.md`):**
  - `S4_A_Ref_S3C` reproduced Stage 3 `S3_C` bit-for-bit (`fx = 0.000, D = 0.117, O = 0.658, sel = +0.541, O_fx = +1.82, O_del = +1.48, O_ident = +1.00/−0.49/+0.46/+0.32 Hz, LO_V1 = +1.70 Hz`).
  - **Symmetric entrainment bandpass & amplitude-matched no-phase control (all `p_sf = 0.0078`, 8/8 seeds):** `0.75 Hz` (`sel = +0.422`), **`1.00 Hz` (`+0.541`)**, `1.25 Hz` (`−0.412`), `1.50 Hz` (`−0.245`), no-phase duty-matched (`−0.001, O_del = −0.28 Hz`).
  - **`531 ms` (`532/500 ms`) canonical grid robustness (`S4_G`, zero retuning):** `fx = 0.000, sel = +0.352, O_fx = +1.28, O_del = +0.81, O_ident = +0.76/−0.37/+0.39/+0.26 Hz, LO_V1 = +1.63 Hz`.
  - **4-layer `p3` diagnosis:** Prediction magnitude (`log_mag_term = −0.272`, `>100%` of `log_l2_rat = −0.222`) under peak `x_std` depression (`0.689` vs `0.730`) and `cos(h_p3, h_p4) = 0.698` trace overlap — not basis geometry (`Δh_norm = −0.023`) or readout collapse (`||W_p||_F = 1.67 > 1.35`).
  - **Honest `S4_B` rate-matching caveat:** Single-pass static clamping `(0.7361, 0.3504)` under-drove `V4`/`PFC` (`1.5 / 3.1 Hz`, `all_pass = False`), yet `p3` still flipped `−0.49 → +0.05 Hz` (`p_sf = 0.0156`). Stage 3 `S3_D` (`0.7517, 0.4361`) stayed fully admissible (`all_pass = True`, `+2.23/+0.94/+0.77 Hz`).
  - **Prepared (NOT executed):** `SPEC_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md` + fail-closed `run_fixation_oglo_prospective_confirm_v1.py`.

- [x] **3-Area Prospective Blind Confirmation v1 (`de7dcba5` → `results/fixation_oglo/fixation_oglo_prospective_confirm_v1.json`, `668.0 s`, `OGLO_CONF_SEEDS_8 = [3027..3034]` permanently retired; `SYNTHESIS_FIXATION_OGLO_PROSPECTIVE_CONFIRM_V1.md`):**
  - **7/7 arms `admissibility.all_pass = true`** (including rate-preserving static-STD `S4_B` at `0.7517 / 0.4361`, `E(p1–p4)` within `~0.11 Hz` of `S4_A`).
  - **F1 confirmed:** `fx = 0.0001`, `D = 0.1238`, `O = 0.6503`, `sel = +0.5264`, `O_fx = +1.525 Hz`, `O_del = +1.243 Hz` (both `p_Holm = 0.0156`).
  - **F2 confirmed:** `p2 = +0.700`, `p3 = −0.547`, `p4 = +0.513`, `pooled = +0.222 Hz` (`p_Holm = 0.0313 / 0.0313 / 0.0313 / 0.0469`).
  - **F3 confirmed:** `LO_V1 = +1.734`, `LO_V4 = +3.899`, `LO_PFC = +6.424 Hz` (all `p_Holm = 0.0234`).
  - **F4 (discrete Holm floor noted verbatim):** All 7/7 contrasts achieved `8/8` unanimous `p_sf = 0.0078125` (`global BH q = 0.00833`), hitting the exact discrete Holm floor `7/128 = 0.05469` at `m = 7, n = 8`. Static STD flips `p3` `−0.547 → +0.560 Hz` (`+1.1071 Hz`, `8/8`) while collapsing `LO_V1` (`+1.734 → +0.046 Hz`). `531 ms` grid preserves `fx = 0.0002, sel = +0.3362, O_fx = +1.032, O_del = +0.639, LO_V1 = +1.660 Hz`.
- [x] **5-Area Augmented Blind Developmental Screen — Stage 0 (`dba0fbb9` → `results/fixation_oglo/fixation_oglo_5area_stage0_v1.json`, `548.1 s`, `V1→V4→TEO→FEF→PFC`, `480` LIF neurons, disjoint `OGLO5_DEV_SEEDS_8 = [4018..4025]`):**
  - **`A5_M1_S3C_1p00Hz`:** `gate = 0.0006 / 0.1081 / 0.6678 / +0.5596`, `PFC(O_fx / O_del / O_id) = +3.713 / +3.277 / +1.172 Hz`, `FEF(O_fx / O_del / O_id) = +1.423 / +1.216 / +0.436 Hz`, `LO_V1 = +1.783 Hz`; all **10/10** paired contrasts (`M1 − M0/M2/M3`) `8/8` unanimous (`p_sf = 0.0078125`).
  - **Honest admissibility flag:** `rates_E_in_2_20_hz = False` across all 4 arms because intact `p4 PFC E` sits just above ceiling (`20.31–21.00 Hz`; active `p1–p4` mean `16.4–16.8 Hz`).

- [x] **5-Area Augmented Blind Developmental Screen — Stage 1, Opus-Revised (`4fce9318` → `results/fixation_oglo/fixation_oglo_5area_stage1_v1.json`, `960.4 s`, `SYNTHESIS_FIXATION_OGLO_5AREA_STAGE1_V1.md`, `OPUS_ARGUMENT_FIXATION_OGLO_5AREA_STAGE1_2026-12-21.md`):**
  - **`A5_S1_A1_M1_FF2p5` (`FEF→PFC: 2.8 → 2.5`) & matched null `A5_S1_A2_M0_FF2p5` both pass all admissibility** (`p4 PFC E = 19.69 / 19.19 Hz`, `all_pass = true`). Sensitivity `A5_S1_A3_M1_INH1p40` fails (`20.72 Hz`).
  - **U-shaped response resolves `p4` overshoot:** `A1 PFC p1/p2/p3/p4 = 17.99 / 11.89 / 13.39 / 19.69 Hz` (onset → STD-depressed → local oddball `B` rebound, not a monotonic ramp).
  - **`5/6` primary contrasts clear `m = 6` exact Holm (`6/128 = 0.046875 < 0.05`):** `A1−A2` `sel = +0.5827`, `PFC O_del = +3.1155 Hz`, `PFC O_id = +1.0166 Hz`, `FEF O_del = +1.2753 Hz`, `A1−A4 sel = +0.0839` (`p_Holm = 0.04688`); `A1−A4 PFC O_del = −0.0769 Hz` (`p_Holm = 0.51562`).
  - **Tempo-transfer falsifier (`A4`: `400/400 ms` = `800 ms` SOA, `f_osc = 1.00 Hz`) did NOT trigger** (`sel = +0.4756`, `PFC O_del = +3.03 Hz`, `p4 PFC E = 22.07 Hz`).

### Remaining Open Scientific Questions
1. **Owner authorization for 5-area prospective confirmation on `OGLO5_CONF_SEEDS_8 = [4027..4034]`** (`A5_S1_A1_M1_FF2p5`, strictly `m <= 6` primary contrasts; note `0.31 Hz` headroom below `20.0 Hz` ceiling).
2. **Input-entrained / phase-resetting oscillator** to replace fixed `f_osc = 1.00 Hz` and test wider SOA range; investigate `FB_SCALES_5` top-down feedback only with predeclared leak criterion (deferred).
3. Final owner decisions `D-OM-1..3` (long-term paradigm defaults).
4. Empirical omission unblinding against `/mnt/f/nwb-omission` (strictly locked pending explicit owner authorization).
5. Draft manuscript, figures, Lean 4 theorems (beyond existing `OMISSION_MATHEMATICAL_SPEC` Theorems 1–3), and provenance manifest.

---

## 4. Planned Bounded Extension: `FIXATION-GLO-WX-CORRESP-V1` *(Unstarted Separate Lineage — Preserves Frozen `2f8b1ac9`)*

Frozen `Fixation-GLO` (`2f8b1ac9`) is **not modified or reopened**. Any future extension addressing the empirical correspondence gaps in Westerberg–Xiong et al. (`PMC11741236`) runs as a separate pre-registered lineage on **fresh disjoint seeds** (proposed: `WX_EXT_DEV_8 = [2050..2057]`, `WX_EXT_CONF_8 = [2060..2067]`, separate from all retired `2018..2042` and OGLO `3018..3034` sets).

| Pillar | Target `PMC11741236` Gap | Minimal Bounded Experiment | Failure / Guard Condition |
|---|---|---|---|
| **1. Matched observation operators** | `P6` (`PARTIAL`: 3-area median `1.56%` vs `PFC 8.85%`), `P8` (`PARTIAL`: spike-only GC), `P10` (`INCONCLUSIVE`) | Compute matched mouse-mean vs monkey-SEM normalizations, area-conditional vs pooled-median sparsity, trial-count-matched subsampling, and LFP/CSD/MUA forward operators alongside spike counts on identical trajectories. | Report operator-induced shifts transparently without altering frozen `CONF_SEEDS_8` verdicts. |
| **2. Selective top-down feedback propagation** | `P7`, `P8` (`LO ΔGC_late = −0.274`, `PFC → V4 ≤ 0.124 Hz`), `P9` (`PFC PV/E = 0.326`) | Compare frozen additive AMPA feedback (`B8_A`) against disinhibitory (`VIP/SST`) or apical-tuft gated `PFC → V4 → V1` feedback, measuring direct paired `Intact − Ablate` effects on `P8` early/late `ΔGC` and `V4/V1` latency inversion. | Reject any variant that induces ubiquitous `V1` population GO (`|V1|/|PFC| ≥ 0.15`, violating `P5`) or pushes `PV/SST` GO tracking `≥ 0.50 × E`. |
| **3. Laminar recruitment (`V1 S − M`)** | `P3` (`FAILED`: `V1 S − M = −0.147 Hz [−1.169, 0.875]`) | Test isolated `V1 L4 → L2/3` gain, recurrent `L2/3` amplification, and laminar STD placement (avoiding the prior `B5_D`/`B8_B` trade-off that leaked `V1` GO and burst `PFC_tgt`). | Preserve `P5` `V1` GO silence, `PFC_tgt ΔP4 < 30 Hz`, and `E` rates in `[2, 20] Hz`. |

---

## 5. Ranked Scientific Actions (Expected Discrimination per Cost)

1. **Launch `Fixation-OGLO` Stage 3 (blind, `OGLO_DEV_SEEDS_8`)** — calibrate oscillator amplitude threshold/normalization against realized `fx_t0_amp = 0.568` and resolve `p4` `ctrl_sum = 1.185 > main_sum = 0.889` before seeking confirmation authorization.
2. **Resolve `LANSA-SCZ` primary-data blocker (`media-2.xlsx`) & healthy narrowband gamma** — highest leverage jump in `E` and empirical fidelity for `LANSA-SCZ` (`SCZ-P0–P3`).
3. **Owner decisions on frozen manuscripts (`LANSA v6 a540020a`, `Fixation-GLO 2f8b1ac9`, `LANSA-SCZ 4fb2dc60`)** — authorship/metadata (`D1`), venue/preprint (`D2`), and per-SHA `origin/main` promotion (`D3`).
4. **Launch `FIXATION-GLO-WX-CORRESP-V1` (optional, fresh seeds `[2050..2057]`)** — addresses `P3` (`V1 S − M`), matched observation operators, and selective top-down feedback without modifying frozen `2f8b1ac9`.
5. **Authorize `Fixation-OGLO` confirmation (`OGLO_CONF_SEEDS_8`) & empirical unblinding** — only after Stage 2 qualifies a clean candidate mechanism.
