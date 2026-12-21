# Pre-Execution Specification: Fixation-GLO Original Paper Mechanistic Replication Matrix

- **Date:** 2026-12-20
- **Baseline:** `b75c76b2` (`origin/dev`, clean)
- **Primary Empirical Reference:** Westerberg, J. A., Xiong, Y. S., Nejat, H., Sennesh, E., ..., Maier, A., & Bastos, A. M. (2025-09-25, bioRxiv v4, PMCID `PMC11741236`, DOI `10.1101/2024.10.02.616378`), *"Hierarchical substrates of prediction in visual cortical spiking"*.
- **Strategic Objective:** Realign Fixation-GLO to its primary scientific objective: mechanistic replication of the original GLO paper's local–global oddball dissociation in a physiologically constrained, autonomous cortical hierarchy (`V1 -> V4 -> PFC`). Autonomous fixation, lead compensation, population covariance, synaptic filtering, network stabilization, and contextual memory are preserved enabling mechanisms, not terminal scientific objectives.
- **Hard Boundaries:**
  - Development seeds ONLY: `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]`. `seed 2026` is permanently retired from blind confirmation.
  - Omission firewall strictly intact: zero `STIMULUS_OMITTED` / `'X'` tokens, zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`, `Fixation-OGLO` strictly locked.
  - No hardcoded LO/GO detectors, condition labels, target-informed routing, or privileged contextual variables; `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0` on all neural arms.
  - Seal-before-run: commit and push this specification to `origin/dev` before executing Block 1.

---

## 1. Exact Empirical Paradigm & Estimand Specification (`PMC11741236`)

- **Sequences:** 4-stimulus sequences of two drifting grating orientations (`45°`, `135°`; `0.8` Michelson contrast; `x`/`y` counterbalanced across subjects):
  - Local oddball (LO): `x-x-x-y` (habituated)
  - Global oddball (GO): `x-x-x-x` (never shown during habituation)
- **Timing:** `500 ms` pre-sequence fixation + `4 × (500 ms stimulus + 500 ms blank)` = `4,500 ms` total trial (`westerberg_xiong_500ms`).
- **Block Structure:**
  - Habituation block: `x-x-x-y` only (emp: 2,000 trials in mice over 5 sessions; 2,850 trials in monkeys over 3 sessions).
  - Main block: `80% x-x-x-y` (habituated LO) / `20% x-x-x-x` (rare GO).
  - Control block: `50% x-x-x-x` (GO control) / `50% y-y-y-y` (LO control).
  - Context-probability control (`ED Fig. 7`): `p_LO ∈ {100%, 80%, 12.5%}`.
  - Randomized block (`RRRR`) for feature selectivity index: `(R_LO - R_GO) / (R_LO + R_GO)`.
- **Primary Contrast Estimand:** Double contrast controlling for drift and short-term adaptation:
  $$\Delta_{\mathrm{LO}} = (P_4 - P_3)_{\mathrm{main,xxxy}} - (P_4 - P_3)_{\mathrm{ctrl,yyyy}}, \qquad \Delta_{\mathrm{GO}} = (P_4 - P_3)_{\mathrm{main,xxxx}} - (P_4 - P_3)_{\mathrm{ctrl,xxxx}}.$$
  Note exact physical stimulus matching at `P4` (`y` for LO, `x` for GO).
- **Smoothing & Normalizations (both computed):**
  - `50 ms` moving-mean window on `10 ms` binned spike rates (`0..500 ms` of P3 and P4, plus `-100..0 ms` pre-P4 for GC).
  - Raw firing-rate difference (Hz).
  - Mouse-style normalization: divide instantaneous unit firing rate by unit mean activity.
  - Monkey-style normalization: divide by unit trial-wise SEM (z-score).
- **Statistical & Timing Definitions:**
  - **Population significance:** 1D nonparametric cluster-based permutation test (`α = 0.05` both stages, contiguous cluster `≥ 25 ms`).
  - **Single-unit prevalence & onset latency:** per-unit two-sided `t`-test across `0..500 ms`, first contiguous significant cluster `≥ 10 ms`. Report **positive-modulated**, **negative-modulated**, and **any-modulated** percentages separately.
  - **Directed connectivity (`ED Fig. 11`):** bivariate Granger causality asymmetry (`FF - FB`) across area-pooled spike time series in baseline (`-100..100 ms`), early (`100..300 ms`), and late (`300..500 ms`) windows relative to P4 onset.

---

## 2. Proposition-to-Experiment Matrix (`P1`–`P10`)

Each proposition is graded independently using `{REPRODUCED, PARTIAL, FAILED, INCONCLUSIVE, UNASSESSABLE}`:

| ID | Empirical Proposition (`PMC11741236`) | Exact Empirical Finding | Model Observable & Frozen Criterion |
|---|---|---|---|
| `P1` | **LO ubiquity & magnitude** (`Fig. 2a,c,d`) | Present in all areas (mice & monkeys); `+60–98%` (mice), `+43–93%` (monkeys); median unit prevalence `51%` (mice), `65%` (monkeys). | `REPRODUCED`: sig. pop. LO in all 3 areas (`V1, V4, PFC`), positive mean magnitude, median unit prevalence `≥ 50%`. `PARTIAL`: positive & sig. in `≥ 2/3` areas or prevalence `25–50%`. `FAILED`: absent/negative in `≥ 2/3` areas or prevalence `< 25%`. |
| `P2` | **LO feedforward latency gradient** (`Fig. 2b`) | Ascending progression within ~150 ms (`R²=0.83, P=0.006` mice; `R²=0.88, P=0.004` monkeys). | `REPRODUCED`: `lat(V1) < lat(V4) < lat(PFC)` with positive hierarchy slope (`p_sf < 0.05` across `DEV_SEEDS_8`) and `lat(V1) ≤ 150 ms`. `PARTIAL`: positive slope with partial ordering or `p_sf ≥ 0.05`. `FAILED`: zero/negative slope. |
| `P3` | **LO V1 superficial (L2/3) enrichment** (`Fig. 2e`) | Most prominent in V1 L2/3 (`S`) in both species compared to L4 (`M`) and L5/6 (`D`). | `REPRODUCED`: in V1, `LO(S) > LO(M)` and `LO(S) > LO(D)` (seed-level contrast `p_sf < 0.05`). `PARTIAL`: `LO(S)` highest on mean but `p_sf ≥ 0.05`. `FAILED`: `M` or `D` exceeds `S`. |
| `P4` | **LO context-probability independence** (`ED Fig. 7`) | No universal inverse scaling with `p_LO ∈ {100%, 80%, 12.5%}` (only monkey V4 exception; mouse V1 showed opposite/potentiation). | `REPRODUCED`: V1 LO does **not** scale strictly inversely (`LO(12.5%) ≤ LO(100%)` or non-monotonic / weak slope) in V1 and ≥ 1 other area. `PARTIAL`: mixed across areas. `FAILED`: strong monotonic inverse scaling `LO(12.5%) > LO(80%) > LO(100%)` across all 3 areas. |
| `P5` | **GO anatomical restriction** (`Fig. 3a`) | Restricted to higher-order areas (`LM, AM, PM` mice; `V3, MT, 8A, PFC` monkeys); **absent at pop. level in V1** (and V2/V4/MST monkeys, RL/AL mice). | `REPRODUCED`: sig. pop. GO in `PFC` (and optionally `V4`) **and** non-significant / near-zero pop. GO in `V1` (`|V1 GO / PFC GO| < 0.15`). `PARTIAL`: `PFC > V4 > V1` gradient but `V1` still sig. or `> 0.15 × PFC`. `FAILED`: absent in `PFC` or strong ubiquitous GO in `V1`. |
| `P6` | **GO single-unit sparsity** (`Fig. 3b`) | Sparse across areas: median `7%` (mice), `8%` (monkeys). | `REPRODUCED`: median single-unit GO prevalence across areas in `[2%, 20%]` and strictly `<< LO` prevalence (`GO_prev / LO_prev ≤ 0.35`), reporting `+` vs `-` polarity separately. `PARTIAL`: median in `(20%, 35%]` or `< 2%` while `PFC > 0`. `FAILED`: ubiquitous (`> 35%`) or completely absent (`0%`). |
| `P7` | **GO non-feedforward / feedback timing & interaction** (`Fig. 3c,d`) | No ascending feedforward GO latency gradient; extragranular (`S/D`) only; lower-order onset **after** higher-order (`PFC 111 ms < V3/MT 135 ms`; `AM/PM 337 ms < LM 401 ms`). | `REPRODUCED`: direct interaction `slope_LO - slope_GO > 0` (`p_sf < 0.05`), `slope_GO ≤ 0` (non-FF), and extragranular `S/D` GO exceeds granular `M` GO in GO-active areas. `PARTIAL`: interaction positive or extragranular dominance without full timing inversion. `FAILED`: ascending FF GO gradient (`slope_GO > 0`, `p_sf < 0.05`) or granular-dominated GO. |
| `P8` | **Directed connectivity dissociation** (`ED Fig. 11`) | Granger causality `FF - FB` increases relative to baseline in LO (early `100–300 ms` & late `300–500 ms`), **no FF increase** during GO (`P > 0.01`). | `REPRODUCED`: LO `ΔGC(FF - FB) > 0` (`p_sf < 0.05` in early or late window) **and** GO `ΔGC(FF - FB) ≤ 0` (or `LO ΔGC > GO ΔGC`, `p_sf < 0.05`). `PARTIAL`: differential `LO ΔGC > GO ΔGC` but GO still FF-positive. `FAILED`: GO increases FF GC as strongly as or more than LO. |
| `P9` | **E vs I cell-type recruitment dissociation** (`Fig. 4c,d`) | PV and SST increase firing during LO P4 (mixed E & I); at pop. level PV, SST (mice) and pan-I (monkeys) show **no significant GO modulation** (no subtractive predictive suppression). | `REPRODUCED`: PV and SST show positive sig. LO P4 modulation **and** non-significant / small pop. GO (`|I_GO| < 0.25 × |E_GO|` in GO-active areas, no sign-inverted suppression). `PARTIAL`: LO positive in PV/SST and GO weaker in I than E (`0.25–0.50×`), or only one interneuron type passes. `FAILED`: strong pop. GO in PV/SST tracking E (`≥ 0.50×`) or sign-inverted inhibitory suppression. *(Nonsignificance ≠ equivalence; report effect size & CI.)* |
| `P10` | **Trial-by-trial adaptation & early-vs-late GO** (`ED Fig. 10`) | Early main-block GO strongest only in V4 (monkeys) and PM (mice), not uniformly before/after in hierarchy. | `INCONCLUSIVE` / descriptive unless clear testable contrast: quantify habituation decay across trials and `first-5` vs `remaining` GO trials in `V1, V4, PFC` (flagging whether early enhancement is localized vs uniform). |

---

## 3. Explicit Discrepancy Audit (Owner Table & Prior `p2` Model vs `PMC11741236`)

1. **`P4` (LO probability scaling):** Prior `p2` treated monotonic inverse `p_LO` scaling in `V1/V4/PFC` (`V1: +0.50 → +1.23 → +4.30 Hz`) as a match. `PMC11741236` (`ED Fig. 7`) found **no inverse scaling in V1 or most areas** (mouse V1 actually showed enhanced responses to *more predictable* LOs).
2. **`P5` (V1/V4 population GO):** Prior `p2` produced strong population GO across all 3 areas (`V1 +3.30 Hz`, `V4 +7.24 Hz`, `PFC +11.50 Hz`). `PMC11741236` (`Fig. 3a`) found population GO **absent in V1** (and monkey V4).
3. **`P6` (GO single-unit sparsity):** Neither the owner summary table nor prior `p2` evaluated single-unit GO sparsity against the `7%` (mice) / `8%` (monkeys) target (`Fig. 3b`) or separated positive vs negative modulation polarity.
4. **`P9` (PV/SST GO recruitment):** Prior `p2` produced strong positive PV (`+9.85 Hz`, `PV/E = 0.86`) and SST (`+5.13 Hz`) GO modulation and called it a match. `PMC11741236` (`Fig. 4d`) reported **no significant population-level PV, SST, or pan-inhibitory GO modulation** (refining "no necessary inhibitory preference").
5. **`P7`/`P8` (Interaction & Granger causality):** Prior `p2` did not compute direct Oddball-Type × Hierarchy latency interactions or bivariate Granger causality (`ED Fig. 11`).

---

## 4. Capability Inventory & Architectural Audit (`jomission/fixation_boat/glo_full288.py`)

**Verified Enabling Capabilities (preserved):**
- Stabilized 288-neuron exact-exponential conductance-based LIF hierarchy (`V1_E=13.26, V4_E=9.33, PFC_E=4.49 Hz` dev; `dt ∈ {2.0, 1.0, 0.5} ms`).
- `zero_u_ab_oracle_in_pfc = True` (PFC reads strictly delayed `V4_S` spikes).
- Autonomous active fixation controller `C4_LT_Pop20_IndepNoise` (`k_v = 0.0`, zero visual–mechanical leakage, confirmed covariance control resource & Lean 4 22/22 theorems).

**Three Architectural Shortcuts Audited in Block 1 (`M_Base_288_AsIs` vs `M_Base_288_StrictCausal`):**
1. `is_stim_f` external stimulus-clock gate (`glo_full288.py:358,364,366,429,439`).
2. Direct attenuated sensory bypass `0.045 * eff_ab` into `V4_M` (`glo_full288.py:331-334`).
3. Unsupervised mismatch projection `err_ab = max(0, r_v4_norm - pred_ab)` directly into `PFC_{S,D}` (`glo_full288.py:366`).

Block 1 evaluates the exact unmodified `glo_full288.py` baseline (`M_Base_288_AsIs`) side-by-side with `M_Base_288_StrictCausal` (removing shortcuts 1 & 2) on `DEV_SEEDS_8` with **zero target-driven tuning** before any mechanistic intervention.
