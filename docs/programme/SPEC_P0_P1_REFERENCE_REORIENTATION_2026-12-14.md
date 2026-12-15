# Pre-Sealed Specification: P0 Asset Recovery & P1 Reference-Driven Scientific Development (LANSA & Fixation GLO)

- **Date:** 2026-12-14
- **Baseline:** `1babd603110741d542dd8fb1a9c49d5ac187ee11` (`origin/dev`)
- **Governance:** Owner authorization (2026-12-14) accepting the reference-driven manuscript architectures and panel-correspondence audit, authorizing P0 asset recovery and P1 scientific development for both `LANSA` (`Herrera et al. 2026`) and `Fixation GLO` (`Westerberg–Xiong et al. 2025`), while preserving all owner holds.
- **Hard Locks (Enforced by Guard & Tests):**
  - `seed 2026` strictly untouched (`assert int(seed) != 2026`).
  - `G-FIXATION-OGLO` execution and all omission conditions (`X`, `STIMULUS_OMITTED`) strictly forbidden; zero access to unpublished empirical omission outcomes.
  - `k_v = 0.0` on all non-oracle motor arms; zero visual–mechanical force leakage.
  - `manifests/sealed_artifacts.json` entries and frozen manuscripts (`paper/jomission_lansa_v2*`, `paper/jomission_lansa_v3_herrera/`, `paper/jomission_fixation_v*`, `paper/jomission_fixation_glo_v1/`) untouched.

---

## 1. P0 Asset Recovery & Dual-Protocol Infrastructure (Zero New GPU Sims)

### 1.1 LANSA P0 (`scripts/run_lansa_p0_asset_recovery_and_emd.py`)
- **Output:** `results/lansa_divergence/lansa_p0_asset_recovery_and_emd_v1.json`
- **Recoverable Asset Inventory:** Catalogs verified empirical macaque V1 and 11-area `PROTO` SL maps (`paper/jomission_lansa_v2_12/`), Chen 2023 macaque laminar cell-type fractions, `lansa_herrera_phase2_v1.json` protocol outputs, and saved `results/laminar_e2/t8_ref_n4000_s{1,2,3}_T8.npz` archives.
- **Offline EMD / Hilbert–Huang Harmonic Test (Herrera Suppl. Fig. 2 counterpart):**
  - Input: saved `M` (L4) population firing rates binned at `2 ms` (`fs = 500 Hz`, discarding initial `500 ms`) from `t8_ref_n4000_s{1,2,3}_T8.npz`.
  - Method: masking-signal Empirical Mode Decomposition (NumPy/SciPy sift) + Hilbert instantaneous frequency and pairwise phase-locking / integer-ratio harmonicity check (`f_i / f_j` near integers `2, 3, 4`) across dominant α/β (`10–30 Hz`) and γ (`40–100 Hz`) modes, testing whether laminar bands are non-harmonic.

### 1.2 Fixation GLO P0 (`jomission/paradigm/glo_protocols.py`)
- Preserves `jomission/paradigm/spec.py` (`SLOT_DURATION_MS`, `SLOT_ONSET_MS`, Ruling `S1`) and `jomission/paradigm/conditions.py` unmodified for OGLO inheritance.
- Immutable `GLO_PROTOCOLS` registry supporting both explicit timing configurations:
  1. `westerberg_xiong_500ms`: `fx=500`, `p1..p4=500`, `d1..d4=500` ms (`4,500 ms` total, `1,000 ms` onset interval), `45°/135°` drifting gratings (`0.8` contrast, `2 Hz`), `habituation="xxxy_100"`, `main_block="xxxy_80_xxxx_20"`, `control_block="xxxx_yyyy_50_50"`.
  2. `canonical_531ms`: imports `SLOT_DURATION_MS` and `SLOT_ONSET_MS` from `jomission.paradigm.spec` (`fx=500`, `p1..p4=531`, `d1..d4=500` ms, `4,624 ms` total, `1,031 ms` onset interval), supporting both `xxxx_yyyy_50_50` and `RRRR` control blocks.
- Explicit omission ban (`assert_omission_free`) rejecting `"X"` or `STIMULUS_OMITTED`.
- Westerberg–Xiong statistical helpers: unit normalization, `(P4 - P3)_main vs. (P4 - P3)_control` 1D nonparametric cluster-based permutation test (`cluster_permutation_test_1d`, `p < 0.05`, `n_perm >= 1000`), and per-unit onset latency extraction (first contiguous `>= 10 ms` `p < 0.05` cluster).

---

## 2. P1-LANSA: Unified Biologically Constrained Macaque Circuit & Acute vs. Independently Calibrated Ephaptic Sweeps

- **Script:** `scripts/run_lansa_p1_unified_circuit_and_ephaptic.py`
- **Output:** `results/lansa_divergence/lansa_p1_unified_circuit_and_ephaptic_v1.json`

### 2.1 Root-Cause Physics & Compartment-Separated Cable Operator
- **Preservation of Historical Failures:** Re-evaluates historical operators `P0` (`V1_macaque` prior), `P2` (distal apical tuft AMPA), and `P4` (combined realistic thick-tufted morphology with lumped apical AMPA, which flipped `r_ab = -0.843`) alongside the new **12-channel compartment-separated realistic cable operator `P_comp_real`** (`L_S = 0.25 mm`, `L_M = 0.10 mm` stellate, `L_D = 0.85 mm` thick-tufted L5/6; `d_S = 2.0`, `d_M = 1.5`, `d_D = 3.2 um`; `soma = 16, 14, 22 um`).
- **Four anatomically separated synaptic compartments per layer (`S, M, D`):**
  1. `AMPA_basal`: intralaminar/recurrent & feedforward proximal excitation (`x in [0.05, 0.20]`).
  2. `AMPA_tuft`: descending interlaminar `S_E -> D_E` & external apical excitation (`x in [0.70, 0.90]` on `D` and `S`; proximal `[0.05, 0.25]` on `M` stellate).
  3. `GABA_PV`: perisomatic (`x in [0.00, 0.05]`).
  4. `GABA_SST_VIP`: distal dendritic/apical tuft (`x in [0.65, 0.95]`).
- **Exact Invariants:** `max_kirchhoff_err < 1e-12` per cell; `I_AMPA_basal + I_AMPA_tuft == I_AMPA_tot` to numerical precision; sign-flip invariance `|-V|^2 = |V|^2`.

### 2.2 Part A: Unified Circuit Ladder (`n = 8` seeds `[0..7]`, `dt = 0.2 ms`, `4000 ms`, `500 ms` discard)
All variants are spontaneously rate-calibrated to Herrera/Siegle target firing rates without spectral optimization:
1. `U0_H3_Matched12_8`: baseline `H3` with `(5, 12, 8) ms` inhibitory kinetics.
2. `U1_A10_Conductance_Matched12_8`: Phase 8 `A10` (`1.8x W_DD`, `2.903x` exc conductance, `tau_AMPA = 2 ms`).
3. `U2_LayerSpecific_Campagnola`: `U1` + layer-specific Campagnola `PV->E` kinetics (`tau_PV_S = 5.0 ms`, `tau_PV_M = 4.5 ms`, `tau_PV_D = 7.5 ms`).
4. `U3_LayerSpecific_DeepSlowRec`: `U2` + slow deep recurrent excitation (`tau_exc_DD = 8.0 ms` restricted to deep recurrent `D->D` basal synapses, preserving `2.0 ms` `S`/`M` AMPA for γ).

- **Primary Estimands:** Spiking (`raw`, `rate_norm` Poisson, `25 ms jitter_norm` `D/S_ab`, `M/D_gm`, `band_specificity_crossover_poisson`) AND physical LFP (`r_ab`, `r_gm40`, `r_gm50`, depth × frequency `SSIM` & `r` vs. macaque V1 and 11-area `PROTO`) across `P0`, `P2`, `P4`, and `P_comp_real`.
- **Stop Rules:** `mean_E_rate_hz <= 0` or `> 50 Hz`, any non-finite value, or `max_kirchhoff_err >= 1e-12`. Re-plan if `P_comp_real` yields `r_ab < 0.25` or `r_gm40 < 0.40` across `U0–U3`.

### 2.3 Part B: Acute vs. Independently Calibrated Ephaptic Sweeps (`alpha_eph in {0.0, 0.25, 0.5, 0.75, 1.0}`, `n = 5` seeds `[0..4]`)
Evaluated on the top Part A unified circuit under two explicitly separated protocols:
1. **Acute sweep (`fixed_weights_from_alpha0`):** Spontaneous external drive fixed at the `alpha_eph = 0.0` calibration; sweep `alpha_eph in {0.0, 0.25, 0.5, 0.75, 1.0}` plus matched phase-randomized field surrogate (`q_surr` at `alpha = 1.0`).
2. **Independent constrained optimization (`recalibrated_per_alpha`):** Independent spontaneous rate calibration at each `alpha_eph in {0.0, 0.25, 0.5, 0.75, 1.0}` under identical firing-rate bounds.
- **Full-System Observables:** Spiking SL (`rate_norm D/S_ab`, `M/D_gm`, crossover), physical `P_comp_real` LFP (`r_ab`, `r_gm40`, `SSIM`), cross-layer coherence, physical `E_rms` (`mV/mm`) & `dV_rms` (`mV`), Van Rossum distance, and de-confounded `W_Int_1200ms_randPhi` F1 orientation decoding (`n = 30` trials/class), with Holm-corrected exact sign-flip paired tests vs. `alpha = 0`.

---

## 3. P1-GLO: Minimal Mechanism of Emergent Sequence-Context Learning & Causal Feedback

- **Script:** `scripts/run_fixation_glo_p1_emergent_context.py`
- **Output:** `results/fixation_boat/fixation_glo_p1_emergent_context_v1.json`

### 3.1 Minimal 2-Area Biophysical Architecture (Zero Hard-Wired `H_seq`/`H_err` Labels)
- **Area 1 (`V1`):** Orientation-selective `E` (`E_A`, `E_B`), `PV` (`tau_PV = 5 ms`), and `SST` (`tau_SST = 12 ms`) LIF neurons driven by `jomission/visual/lgn_filters.py` (`45°/135°`, `0.8` contrast, `2 Hz`) with short-term synaptic depression (`x_std`, `tau_rec = 650 ms`).
- **Area 2 (`H`, Unassigned Higher-Order Recurrent Circuit):** Unassigned `E` (`N_HE = 80`), `PV` (`N_HPV = 16`), `SST` (`N_HSST = 16`) with:
  1. Heterogeneous slow pre-stimulus eligibility/synaptic traces (`tau_slow in [0.8, 2.5] s`) spanning the `500 ms` delay `D3` into `P4`.
  2. Local unsupervised predictive transition plasticity (`W_pred`) updated strictly locally across stimulus slots without oracle block labels (`dw_ij = eta * z_pre_j * (r_sens_i - pred_i) - decay * w_ij`), driving sparse elevated `H_E` spiking when `P4` violates the learned transition.
  3. Sparse delayed excitatory top-down feedback (`W_fb: H_E -> V1_E`, `~60–100 ms` lag) modulating late `V1_E` (`120–450 ms`) without corrupting early feedforward `LO`.

### 3.2 Falsification, Dual-Protocol & Anti-Confound Battery (`n = 8` dev seeds `[2018..2025]`, `seed 2026` locked, zero omissions)
1. **Dual-protocol Westerberg–Xiong parity:** Habituation (`xxxy`) -> Main (`80% xxxy / 20% xxxx`) + Control (`50% xxxx / 50% yyyy`) + `RRRR` under both `westerberg_xiong_500ms` and `canonical_531ms`, with `(P4 - P3)_main vs. (P4 - P3)_control` cluster-permutation tests (`p < 0.05`) in `V1_E`, `H_E`, `V1_PV`, `V1_SST`, `H_PV`, `H_SST`, plus `%` selective units, onset-latency ordering (`V1 < H` for LO; `H < V1` for GO), and `100%/80%/12.5%` LO deviance-scaling control.
2. **Strict Anti-Confound Battery (Phase 7 `M2` Killer Test):**
   - De-confounded `8x8` counterbalanced reversal (`4` seeds `Ep1->Ep2->Ep3`, `4` seeds `Ep3->Ep1->Ep2`) vs. rate-matched static `M3c`: matched-history Hz & SD, trial-to-trial SD (must stay `< 10 Hz`), one-trial-back `prev_P4 == A` vs. `B` control, strict odd→even CV, and cross-epoch generalization.
   - Re-plan if `p_sf > 0.05` vs. `M3c`, cross-epoch CV fails, or trial-to-trial `SD > 10 Hz`.
3. **Causal Ablations & Active Fixation:** (a) Plasticity frozen; (b) Top-down `H -> V1` ablated; (c) Zero-leakage active fixation check (`k_v = 0`, frozen `T2` controller on `canonical_531ms`, zero `U3c` sign-aligned readout confound).
