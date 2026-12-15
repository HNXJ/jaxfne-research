# Programme Reference Coverage Matrix (`G-LANSA`, `G-FIXATION-GLO`, `G-FIXATION-OGLO`)

Generated: 2026-12-12 (updated through Phase 7: 2026-12-13, `8ed4488`). Reconciles the three-goal progressive programme with primary literature, canonical paradigm code (`jomission/paradigm/`), and existing sealed holds.

---

## 1. `G-LANSA` — Herrera et al. (2026) Coverage & Macaque-Ephaptic Extension

Primary reference: Herrera et al. (2026), *bioRxiv* `10.64898/2026.11.04.763717` (67,000 GLIF3 mouse V1 neurons, 17,400 LGN units, 100 BKG units, BMTK/NEST `dt = 0.1 ms`, `Welch bin = 2 ms`, `nperseg = 500`, `scaling = "spectrum"`, unnormalized `(spikes/s)^2`, cross-layer max-normalized SL map `0..1`).

| Reference Figure / Protocol | Herrera et al. (2026) Protocol & Finding | `G-LANSA` Phase 1 Implementation (`run_lansa_herrera_reconstruction_v1.py`) | Status |
|---|---|---|---|
| **Fig. 1 & Suppl. Fig. 1** | Spontaneous (gray screen) vs. drifting gratings (`0.04 cpd, C=0.8, 2 Hz, 8 dirs`); LGN has no 50–80 Hz peak; SL motif preserved (`SSIM`, Pearson $r$) | LGN moving-grating front-end (`jomission/visual/lgn_filters.py`: `sON/sOFF/tOFF` DoG + biphasic kernel) driving $N=1{,}350$ Chen 2023 + Campagnola 2022 macaque column with `VIP` & `eph1` ($\alpha=1.0$); both Welch `(spikes/s)^2` SL maps & Kirchhoff LFP | Implemented |
| **Fig. 2 & Suppl. Fig. 4** | Stimulus contrast (`0.05..0.80`) and temporal frequency (`1..30 Hz`) modulation of laminar power | Contrast sweep $C \in \{0.05, 0.20, 0.80\}$ at $2\text{ Hz}$ and TF sweep $f_t \in \{2.0, 8.0, 15.0\}\text{ Hz}$ at $C=0.80$ | Implemented |
| **Fig. 3 & Suppl. Fig. 5–6** | Cell-type-specific silencing of `Pvalb`, `Sst`, and `Vip` altering firing-rate distributions and $\alpha/\beta$ vs. $\gamma$ power | Whole-column silencing of `PV`, `SST`, and `VIP` during drifting gratings (`C=0.8, 2 Hz`) | Implemented |
| **Fig. 4** | Isolated L4 (silencing other layers) vs. L4-silenced column showing L4 as intrinsic source of 50–80 Hz gamma | Isolated M (L4) vs. M-silenced column under drifting gratings (`C=0.8, 2 Hz`) | Implemented |
| **Fig. 5 & Suppl. Fig. 8–9** | Synaptic parameter / time-constant swaps (`L4 <-> L6`, `Pvalb <-> Sst`) shaping $\gamma$ vs. $\alpha/\beta$ | L4 $\tau_{\mathrm{PV}} \leftrightarrow \tau_{\mathrm{SST}}$ kinetic swap | Implemented |
| **Canonical Ephaptic & Scaling** | Beyond Herrera: endogenous `eph1` field coupling & smaller macaque network scaling | Controlled `eph1` sweep $\alpha_{\mathrm{eph}} \in \{0.0, 1.0, 20.0\}$ (`C_eph_max_abs > 0`, mV polarization) + finite-size audit (`N=1,350` vs. `N=2,700` $1/K$-scaled) | Implemented |

- **Species-Transfer & Modeling Qualifications:**
  - Campagnola et al. (2022) multipatch synaptic kinetics ($\tau_{\mathrm{AMPA}}=2\text{ ms}$, $\tau_{\mathrm{PV}}=5\text{ ms}$, $\tau_{\mathrm{SST}}=15\text{ ms}$, $\tau_{\mathrm{VIP}}=10\text{ ms}$) are mouse V1 measurements transferred onto macaque V1 laminar cell-type fractions (Chen et al., 2023).
  - Our smaller AdEx network ($N=1{,}350$ vs. Herrera's $67{,}000$) is evaluated with an explicit 3-point $N=1{,}350 \to 2{,}700 \to 4{,}050$ finite-size scaling audit rather than assuming scale invariance.

### 1.1 `G-LANSA` Phase 2 Receipts (`results/lansa_divergence/lansa_herrera_phase2_v1.json`)
- **Spectrum-Blind Hypotheses (`n = 3` seeds `[0, 1, 2]`, `N = 1,350`, `eph1 alpha=1.0`, `cached_jit_bit_identical=true`):**
  - `H0_untrained_async`: $D/S_{\alpha\beta} = 0.726 \pm 0.114$, $M/D_{\gamma} = 1.937$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00012$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.008$.
  - `H1_like_to_like_tuned`: $D/S_{\alpha\beta} = 0.711 \pm 0.066$, $M/D_{\gamma} = 2.192$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00833$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.008$.
  - `H2_physiologic_rec_balance`: $D/S_{\alpha\beta} = 1.179 \pm 0.038$, $M/D_{\gamma} = 1.912$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00015$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.021$.
  - `H3_canonical_macaque_ephaptic`: $D/S_{\alpha\beta} = 1.204 \pm 0.032$, $M/D_{\gamma} = 1.693$, $\bar{r}_{\mathrm{sync},10\mathrm{ms}} = 0.00504$, $g_{\mathrm{rec}}/g_{\mathrm{ext}} = 0.021$ (`S_E=1.86, M_E=3.99, D_E=4.99, M_PV=17.95 Hz`; `LGN_gm_ratio = 2.15`; Spont vs Grating `r=0.777, SSIM=0.775`; Spont vs Natural `r=0.725, SSIM=0.721`). *(Qualified in §1.6: raw $D/S_{\alpha/\beta}>1$ reflects imposed baseline firing-rate ratios.)*
- **Full Herrera Coverage & Scaling on `H3`:**
  - All 8 grating directions (`0..315 deg`), natural-scene $1/f^2$ drift, 6-pt contrast (`0.05..0.80`), 6-pt TF (`1..30 Hz`), 3 whole-column + 7 layer-specific silencing conditions, L4 isolation/silencing + `PV<->SST` & `L4<->D` swaps (`n=3`), `eph1` ablations (`alpha=0, 1, 20` with `C_eph_max_abs > 0` for `alpha > 0`, deep `dV_eph_rms = 0.000 -> 0.0074 -> 0.1482 mV`), and 3-point scaling (`N=1,350 -> 2,700 -> 4,050`: $D/S_{\alpha\beta} = 1.226 \to 1.549 \to 1.492$, $M/D_{\gamma} = 1.493 \to 2.448 \to 3.015$).
  - **Open physical LFP residual:** Even when `H3` has raw spike-rate $D/S_{\alpha\beta} > 1, M/D_\gamma > 1$, Kirchhoff V1 forward LFP correlations remain `V1_r_ab = -0.024..-0.231` (`V1_r_gm40` rises `-0.111 -> +0.274` at `N=4,050`). Unstructured DC singular-value margin `min_sv_margin = 0.849` (`is_complete_nyquist_certificate: false`).
  - Figures: [fig_h1](laminar_motif/figures/fig_h1_herrera_spont_grating_and_hypotheses.png), [fig_h2](laminar_motif/figures/fig_h2_herrera_contrast_tf_silencing.png), [fig_h3](laminar_motif/figures/fig_h3_herrera_l4_ephaptic_scaling.png).

### 1.2 `G-LANSA` Phase 3 Receipts (`results/lansa_divergence/lansa_herrera_phase3_v1.json`)
- **Frozen-Trajectory Spectral & Observation-Operator Decomposition (`n = 3` seeds, `cached_jit_bit_identical = true`, `max_closure_rel_err = 6.17e-16`):**
  - `D0` diagonal power (`r_gm40 = +0.4994 +- 0.0088`) collapses under `D1` off-diagonal magnitude (`r_gm40 = -0.0349 +- 0.0490`) and full `P_endog` (`r_ab = -0.1006 +- 0.0398`, `r_gm40 = +0.0845 +- 0.0642`); morphological dispersion accounts for `38.30%` ($\alpha/\beta$) and `52.01%` ($\gamma$); E--I cross-cancellation is `-8.03%` ($\alpha/\beta$) and `-2.84%` ($\gamma$).
  - Isolated components (`AMPA_ext r_ab = +0.3324`, `AMPA_rec +0.3410`, `GABA_PV +0.1474`, `GABA_SST +0.1927`) each correlate positively while their full sum cancels; `Synaptic_depth_proxy` (`+0.129, +0.579`) vs. `K_V1_macaque` (`-0.101, +0.084`); frozen deep scaling `kappa_D = 2x` rescues `V1_r_ab` from `-0.101` to `+0.596 +- 0.042`.
- **10-Point Physiological Ephaptic Sweep (`alpha_eph in [0, 50]`, `n = 3` seeds):** `alpha = 0.10` (`dV_rms_D = 0.0007 mV`) already produces `39,294` spike diffs (`VR = 2.007`), saturating through `alpha = 50.0` (`39,312` diffs, `VR = 2.027`, `dV_rms_D = 0.3704 mV`), while `D/S_ab` stays invariant (`1.055..1.395`); `chaos_control_1e4pA_kick` yields `0.0` spike diffs.
- **Successor Manuscript & Figures:** [paper/jomission_lansa_v3_herrera/main.pdf](../paper/jomission_lansa_v3_herrera/main.pdf), [fig_l3_1](laminar_motif/figures/fig_l3_1_spectral_operator_decomp.png), [fig_l3_2](laminar_motif/figures/fig_l3_2_morphology_and_current_components.png), [fig_l3_3](laminar_motif/figures/fig_l3_3_ephaptic_divergence_vs_function.png).

### 1.3 `G-LANSA` Phase 4 Receipts (`results/lansa_divergence/lansa_herrera_phase4_v1.json`)
- **Graded Ephaptic Positive-Control Audit (`n = 3` seeds, `cached_jit_bit_identical = true`):**
  - 7-level kick ladder at `t = 500 ms` (`alpha_eph = 0.0`, `pre_kick_0_500ms_spike_diffs = 0`): `0.0` & `1e-4 pA` (`dV0 = 0.0 mV`, `0` diffs), `0.01–10.0 pA` (`dV0 = 4.58e-5 .. 4.81e-2 mV`, `0` diffs), `100.0 pA` (`dV0 = 0.481 mV`, `0.67` mean diffs / `2` in `1/3` seeds at `790.80 ms`), `10,000.0 pA` (`dV0 = 14.25 mV`, `33,748` diffs at `500.27 ms`, `VR_norm = 0.693`, `D/S_ab = 1.121`).
  - 6-level `eph1` ladder (`alpha in [0, 50]`): `alpha = 0.01` diverges at `530.00 ms`, `alpha >= 0.1` at `500.00 ms`, while `D/S_ab` stays in `[1.17, 1.34]`.
- **Exact Quadratic $\kappa_D$ Closure (`max_quad_closure_rel_err = 4.12e-16`):** Across $\kappa_D \in [0.5, 8.0]$, `kappa_D = 2.0` lifts `V1_r_ab` from `-0.101` to `+0.596 +- 0.042` (`82.6%` from $\kappa_D^2 P_D$; global $2\kappa_D$ cross-term near zero due to opposing superficial vs. deep signs).
- **Kirchhoff-Conserving Physiological Realizations (`max_kirchhoff_err <= 1.67e-16`):** `P2` distal apical tuft $\mathrm{AMPA}_D$ recovers `V1_r_gm40 = +0.808 +- 0.033`; `P4` combined (`P1 + P2 + Chen 2023`) flips deep alpha/beta dipole polarity (`V1_r_ab = -0.843 +- 0.013`); live spectrum-blind `P5_live_deep_slow_rec` (`1.8x D_E->D_E`, $\tau_{\mathrm{AMPA},D} = 6.0\text{ ms}$) preserves raw spiking ratios (`D/S_ab = 1.302`, `M/D_gm = 2.440`) and lifts baseline `P0_V1_r_ab` to `+0.374 +- 0.067`.
- **Figures & Manuscript:** [fig_l4_1](laminar_motif/figures/fig_l4_1_ephaptic_positive_control_audit.png), [fig_l4_2](laminar_motif/figures/fig_l4_2_quadratic_kappa_and_cancellation.png), [fig_l4_3](laminar_motif/figures/fig_l4_3_physiological_deep_realizations.png), [paper/jomission_lansa_v3_herrera/main.pdf](../paper/jomission_lansa_v3_herrera/main.pdf).

### 1.4 `G-LANSA` Phase 5 Receipts (`results/lansa_divergence/lansa_herrera_phase5_p5_decomp_v1.json`)
- **8-Seed `P5` Mechanistic Decomposition (`seeds [0..7]`, `cached_jit_bit_identical = true`, `max_kirchhoff_err = 1.18e-16`):**
  - `F00_H3_baseline`: `D/S_ab = 1.205 +- 0.080`, `P0_V1_r_ab = -0.053 +- 0.028`.
  - `F10_WDD_only` ($1.8\times W_{DD}$): `D/S_ab = 1.556 +- 0.175`, `P0_V1_r_ab = -0.029 +- 0.049` (`F10 - F00 = +0.024`, $p_{\mathrm{sf}} = 0.484$).
  - `F01_tauAMPA_colwide_only` ($\tau_{\mathrm{AMPA}}=6\text{ ms}$ col-wide): `D/S_ab = 1.126 +- 0.063`, `P0_V1_r_ab = +0.195 +- 0.030` (factorial main effect `+0.285 +- 0.045`, $p_{\mathrm{sf}} = 0.0078$, `8/8` positive).
  - `F11_full_P5_rehomeo`: `D/S_ab = 1.249 +- 0.069`, `M/D_gm = 2.297 +- 0.102`, `P0_V1_r_ab = +0.293 +- 0.045` (`F11 - F00 = +0.345`, $p_{\mathrm{sf}} = 0.0078$).
  - `F11_no_rehomeo_fixed_ext`: `D/S_ab = 0.819 +- 0.085` ($< 1.0$, `D_E = 23.8 Hz`), `P0_V1_r_ab = +0.382 +- 0.023`, showing Siegle re-homeostasis is required to maintain raw $D/S_{\alpha/\beta} > 1$.
  - `F11_deep_only_tauAMPA_D` (6 ms restricted to deep targets only): `D/S_ab = 1.787 +- 0.118`, `M/D_gm = 2.283 +- 0.209`, `P0_V1_r_ab = +0.163 +- 0.038` (`F11_deep_only - F00 = +0.215`, $p_{\mathrm{sf}} = 0.0078$, `8/8` positive).
- **Closure Figures & Manuscript:** [fig_l5_1](laminar_motif/figures/fig_l5_1_p5_factorial_and_homeostasis_8seed.png), [fig_l5_2](laminar_motif/figures/fig_l5_2_p5_layer_kinetics_and_external_drive.png), [paper/jomission_lansa_v3_herrera/main.pdf](../paper/jomission_lansa_v3_herrera/main.pdf).

### 1.5 `G-LANSA` Phase 6 & Ephaptic Functional Utility Receipts (`lansa_herrera_phase6_kinetics_and_joint_v1.json`, `ephaptic_functional_utility_v1.json`)
- **VIP Audit & Discrete Conductance Integral:** `397` VIP edges total (`245` `VIP->E` inhibitory dendritic GABA, never AMPA); `R_A = 2.902723` (`w6/w2 = 0.344504`) at `dt = 0.2 ms`; `max_kirchhoff_err < 1e-12`.
- **8-Seed (`[0..7]`) Area-Preserving $2\times 2$ AMPA Factorial (`P0_r_ab`):** Cell means `A00 = -0.059`, `A10 = +0.242` (`A10 - A00 = +0.302 +- 0.084`, `p_sf = 0.0156`), `A01 = -0.077` (`A01 - A00 = -0.017 +- 0.046`, `p_sf = 0.7031`). Conductance scaling `2.903x` main effect: `+0.244279 +- 0.053653` (`p_sf = 0.015625`, `7/8` positive); $\tau_{\mathrm{AMPA}}$ (`2 -> 6 ms`) main effect: `-0.074691 +- 0.017319` (`p_sf = 0.0078125`, `0/8` positive).
- **Simultaneous Two-Band Recovery (`Ref_P5_ColWide_Exact` + Distal Tuft):** `P2_r_ab = +0.153`, `P2_r_gm40 = +0.756` (slowing both `tau_ampa_rec = 6 ms` and `tau_ampa_ext = 6 ms`). Sign-flip invariance `|-V|^2 = |V|^2` (`max_abs_diff = 0.0`).
- **Physical Ephaptic Calibration & Budgeted Utility Frontier (`seeds [0..4]`, `mean_E_rate <= 5.5 Hz`):** At `alpha = 1.0`, `E_rms_D = 0.0613 mV/mm`, `dV_rms_D = 0.00736 mV`, `39,302` spike diffs (matched phase-randomized surrogate: `39,222` diffs, `D/S_ab = 1.248` vs `1.245`). Budgeted optimization `J*(0.0, B) = 2.039 d'` (`acc = 0.90`, `0.4138 d'/1k spk`); all nonzero `alpha in [0.25..1.0]` yield `Delta J* = -0.021 to -0.548 d'`. Acute `0.5 mV/mm` (`alpha = 18.16`): `d' = 2.611`.
- **Reconstructed Manuscript & Figures:** [paper/jomission_lansa_v3_herrera/main.pdf](../paper/jomission_lansa_v3_herrera/main.pdf) (`fig1`..`fig6` in `../paper/jomission_lansa_v3_herrera/figures/` and `laminar_motif/figures/`).

### 1.6 `G-LANSA` Phase 7 Fable P0 Receipts (`results/lansa_divergence/lansa_herrera_phase7_fable_p0_v1.json`)
- **8-Seed Rate-Matched Poisson & 25 ms Jitter Surrogates (`20` surrogates/seed):** `H3_Grating_C0p8` `raw D/S_ab = 1.133`, `rate_norm D/S_ab = 0.773` (`p_sf = 0.211` vs `H0_CalibratedRatesOnly_Grating` `0.888`), `excess_gm_M = 1.279x`; `A10_ConductanceOnly_tau2_w2p903` drives `excess_ab_S = 2.528x`, `excess_ab_D = 2.464x`, `band_specificity_crossover = 1.490`.
- **Thinned In-Degree Scaling (`n = 5`):** `N=1,350 (in_deg=15.12)` `excess_gm_M = 1.322x` vs thinned `N=2,700 (in_deg=8.25)` `1.077x`.
- **Unified Van Rossum (`tau = 20 ms`, `n = 3`) & Held-Out `n = 30` Orientation Discrimination:** `kick_1e4pA = 0.680 +- 0.014` (`14,919` diffs), `endogenous_alpha1 = 0.849 +- 0.003` (`23,638` diffs), `active_surrogate_alpha1 = 0.848 +- 0.004` (`23,403` diffs). Across all acute and active-surrogate arms, held-out `d'` is negative/below chance (`-0.701` to `-1.221`, `acc = 0.283–0.400`, baseline `alpha=0` `-1.126 +- 0.278`), with no arm differing from baseline beyond `+-1.5` combined SE; `B_bind_3p92Hz` `0/3` feasible, `B_loose_5p50Hz` `3/3` feasible (`d' in [-0.972, -0.877]`). Below-chance held-out decoder sign/split behavior is flagged for owner diagnostic review.

---

## 2. `G-FIXATION-GLO` — Biologically Grounded Local–Global Visual Fixation

Primary references: Westerberg, Xiong, Bastos et al. (local–global oddball / GLO paradigm); `jomission/paradigm/spec.py` & `conditions.py`; `docs/subprojects/oxm/SPEC_v0.1.md`; Herrera et al. (2026) / Billeh et al. (2020) LGN spatiotemporal filters.

| Component | Authoritative Specification | `G-FIXATION-GLO` Phase 1 Implementation (`run_fixation_glo_benchmark_v1.py`) |
|---|---|---|
| **Trial Timing** | `fx` (`500 ms`) $\to$ `P1` (`531 ms`) $\to$ `D1` (`500 ms`) $\to$ `P2` (`531 ms`) $\to$ `D2` (`500 ms`) $\to$ `P3` (`531 ms`) $\to$ `D3` (`500 ms`) $\to$ `P4` (`531 ms`) $\to$ `D4` (`500 ms`) $\to$ `RW` (`4,624 ms` total) | Imported directly from `jomission.paradigm.spec.SLOT_DURATION_MS` (`231` steps at `dt = 20 ms`) |
| **Visual Stimuli** | $I(\mathbf{r}, t) = I_0[1 + C\cos(\mathbf{k}^\top \mathbf{r} - \omega t + \phi)]$; `A = 45°`, `B = 135°` drifting gratings (`0.04 cpd, C=0.8, 2 Hz`) | Generated by `jomission/visual/lgn_filters.py` (`sON/sOFF/tOFF` LGN spike-rate drive into orientation-tuned adapting sensory pools `E_A, E_B, I_vis`) |
| **Visual–Mechanical Separation** | Visual grating motion never applies mechanical force to the boat | Boat dynamics receive zero force from gratings and matched zero-mean disturbances across all GLO conditions |
| **GLO Sequence Grammar** | Block A: 80% `AAAB` (global-standard / local-odd), 20% `AAAA` (global-oddball / local-standard); Block B: 80% `BBBA`, 20% `BBBB`; Control: `RRRR` (50/50 random `A/B`) | 480 valid rewards in Block A + 480 valid rewards in Block B = **960 valid rewards**, plus 80 `RRRR` control trials; **zero omissions** |
| **Closed-Loop Motor & Plasticity** | Central fixation (`r <= 1.0`) maintained throughout `P1..D4` without oracle or velocity sensor ($k_v = 0.0$) | `T1` fast–slow basis + `O2` objective + `B6` local synaptic consolidation (`seed 2025` only; `seed 2026` strictly locked) |
| **Acceptance** | Owner-assigned **100/100** across all 11 dimensions | Reports full attempts, reward rate, breaks, elapsed time, weight drift, rasters/traces, and local/global contrasts |

### 2.1 `G-FIXATION-GLO` Phase 2 Receipts (`results/fixation_boat/fixation_glo_phase2_2025_v1.json`)
- **Non-Trivial Acquisition-and-Hold Discriminating Controls (`r_0 = 2.5, sigma_dist = 0.45, n = 100` matched trials, `seed 2025`):**
  - `Passive_W0_zero` (`k_v=0.0`): `0.00` acquisition, `0.00` valid reward, `rms_r = 2.500`.
  - `Untrained_static_W0` (`k_v=0.0`): `0.00` acquisition, `0.00` valid reward, `rms_r = 2.500`.
  - `Position_only_P_controller` (`k_v=0.0`, cols `4:8` zeroed): `0.95` acquisition, `0.93` valid reward, `rms_r = 1.116`.
  - `Learned_T1_B6_spiking` (`k_v=0.0`, autonomous `T1+O2+B6`): `0.96` acquisition, `0.88` valid reward, `rms_r = 1.118`.
  - `Matched_Linear_PD_oracle_ref` (uses exact velocity oracle): `1.00` acquisition, `1.00` valid reward, `rms_r = 0.784`.
  - *Honest mechanistic qualification:* Under `BETA = 0.5` plant damping and `r_0 = 2.5, sigma_dist = 0.45`, learned position gain (`Position_only_P_controller = 0.93`) suffices for acquisition-and-hold without `d_fs` (`Learned_T1_B6 = 0.88`).
- **Full 960-Reward Non-Trivial GLO Session (`r_0 = 2.5, sigma_dist = 0.45, k_v = 0.0`):** `960/960` valid rewards in `1,051` attempts (`reward_rate = 0.913`, `106` acq failures, `6` hold breaks, `elapsed = 8,452.7 s`, `mean_radius = 0.239`, `drift = 3.771`, `RRRR = 99/120`, zero omissions).
- **5-Dev-Seed (`[2021..2025]`, `seed 2026` untouched) Stochastic Spiking Visual Hierarchy (`V1_E ~ 19.3–20.2 Hz`, `Fano = 6.59`; `H_seq ~ 43.8–44.2 Hz`, `Fano = 0.225`):**
  - Physically matched `H_seq` `global_oddball_pooled` (`AAAA-RRRR_AA`, `BBBB-RRRR_BB`): `+0.0865 +- 0.0318 Hz` (`5/5` positive, `dz = 1.215`, `paired_t_p = 0.0532`, `exact_sign_flip_p = 0.0625`).
  - Physically matched `H_seq` `local_oddball_pooled_in_RRRR`: `+0.0674 +- 0.0117 Hz` (`5/5` positive, `dz = 2.574`, `paired_t_p = 0.0045`, `exact_sign_flip_p = 0.0625`).
  - Physically matched `V1_E` `global_oddball_pooled`: `+0.2339 +- 0.1652 Hz` (`3/5` positive, `p_sf = 0.3125`); early `0–150 ms` window `+1.0555 +- 0.2161 Hz` (`5/5` positive, `dz = 2.185`, `paired_t_p = 0.0081`, `p_sf = 0.0625`).
  - Figures: [fig_glo1](subprojects/fixation-sailor/figures/fig_glo1_discriminating_controls_and_960r.png), [fig_glo2](subprojects/fixation-sailor/figures/fig_glo2_lgn_spiking_rasters_and_glo_inference.png).

### 2.2 `G-FIXATION-GLO` Phase 3 Receipts (`results/fixation_boat/fixation_glo_phase3_2025_v1.json`)
- **Accounting Conservation (`0` error):** `960 + 85 + 6 == 1,051` Block A+B attempts; `99 + 21 == 120` `RRRR` attempts; `85 + 21 == 106` combined acquisition failures.
- **5-Axis Prospective Computational-Demand Sweep (`seed 2025`, `k_v = 0.0`):** `Learned_T1_B6_spiking` outperforms `Best_Position_only_P` at `beta = 0.50` (`0.533` vs. `0.433`, `+0.100`), `delay = 0/40/80 ms` (`+0.100, +0.033, +0.033`), `narrowband_1p5Hz` (`+0.067`), and `u_max = 3.0 / 1.5` (`+0.067 / +0.100`), while both collapse (`0.00`) at `beta <= 0.05` or `mass >= 2.0` where `Matched_Linear_PD_oracle_ref` stays `1.00`.
- **Vectorized `n = 8` Dev-Seed (`[2018..2025]`) Spiking Visual Hierarchy (`lgn_rate_osi = 0.7840`, `lgn_spike_level_osi = 0.8989`, `seed 2026` locked, zero omissions):**
  - `P1_Main_GLO`: `V1_E = 41.61 Hz` (`Fano = 11.355`), `H_seq = 5.95 Hz` (`Fano = 26.965`), `H_err = 24.80 Hz` (`Fano = 8.827`); global oddball `H_seq = +1.239 Hz` (`p_sf = 0.0078`), `H_err = +0.692 Hz` (`p_sf = 0.0156`).
  - `P2_Adaptation_Control_ContextFrozen`: collapses `H_seq` (`-0.191 Hz`, `p_sf = 0.2031`) and `H_err` (`-0.450 Hz`, `p_sf = 0.2500`).
  - `P3_Context_Reversal` (`P1_odd - P3_std`): `V1_E = +3.718 Hz`, `H_seq = +5.001 Hz`, `H_err = +7.936 Hz` (`AAAB`: `+7.148, +9.387, +17.441 Hz`; all `p_sf = 0.0078`).
  - `P4_ablate_H_context_inh` collapses `H_seq` (`-0.390 Hz`) and `H_err` (`-1.248 Hz`); `P4_ablate_topdown_H_to_V1` preserves/amplifies `H_seq` (`+6.628 Hz`) and `H_err` (`+15.327 Hz`) while reducing `V1_E` late-window global oddball (`+0.109 -> -0.247 Hz`).
- **Successor Manuscript & Figures:** [paper/jomission_fixation_glo_v1/main.pdf](../paper/jomission_fixation_glo_v1/main.pdf), [fig_g3_1](subprojects/fixation-sailor/figures/fig_g3_1_computational_demand_regimes.png), [fig_g3_2](subprojects/fixation-sailor/figures/fig_g3_2_hierarchy_controls_and_reversals.png), [fig_g3_3](subprojects/fixation-sailor/figures/fig_g3_3_causal_ablations_and_8seed_power.png).

### 2.3 `G-FIXATION-GLO` Phase 4 Receipts (`results/fixation_boat/fixation_glo_phase4_2025_v1.json`)
- **Stability Boundaries, Myopic Failure Diagnostic & Plant-Agnostic `T2_ON_OFF_Adaptive` (`k_v = 0.0`, `seed 2025`):**
  - Nyquist stability: $\tau_{\mathrm{crit}} = 55\text{ ms}$ (P-only) vs. $200\text{ ms}$ (`T2`) at $\beta = 0.15$; at $\beta = 0.00$, P-only is unstable (`-1.81 deg`, `stable_frac = 0.00`) vs. `T2` (`+69.34 deg`, `stable_frac = 0.865`).
  - Unconstrained myopic-reward diagnostic trains anti-damping (`W_off_opp = 0.163`, `W_off_same = 0.209`, valid reward `0.30` at $\beta=0.50$, `0.00` at $\beta=0.05$).
  - Push-pull `T2_ON_OFF_Adaptive` trained on one generic regime ($\beta=0.10, m=1.0$) generalizes zero-shot across all 5 regimes: `0.83` ($\beta=0.50$), `0.50` ($\beta=0.05$), `0.50` ($\beta=0.00$, online `0.33`), `0.40` ($m=2.0$, online `0.23`), and `0.53` ($40\text{ ms}$ delay), beating `Best_Position_only_P` and `Learned_T1_B6_spiking` in every regime (`+0.30..+0.50`).
- **Continuous 240-Trial Unsignaled Reversal (`n = 8` dev seeds `[2018..2025]`, zero resets):** `m_ctx` crossover lag `7` trials; matched-history global oddball `V1_E = +2.552 Hz`, `H_seq = +3.946 Hz`, `H_err = +4.859 Hz` (all $p_{\mathrm{sf}} = 0.0078$); `Context_Input_Removed` collapses; `TopDown_Ablated` dissociates; OLS partial $R^2$ separates `H_alt/H_rep` (`0.59/0.50` local alt) from `H_seq/H_err` (`0.64/0.65` global oddball).
- **Unified Continuous Closed-Loop 960-Reward GLO & 2x2 Ablations:** `Block_A` `480/573`, `Block_B` `480/584`, `RRRR` `101/120` (`total_valid_rewards = 960`, `total_conservation_err = 0`); live spiking oddball `V1_E = +6.04/+6.09 Hz`, `H_seq = +5.57/+5.35 Hz`, `H_err = +10.55/+10.22 Hz`; visual--mechanical decoupling `|p4_rad_A_vs_B_diff| <= 0.0075`.
- **Figures & Manuscript:** [fig_g4_1](subprojects/fixation-sailor/figures/fig_g4_1_stability_boundaries_and_t2_adaptation.png), [fig_g4_2](subprojects/fixation-sailor/figures/fig_g4_2_unsignaled_reversal_and_functional_identity.png), [fig_g4_3](subprojects/fixation-sailor/figures/fig_g4_3_unified_closed_loop_960r_and_ablations.png), [paper/jomission_fixation_glo_v1/main.pdf](../paper/jomission_fixation_glo_v1/main.pdf).

### 2.4 `G-FIXATION-GLO` Phase 5 Receipts (`results/fixation_boat/fixation_glo_phase5_2025_v1.json`)
- **Online Adaptation-Law Diagnosis & Repair (`seed 2025`, `k_v = 0.0`, `jit_equivalence.bit_identical = true`):**
  - `A1_Phase4_Unconstrained_Online` degrades via stiffness-to-damping ratio inflation (`0.81 -> 1.26` at $\beta=0.00$, `1.25` at `40 ms` delay); `A4_PerformanceGated_Consolidation` matches or beats `A0_Frozen_ZeroShot` across all 4 regimes (`1.00` vs `0.83` at $\beta=0.50$; `0.50` vs `0.50` at $\beta=0.00$; `0.43` vs `0.40` at $m=2.0$; `0.53` vs `0.53` at `40 ms`).
  - **Stopping-Rule Qualification (`960r`):** `Block_A` (`480/573`) MVUE `0.8374` (`95%` CI `[0.8049, 0.8667]`); `Block_B` (`480/584`) MVUE `0.8216` (`[0.7884, 0.8519]`); `RRRR` (`101/120`) `0.8417` (`[0.7638, 0.9019]`); $N_{\mathrm{eff}}(\rho_1=0.2) = 382.0, 389.3, 80.0$.
- **Learned vs. Assigned Contextual Representation (`n = 8` dev seeds `[2018..2025]`, zero omissions):**
  - Unassigned plastic RNN `M2` (`10.28 Hz`, local homeostatic $\mathrm{I}\!\to\!\mathrm{E}$ plasticity) yields `matched_history_pop_mean = +2.953 +- 0.600 Hz` ($p_{\mathrm{sf}} = 0.0078$) and `matched_history_cv_readout = +1.178 +- 0.361 Hz` ($p_{\mathrm{sf}} = 0.0078$), beating static RNN `M3` (`+0.189 +- 0.051 Hz`) by `+0.989 +- 0.360 Hz` ($p_{\mathrm{sf}} = 0.0078$, `8/8` positive), via a distributed population mode. *(Qualified in §2.6: de-confounded `8x8` counterbalanced contrast yields null `M2` learning.)*
- **Closure Figures & Manuscript:** [fig_g5_1](subprojects/fixation-sailor/figures/fig_g5_1_online_adaptation_diagnosis_and_repair.png), [fig_g5_2](subprojects/fixation-sailor/figures/fig_g5_2_learned_vs_assigned_context_emergence.png), [paper/jomission_fixation_glo_v1/main.pdf](../paper/jomission_fixation_glo_v1/main.pdf).

### 2.5 `G-FIXATION-GLO` Phase 6 Receipts (`results/fixation_boat/fixation_glo_phase6_2025_v1.json`)
- **Six-Controller Ladder & Describing Function (`seed 2025`, `k_v = 0.0` non-oracle):** `C2_Causal_Filtered_PD` achieves `1.00` across all 5 regimes (`C0_Position_only_P`: `0.40, 0.00, 0.00, 0.00, 0.00`; `C3..C5`: `0.40..1.00` with `u^2 = 2.10..2.49` vs `9.55` for `C2` at `beta = 0.00`). Describing-function half-wave gain ratio rises `0.3125 -> 0.4967` (`amp 0.25..1.50`).
- **960-Reward Attempted-Trial Trajectories:** `960/1,129` (`85.0%`); Block A `480/561` (`85.6%`, `lag_1 = 0.019`, blk-20 CI `[0.822, 0.888]`); Block B `480/568` (`84.5%`, `lag_1 = -0.022`, blk-20 CI `[0.817, 0.870]`); RRRR `98/120` (`81.7%`).
- **Operating-Point Controls & Causal Predictive Utility (`n = 8` dev seeds `[2018..2025]`, `seed 2026` locked, zero omissions):** `M2` (`10.43 Hz`, `mh = +2.142 Hz`) beats `M3c` (`9.94 Hz`, `+0.492 Hz`) by `+1.649 +- 0.512 Hz` (`p_sf = 0.0234`, `7/8`). Under `p4 = 22.0` pulse (`beta = 0.10, m = 1.0, 40 ms` delay, `k_v = 0.0`), `U2_Learned_Plastic_M2_Causal` reaches `40.5%` valid fixation vs `U0_Reactive_Only` (`0.2%`, `+40.3 +- 1.8%`, `p_sf = 0.0078`) and beats `U3_Shuffled_Context_Control` (`32.8%`) by `+7.7 +- 2.0%` (`p_sf = 0.0078`, `8/8` positive; excursion reduction `+0.0218 +- 0.0069`, `p_sf = 0.0156`, `7/8`). *(Both findings qualified in §2.6.)*
- **Reconstructed Manuscript & Figures:** [paper/jomission_fixation_glo_v1/main.pdf](../paper/jomission_fixation_glo_v1/main.pdf) (`fig1`..`fig6` in `../paper/jomission_fixation_glo_v1/figures/` and `subprojects/fixation-sailor/figures/`).

### 2.6 `G-FIXATION-GLO` Phase 7 Fable P0 Receipts (`results/fixation_boat/fixation_glo_phase7_fable_p0_v1.json`)
- **7-Arm Causal Utilization (`p4 = 22.0`, `n = 8` dev seeds):** `U0_Reactive = 0.08%`, `U1_IdealObserver = 68.2%`, `U2_Plastic_PostDec = 37.8%`, `U2s_Plastic_SpikingPool = 27.3%`, `U3a_WithinEpoch_Shuf = 37.2%` (`p_sf = 0.766` vs `U2`), `U3b_Static_M3c = 38.7%` (`p_sf = 0.695`), **`U3c_Constant_Carrier = 73.4%`** (`U2 - U3c = -35.5%, p_sf = 0.0078`) exposing the post-decoder sign-alignment readout confound.
- **Real Open-Loop Describing Function (`2.0 Hz, A = 1.0`):** `C2_Causal_PD` (`gain = 7.514, phase = 23.4 deg, bias = +0.045`), `C4_Frozen_Spiking` (`4.660, 38.0 deg, -0.173`), **`C4_Symmetrized`** (`5.809, 37.4 deg, -0.000`).
- **8x200 Ladder, Consolidation (`m = 2.0`), De-Confounded 8x8 RNN & Unified 960r:** `A0=0.499, A1=0.302, A2=0.499, A3=0.297, A4=0.501`; `M2` (`18.12 Hz`) `mh = +0.499 Hz` (`p_sf = 0.508`, `M2 - M3c` `p_sf = 0.734`, cross-epoch CV `p_sf = 0.359`); unified plastic 960r `Block A = 480/611` (`78.6%`), `Block B = 480/597` (`80.4%`), `RRRR = 89/120` (`74.2%`).

---

## 3. `G-FIXATION-OGLO` — Owner-Held Omission Extension & Firewall

- **Status:** `LOCKED` (recorded only; **zero** experimental execution).
- **Prerequisite:** Explicit owner-assigned **100/100** on `G-FIXATION-GLO`.
- **Omission-Outcome Firewall:** Held empirical omission outcomes never inform `G-FIXATION-GLO` substrate construction, sensory encoding, or controller selection. No omission conditions (`AXAB`, `AAXB`, `AAAX`, `BXBA`, `BBXA`, `BBBX`, `RXRR`, `RRXR`, `RRRX`) appear in `G-FIXATION-GLO`.

---

## 3. Post-Phase-7 Diagnostic & Pre-Sealed Control Audits (2026-12-14)
- **LANSA P0 Negative `d'` Diagnostic (`results/lansa_divergence/lansa_phase7_negative_dprime_diagnostic_v1.json`, `tests/test_lansa_phase7_negative_dprime_diagnostic.py`):** Exact SE reproduction (`max_se_err = 0.000e+00`), deterministic LGN drive across tested seeds (0 and 59) by construction of `_build_lgn_cortical_drive`, integer-cycle DC cancellation (`5.7e-9 pA`), and non-integer-cycle linear DC bias (`-0.3349 pA` at `[200, 800] ms` `1.2` cycles vs. `-0.1521 pA` at `[200, 1000] ms` `1.6` cycles) that flips sign across spatial phase and opposes the positive rectified DC (`+0.563 pA`) and signed F1 (`+2.402 pA`) components. Decoder signs preserved without post-hoc flipping.
- **Fixation-GLO Phase 3 `NameError` Repair & Part A Audit (`results/fixation_boat/fixation_glo_phase3_repro_audit_v1.json`, `tests/test_fixation_glo_phase3_repro_audit.py`):** `scripts/run_fixation_glo_phase3_demand_and_hierarchy.py` repaired with `globals().update(pa)`, `--out-json`, and seal-overwrite guard protecting sealed `fixation_glo_phase3_2025_v1.json`.
- **LANSA Phase 7B Pre-Sealed Matched-Kinetics (`12/8 ms`) AMPA Control (`docs/laminar_motif/SPEC_PHASE7B_MATCHED_KINETICS_AMPA_2026-12-14.md`, `results/lansa_divergence/lansa_phase7b_matched_kinetics_ampa_v1.json`, `tests/test_lansa_phase7b_matched_kinetics_ampa.py`):** Under matched `(\tau_PV, \tau_SST, \tau_VIP) = (5, 12, 8) ms` (`n=8` seeds), `A10_Matched12_8` (`2.903x` conductance, `tau_AMPA=2 ms`) outperforms `A01_Matched12_8` (`0.3445x`, `tau_AMPA=6 ms`) on `rate_norm D/S_ab` (`1.129` vs. `0.898`, `p_sf = 0.03125`, nominal uncorrected) and `band_specificity_crossover_poisson` (`1.659` vs. `1.091`, `p_sf = 0.00781`, `0/8` positive), whereas `25 ms`-jitter-normalized `D/S_ab` (`0.972` vs. `0.893`, `p_sf = 0.172`, `3/8` positive) and `rate_norm M/D_gm` (`1.645` vs. `1.358`, `p_sf = 0.0781`, `2/8` positive) do not differ significantly.

---

## 4. Phase 8 Functional Mechanistic Discrimination (`SPEC_PHASE8_FUNCTIONAL_DISCRIMINATION_2026-12-14.md`, `0610e6b`)
- **P0 + P3 (`results/lansa_divergence/lansa_phase8_p0_p3_window_and_ephaptic_v1.json`, `tests/test_lansa_phase8_p0_p3.py`):**
  - `causal_rule_confirmed = True` on the $\alpha_{\mathrm{eph}}=0$ reference circuit: `W_P7_800ms_phi0` (`d' = -1.199`, `acc = 0.283`) flips symmetrically under `phi = pi` (`W_P7_800ms_phiPi`, `d' = +1.228`, `acc = 0.717`) and cancels at integer cycles (`W_Int_700ms_phi0` `-0.143`, `W_Int_1200ms_phi0` `+0.148`). Disclosed spec deviation: ridge regularization used `\lambda = 10 * n_features` (vs. `1.0`).
  - Under de-confounded `W_Int_1200ms_randPhi`, F1 quadrature reaches `d' = +1.675` at `alpha = 0.00`, and single 30-trial/class runs across nonzero ephaptic arms (`0.25..18.10`) plus surrogates span `+0.744..+1.377` (without paired $d'$ inference), with no Holm-significant spectral changes across any arm (smallest `p_Holm = 0.125` for `rate_norm_M_over_D_gm` at `alpha=0.25`; `rate_norm_D_over_S_ab` and crossover `p_Holm = 1.0`).
- **P1 Full `2x2` Matched `12/8 ms` AMPA Factorial (`results/lansa_divergence/lansa_phase8_p1_ampa_2x2_matched12_8_v1.json`, `tests/test_lansa_phase8_p1_ampa_2x2.py`):**
  - `phase7b_parity_max_abs_diff = 0.000e+00`. Cells (`rate_norm D/S_ab`, `P0_r_ab`): `A00` (`0.883`, `+0.069`), `A01` (`0.898`, `-0.002`), `A10` (`1.129`, `+0.209`), `A11` (`0.834`, `+0.188`).
  - Under Holm-Bonferroni (`alpha = 0.05`): LFP `Conductance_Main` is significant on `P0_r_ab` (`+0.165 +- 0.031`, `p_Holm = 0.0234`) and `P2_r_ab` (`+0.243 +- 0.042`, `p_Holm = 0.0234`), while `Kinetics_Main` (`p_Holm >= 0.0938`) and `Interaction` (`p_Holm >= 0.1406`) are null; spiking `rate_norm D/S_ab` shows negative `Kinetics_Main` (`-0.140`, `p_Holm = 0.0391`) and `Interaction` (`-0.309`, `p_Holm = 0.0391`), while `Conductance_Main` (`p_Holm >= 0.0781`) and `jitter_norm D/S_ab` (`p_Holm >= 0.0938`) are null.
- **P2 Spectral-Function Bridge (`results/lansa_divergence/programme_phase8_p2_spectral_function_bridge_v1.json`, `tests/test_programme_phase8_p2_spectral_function_bridge.py`):**
  - Endpoint A (5 LANSA circuits; disclosed deviation: `PV_Attenuated_0p5x_Matched12_8` scaled all `edge_receptor == 1` synapses): `band_specificity_crossover_poisson` shows an exploratory negative rank trend with de-confounded F1 `d'` (`Spearman rho = -1.000`, `p_perm = 0.0167`, not significant after 6-test Holm correction `p_Holm = 0.100`).
  - Endpoint B (4 rate-matched V1 perturbations in Fixation-GLO, `V1_E = 9.65-10.00 Hz`, `k_v = 0.0`, omission-free sequence protocol): `V1_ExcRec_2p9x` yields `+0.254 Hz` on the P4 stimulus-identity contrast (`P1 AAAA - AAAB` with `slot_mem_snap = 0` disabling sequence memory; `p_sf = 0.0156`, `p_Holm = 0.0469`; `V1_gm_excess` `+0.539x`, `p_Holm = 0.0703`). Manipulation check fails (`V1_Uncoupled_RateMatched` gives `gamma` excess `11.244x` and `v1_bias = 11.485` vs `11.5` baseline) and `T2` fixation is at ceiling (`1.000` across `U2s/U3a/U3c` at impulse `2.2`), rendering the null differences uninformative.
