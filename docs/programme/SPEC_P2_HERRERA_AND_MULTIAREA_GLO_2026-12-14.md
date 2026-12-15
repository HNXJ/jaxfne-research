# Pre-Sealed Specification: P2 Full Herrera Fig. 1–5 Battery (LANSA) & 3-Area Laminar Hierarchy (Fixation GLO)

- **Date:** 2026-12-14
- **Baseline:** `e9d56a0` (`origin/dev`)
- **Governance:** Continues reference-driven scientific development (`LANSA` = Herrera et al. 2026 macaque counterpart; `Fixation GLO` = Westerberg–Xiong et al. 2025 counterpart + active fixation), building directly on sealed P1-B (`87b310c`, `e9d56a0`).
- **Hard Locks (Enforced by Guard & Tests):**
  - `seed 2026` strictly untouched (`assert int(seed) != 2026`).
  - `G-FIXATION-OGLO` execution and all omission conditions (`X`, `STIMULUS_OMITTED`) strictly forbidden; zero access to `/mnt/f/nwb-omission` or `/mnt/f/passiveGLO_new`.
  - `k_v = 0.0` on all non-oracle motor arms; zero visual–mechanical force leakage.
  - Zero edits to `paper/`, `jomission/paradigm/spec.py`, `jomission/paradigm/conditions.py`, or pre-existing entries in `manifests/sealed_artifacts.json`.

---

## 1. Fixation GLO P2: 3-Area Laminar Spiking Hierarchy (`V1 -> V4 -> PFC`)

- **Script:** `scripts/run_fixation_glo_p2_multiarea_laminar.py`
- **Output:** `results/fixation_boat/fixation_glo_p2_multiarea_laminar_v1.json`
- **Architecture (`dt = 2.0 ms`, single flat 9-slot `jax.lax.scan`, `2.0 s` blank ITI, paired subject connectivity, `n = 8` dev seeds `[2018..2025]`):**
  - Three cortical areas (`V1`, `V4`, `PFC`), each with 3 laminar compartments (`S` = L2/3, `M` = L4, `D` = L5/6): `E_M (24), E_S (24), E_D (24), PV (12), SST (12)` per area (`96` LIF neurons/area, `288` total).
  - Conductance-based LIF (`V_rest = -70 mV`, `V_th = -50 mV`, `V_reset = -65 mV`, tonic `+10.0`, `tau_m = 20 ms`, `tau_AMPA = 5 ms`, `tau_PV = 5 ms`, `tau_SST = 12 ms`, `tau_NMDA = 100 ms`, `2 ms` refractory).
  - **Canonical Laminar Feedforward Routing (`S -> M`, `16 ms` per stage):** `LGN * x_std` $\to$ `V1_M` $\to$ `V1_{S,D}`; `V1_S` (`16 ms`) $\to$ `V4_M` $\to$ `V4_{S,D}` (plus attenuated sensory trace `0.65 * eff_ab`); `V4_S` (`16 ms`) $\to$ `PFC_M` $\to$ `PFC_{S,D}`.
  - **Emergent Unassigned Sequence Context in `PFC`:** Continuous-time slow trace (`z_slow`, 24 units, `tau_slow in [2.2, 2.8] s`, symmetric `theta_h in [0.20, 0.88]`, `sigma = 0.040`) + local unsupervised predictive transition plasticity `W_pred` (`eta = 0.30, decay = 0.01`), driving sparse (`30%`) mismatch excitation `err_ab` into `PFC_S` and `PFC_D`.
  - **Canonical Extragranular Feedback Routing (`D -> S/D`, bypassing `M`, `40 ms` per hop):** `PFC_D` (`40 ms`) $\to$ `V4_{S,D}` (`0` to `V4_M`); `V4_D` (`40 ms`) $\to$ `V1_{S,D}` (`0` to `V1_M`). Total `PFC -> V1` lag = `80 ms` vs. `V1 -> V4 -> PFC` lag = `32 ms`.
- **Experimental Battery:**
  1. Dual-protocol Westerberg–Xiong (`westerberg_xiong_500ms` & `canonical_531ms`): `80` hab + `80` main (`80% AAAB / 20% AAAA`) vs. paired `80 + 60` control (`50% AAAA / 50% BBBB`); per-area & per-layer `E, PV, SST` `(P4 - P3)_main - (P4 - P3)_ctrl` (`_seed_inference`), `cluster_permutation_test_1d` (`n_perm = 500`), `%` selective units, onset latencies (`LO_V1 < LO_V4 < LO_PFC`; `GO_PFC < GO_V4 < GO_V1`), and extragranular-vs-granular GO index `((S_GO + D_GO)/2 - M_GO)`.
  2. Westerberg–Xiong Fig. 4 inhibitory breakdown (`E, PV, SST` across `V1, V4, PFC`).
  3. De-confounded `8x8` counterbalanced reversal + step-by-step hierarchical ablations (`canonical_531ms`, `n_ep = 80`): `M2_3area_plastic`, `M3c_3area_static`, `Ablate_PFC_to_V4_FB`, `Ablate_V4_to_V1_FB`.
  4. Active fixation `T2` compatibility check (`k_v = 0.0`).
- **Stop Rules:** Any area mean rate outside `[2.0, 80.0] Hz`, non-finite metrics, or lock violation.

---

## 2. LANSA P2: Full Herrera Fig. 1–5 Experimental Battery

- **Script:** `scripts/run_lansa_p2_herrera_full_battery.py`
- **Output:** `results/lansa_divergence/lansa_p2_herrera_full_battery_v1.json`
- **Baseline Circuit & Operator:** `U4_LaminarSeparated_Macaque` (`alpha_eph = 1.0`, `n = 5` seeds `[0..4]`, `dt = 0.2 ms`, `4000 ms`, `500 ms` discard), evaluated with both spiking PSD/SL maps and Kirchhoff-conserving (`max_kirchhoff_err < 1e-12`) *in vivo* $I_h$ cable (`rm_S=10, rm_M=10, rm_D=5`) under `pia_m0.50`, exact `guide_tube_m0.80`, and `unipolar` at `f_tuft_ext in {0.20, 0.50, 0.80}`.
- **Four Batteries (23 conditions total):**
  1. **Fig. 1 & 2 (Stimulus Invariance, 4 stimuli):** `grating_0deg`, `grating_45deg`, `natural_scene_static`, `natural_movie_dynamic` (via `jomission/visual/lgn_filters.py` + `W_tc`); per-layer/cell-type (`E, PV, SST, VIP`) rates & PSDs (`4–100 Hz`), spiking & physical LFP SL maps, pairwise stimulus SL correlation/SSIM, and 1 s (`[1000..2000] ms`) seed-0 spike raster arrays.
  2. **Fig. 3 (Interneuron Silencing, 6 conditions on `grating_0deg`):** `silence_all_PV`, `silence_all_SST`, `silence_all_VIP`, `silence_S_PV`, `silence_M_PV`, `silence_D_PV` (zeroing outgoing weights + `-400 pA` clamp so silenced population rate = `0.0 Hz`).
  3. **Fig. 4 (Layer Silencing, Isolated Layers & L4 Fractional PV, 10 conditions):** `silence_S_all`, `silence_M_all`, `silence_D_all`; `isolate_S_only`, `isolate_M_only`, `isolate_D_only`; `M_PV_silence_{25,50,75,100}pct`.
  4. **Fig. 5 (`M <- D` Parameter Swap in Isolated `M`, 3 conditions):** `swap_M_with_D_tau_PV` (`4.0 -> 8.0 ms`), `swap_M_with_D_rec_weight` (`1.5x -> 3.0x` `M->M` exc), `swap_M_with_D_both`.
- **Stop Rules:** Baseline mean E rate `<= 0` or `> 50 Hz`, perturbed E rate non-finite or `>= 200 Hz`, silenced population rate `> 0.01 Hz`, or `max_kirchhoff_err >= 1e-12`.
