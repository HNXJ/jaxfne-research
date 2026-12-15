# Pre-Execution Specification: P4 Natural Emergent Spectrolaminar Motif in Macaque V1

- **Date:** 2026-12-15
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `0dda6d18579b48a4bba27d6ab073727e524ec259`
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched; historical manuscripts (`paper/jomission_lansa_v2*`, `paper/jomission_lansa_v3_herrera/`, `paper/jomission_fixation_v*`, `paper/jomission_fixation_glo_v1/`), `spec.py`, `conditions.py`, and existing `manifests/sealed_artifacts.json` entries untouched.

---

## 1. Root-Cause Diagnosis of `U4` Failure (Preserved as Historical Negative Control)

1. **Weak Recurrent Loop Gain & Finite-Size Shot-Noise Floor:**
   - `U4` (`N = 1,350`, `w0 = 0.8 nS`, external Poisson drive onto all 12 populations including `SST`, only `7 D_PV` and `17 S_PV` cells) operated ~15–20x below `PORT_SPEC` / `V1_reference_block` recurrent conductance scale (`N = 14,251`, `Q = 2/3/5 nS`, `SST` undriven externally).
   - `D_E` fired fastest (`4.95 Hz`) with the fewest neurons (`315` vs `489` in `M_E`), yielding a `1.9x` higher white Poisson shot-noise floor (`r / N_E = 0.0157` vs `0.0083`) across 4–100 Hz and no narrowband L4 PING gamma peak (`M_PV` silencing `0.97–1.05x`).
2. **Interior-Contact Referencing Bug (`pia_m0.50`):**
   - `scripts/run_lansa_p1b_lfp_dipole_resolution.py:157-159` subtracted `CHANNELS[idx_pia]` where `CHANNELS[2] = -0.50 mm` is an **interior** probe contact of the 21-channel probe (`-0.60` to `+0.40 mm` rel. L4), forcing channel 3 identically to `0.0` at every frequency and inflating 1D Pearson `r_ab` from `+0.254` (off-probe `guide_tube_m0.80`) to `+0.705` while 2D `SSIM` remained `0.298`.
3. **Single-Seed Plotting & Extent Bug:**
   - `scripts/generate_p3_manuscript_figures.py:139-140` plotted single-seed `lfp_sl_map_pia_ft80_seed0` with `extent=[4.0, 100.0, 16, 1]` on a `(21, 97)` array.

---

## 2. P4 Natural-Emergence Design (Zero Spectral Optimization, Zero Hand-Forced Weight Multipliers)

- **Laminar Cell Densities:** Exact measured macaque V1 Chen et al. (2023) fractions from `results/anatomy/macaque_population_tensor.json` (`E, PV, SST, VIP` across `S = L2/3`, `M = L4`, `D = L5/6`) scaled to `N = 5,000` (or `4,000` if GPU memory/runtime requires). In Chen 2023 V1: `M` (L4) is PV-dominated (`SST/PV = 0.56`), `D` (L5/6) is SST-dominated (`SST/PV = 1.58`, minimal VIP), and `S` (L2/3) has dense `VIP` interneurons disinhibiting `SST`.
- **Recurrent Conductances & Connectivity:** `PORT_SPEC` conductance scale (`Q_EE = 2.0 nS`, `Q_EI = 3.0 nS`, `Q_PV_E = 5.0 nS`, `Q_PV_PV = 5.0 nS`, `Q_SST_E = 2.67 nS` charge-conserved for `tau_SST = 15 ms`, `Q_SST_PV = 5.0 nS`, `Q_VIP_SST = 5.0 nS`), with Campagnola/Allen EM cell-type probabilities scaled by uniform `K`-conservation (no layer-specific `3x D->D` multipliers).
- **External / Visual Drive:** Private Poisson background + LGN visual drive targeting **`E`, `PV`, and `VIP` only**; **`SST` is undriven externally** (responding endogenously to local `E` recurrence and `VIP` disinhibition).
- **Strictly Off-Probe Referencing Contract:**
  - `z_all = np.concatenate([CHANNELS, [-0.80, -0.70]])` evaluated directly through the Kirchhoff-conserving cable Green's function (`kirchhoff_max_err < 1e-12`).
  - `unipolar`, exact `guide_tube_m0.80` (`z_ref = -0.80 mm < CHANNELS.min() = -0.60 mm`), and exact off-probe `pia_m0.70` (`z_ref = -0.70 mm < CHANNELS.min() = -0.60 mm`).
  - Mechanical invariant: `min(max_over_freq(map_ch)) > 0.0` across all 21 probe contacts (zero dead/zeroed interior rows).

### Prospective Arms (`n = 5` dev seeds `[1001, 1002, 1003, 1004, 1005]`)

1. `N0_Macaque_Natural_UnifTau`: Exact Chen 2023 V1 densities + Campagnola/Allen connectivity ratios + `PORT_SPEC` conductance scale + uniform kinetics across layers (`tau_AMPA = 2.0 ms`, `tau_PV = 6.0 ms` or `8.0 ms`, `tau_SST = 15.0 ms`, `tau_VIP = 8.0 ms`, `delay = 2.0 ms`, `alpha_eph = 1.0`).
2. `N1_Macaque_VIP_Ablated`: Identical to `N0` with `VIP -> SST` weight set to `0.0`.
3. `N2_Macaque_CampagnolaTau`: Identical to `N0` with measured Campagnola layer-specific `tau_PV` (`4.0 ms` in `S/M`, `8.0 ms` in `D`).
4. `N3_ShuffledDensity_Null`: Same `N`, same total synapses, same kinetics, uniform laminar `PV/SST/VIP` fractions (falsifier control).
5. `N4_T1_RhoBridge_N5000`: Exact `PORT_SPEC` `caminos_stack` `rho = {0.25, 1.0, 2.0}` density gradient at matched `N = 5,000` and `dt = 0.2 ms` (direct bridge to `V1_reference_block.png`).

---

## 3. Primary Quantitative Acceptance Criteria (5-Seed Mean Maps vs Empirical `PROTO`)

- **Physiological firing rates:** `E` in `1–20 Hz`, `PV` in `5–60 Hz`, `SST` in `2–40 Hz` (no epileptic blowup or silence).
- **Genuine narrowband spiking PSD separation:** Distinct `alpha/beta` (`10–30 Hz`) peak in `D` and distinct `gamma` (`40–100 Hz`) excess in `M`/`S` over `D`, with positive `e2_motif_figure` contrast slope `M > 0` and depth-shuffle `p < 0.05`.
- **RWS-LFP SL map (`21`-contact `sigma = 0.15` probe):** `r_ab >= 0.60`, `r_gm50 >= 0.40`, `M > 0`, `SSIM >= 0.35`.
- **Physical Cable LFP SL map (`P_comp_real`, `kirchhoff_max_err < 1e-12`, off-probe `guide_tube_m0.80` / `pia_m0.70`):** Report exact `r_ab`, `r_gm40`, `r_gm50`, 2D `SSIM`, and `M` honestly, distinguishing RWS emergence from physical dipole projection.
- **Causal Herrera Fig. 3–4 test:** `silence_M_PV` (100%) must decrease `M` (and `S`) narrowband gamma power relative to baseline.
