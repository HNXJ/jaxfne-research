# Pre-Execution Specification: Tier 1 `Lite` — Rung 1 (`fixation task`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `DEV_REPAIR_APPLIED` (coupling & causal opponent-lead updated after Runs 1–2 diagnostic failures; pre-execution spec originally `ACCEPT`ed by critic `ffce51b9`)  
**Engine:** `jaxfne==0.5.19` (`simulate_adex_hdp_registered`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `LITE_R1_DEV_SEEDS_10 = [14101..14110]` (allowed `[14100..14899]`; confirmatory `[14127..14134]` locked and forbidden).  
**Output receipt:** `works/fixation-oglo/data/techtree_lite_r1_fixation_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/lite_r1_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous `state` carry with zero membrane resets.

## 1. Scientific Question

Can a minimal 3-area laminar `AdexEph TFNE` spiking network (`V1 → V4 → PFC`, `N = 135` AdEx E–I neurons, `dt = 0.1 ms`, sparse distance-weighted lateral voltage coupling `ephaptic_field`) maintain physiological firing rates across all areas and cell classes while autonomously driving a closed-loop 2D `FixationBoat` (`[-10, 10]^2`) through `ITI → ACQUISITION → ACTIVE (1.0 s)` using purely causal Case-2 sensory currents and opponent `PFC(D)` motor readout?

## 2. Exact Architecture (`Lite`, `N = 135`)

- **Neurons & layers:** 3 areas (`V1`, `V4`, `PFC`) × 3 layers (`S`, `M`, `D`) × `(12 E + 3 PV)` = **`135` neurons** (`108 E`, `27 PV`). In each layer, the 12 `E` neurons partition evenly into 4 directional channels (`0:+x`, `1:-x`, `2:+y`, `3:-y`, 3 neurons/channel).
- **Biophysics (`ADEX_CELL_TYPE_DEFAULTS`):** Native `make_adex_params` for `E` and `PV` (`C_pF = 200`, `gL_nS = 10`, `EL_mV = -65`, `VT_mV = -50`, `Vreset_mV = -65`, `Tref_ms = 5.0`; `E`: `Delta=2.0, tauw=500, a=4, b=50`; `PV`: `Delta=0.5, a=0, b=0`).
- **Receptors:** Receptor 0 = AMPA (`E_rev = 0.0 mV`, `tau = 5.0 ms`); Receptor 1 = GABA_A (`E_rev = -80.0 mV`, `tau = 10.0 ms`).
- **3D laminar geometry & ephaptic kernel:**
  - Area origins along `x`: `V1 = 0 µm`, `V4 = 5000 µm`, `PFC = 10000 µm`.
  - Layer depths along `z`: `S = 200 µm`, `M = 500 µm`, `D = 800 µm`.
  - Within-layer offsets along `y`: uniform spacing in `[0, 180] µm` (jittered by `10 µm` deterministic grid so zero coincident coordinates).
  - Sparse Gaussian kernel: `ephaptic_kernel(positions, sigma=100.0, cutoff=300.0, normalize="row")`, `v_rest = -65.0 mV`, `alpha = 0.02 1/ms` (ablation: `alpha = 0.0 1/ms`). Cross-area distance is `>= 5000 µm >> 300 µm`, guaranteeing **0 cross-area ephaptic edges**.
- **Synaptic connectivity (explicit deterministic edge list, `delay = 1.0 ms` local, `4.0 ms` inter-area):**
  - Within-layer local E–I: `E → E` (same channel, `0.35 nS`), `E → PV` (all-to-all within layer, `0.75 nS`), `PV → E` (all-to-all within layer, `1.60 nS`), `PV → PV` (recurrent damping, `0.60 nS`).
  - Within-area interlaminar: `M(E) → S(E)` (channel-preserving, `12.0 nS`), `S(E) → D(E)` (channel-preserving, `12.0 nS`), `S(E) → M(PV)` (weak feedback stabilization, `0.18 nS`).
  - Inter-area feedforward (channel-preserving): `V1(S, E) → V4(M, E)` (`12.0 nS`), `V4(S, E) → PFC(M, E)` (`12.0 nS`).
  - Inter-area feedback (channel-preserving): `PFC(D, E) → V4(D, E)` (`0.45 nS`), `V4(D, E) → V1(D, E)` (`0.45 nS`).
- **Background drive:** Tonic subthreshold/peri-threshold `I_ext_pA` (`E = 160.0 pA`, `PV = 88.0 pA`) + independent Poisson background spikes (`80 Hz`, `0.85 nS`, `ext_receptor = 0`, `dt = 0.1 ms`) maintaining spontaneous physiological activity in `ITI`.

## 3. Closed-Loop `FixationBoat` Protocol

- **Environment:** `jomission.fixation_boat.env.FixationBoatConfig` (`dt_s = 0.02` = `200 × 0.1 ms` `AdexEph` substeps per control step, `beta = 0.5`, `bound = 10.0`, `acq_radius = 1.0`, `iti_ms = 400.0`, `active_duration_s = 1.0`, `case = "case2"`).
- **Causal sensory input to `V1(M)`:** At each 20 ms control step, the network receives only the causal Case-2 observation `obs = [max(0, x), max(0, y), max(0, -x), max(0, -y)]` remapped to layer channels `[+x, -x, +y, -y]` (strictly `0.0` during `ITI`). A strictly causal opponent retinal motion-lead signal derived from `obs_t` and `obs_{t-1}` (zero privileged velocity state; derivative zeroed when `state == ITI` or `prev_state == ITI`) drives `V1(M)` directional `E` channels via rectified opponent currents (`e_x = obs[+x] - obs[-x]`, `de_x = clip((e_x - prev_e_x)/dt_s, -8, 8)`, `u_x = 180 e_x + 55 de_x`, similarly for `y`, clipped to `[0, 340] pA` per channel) during the 20 ms chunk (preserving continuous `state` carry with zero membrane resets).
- **Opponent `PFC(D)` motor readout:** `PFC(D)` directional `E` spike rates over each 20 ms chunk are low-pass filtered (`tau_syn = 40 ms`) and read out symmetrically as `action = -0.45 * [r(+x) - r(-x), r(+y) - r(-y)]` (strictly `0.0` during `ITI`).
- **Controls (same `n = 10` seeds `[14101..14110]`):**
  - `AdexEph_alpha002` (primary candidate, `alpha = 0.02 1/ms`)
  - `AdexEph_alpha000` (exact zero-ephaptic ablation, `alpha = 0.0 1/ms`)
  - `ZeroAction` (negative control: action `= 0`)
  - `ShuffledCase2` (adversarial control: swapped `x/y` and flipped signs)
  - `Case2PD` (analytic reference positive control)

## 4. Six Noncompensatory Qualification Gates (`R1-G1..R1-G6`)

| Gate | Criterion | Pass Rule |
|---|---|---|
| `R1-G1` | `alpha = 0.0` bitwise parity vs rule-free `simulate_adex` (CPU, same backend) | `max|ΔV| == 0.0 mV`, spike diff `== 0`, `ephaptic` cross-area edges `== 0` |
| `R1-G2` | Physiological admissibility (all 3 areas × `E/PV`, `n = 10`) | `all_finite == True`, `E` mean in `[1.0, 25.0] Hz`, `PV` mean in `[2.0, 50.0] Hz`, max single-cell rate `< 80.0 Hz`, zero runaway |
| `R1-G3` | Autonomous closed-loop fixation (`n = 10`, `AdexEph_alpha002`) | Valid fixation success `>= 90%` (`>= 9/10` seeds hold `|p| < 1.0` for `1.0 s`), mean active error `< 0.50`, beats both `ZeroAction` and `ShuffledCase2` on `10/10` seeds (exact `2^10 = 1,024` sign-flip `p = 0.00195`) |
| `R1-G4` | Paired CRN ephaptic ablation (`alpha = 0.02` vs `0.0`, `n = 10`) | Reported with 95% `t_9` CIs and exact sign-flip `p` for mean rate, pairwise `V_mV` correlation, and active error (honest observation: positive, null, or negative preserved verbatim) |
| `R1-G5` | Timestep robustness & determinism (`seed = 14101`) | Both `dt = 0.1 ms` and `dt = 0.05 ms` pass physiological bounds & fixation; repeat-run `max_rel_diff <= 0.01` |
| `R1-G6` | Visualization contract `V0–V3` | All 4 PNG figures generated and visually inspected (`V0` schematic + kernel, `V1` 1 s spontaneous raster, `V2` closed-loop trial raster + 2D trajectory + radial convergence & hold (`Radius |p|`), `V3` 10-seed summary atlas) |

## 5. Stop Rule & Scope

- **No retuning on confirmatory seeds `[14127..14134]`** (locked and forbidden).
- **No advancement to Rung 2 (`fixation flash`)** until Rung 1 passes all noncompensatory gates and receives independent non-writer `VERDICT: ACCEPT`.
- If `R1-G2` or `R1-G3` fails on dev seeds, diagnose mechanistically from `V1/V2` rasters before any bounded dev-seed parameter adjustment, preserving every failed diagnostic run verbatim.
