# Pre-Execution Specification: P5 — 7-Figure LANSA Upgrade (Rate-Matched Macaque+Allen V1, Angular Probe, 2×2×2 Sweeps with Lyapunov Maps, and Spatial Point-Process Toy Model)

- **Date:** 2026-12-15
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `f51506c1119ec70c5e6798e96f202b4814da90a2`
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched; historical manuscripts (`paper/jomission_lansa_v2*`, `paper/jomission_lansa_v3_herrera/`, `paper/jomission_fixation_v*`, `paper/jomission_fixation_glo_v1/`), `spec.py`, `conditions.py`, and existing `manifests/sealed_artifacts.json` entries untouched.

---

## 1. Diagnosis of P4 Over-Firing (`f51506c`)
In P4 `N2_Macaque_CampagnolaTau`, `PV` (`21.8–32.3 Hz`), `SST` (`18.5–27.2 Hz`), and `VIP` (`20.4–26.7 Hz`) fired 2–4× above physiological awake V1 targets in hyper-synchronous ~21 Hz burst stripes (producing harmonic comb peaks at 21, 42, 63, 84, 105 Hz) due to:
1. Uniform `2240 Hz * 2.5 nS` external Poisson drive onto all `E/PV/VIP` (especially overdriving high-input-resistance `VIP` with `gL = 2.47 nS`), and
2. Unattenuated `PORT_SPEC` weights (`2/3/5 nS`) on dense Allen `E <-> I` connectivity.

---

## 2. P5 Rate-Matched Macaque + Full Allen V1 Architecture
- **Densities:** Exact Chen et al. (2023) macaque V1 laminar `E/PV/SST/VIP` counts (`N = 5,000`).
- **Connectivity:** Full 12×12 `(S, M, D) x (E, PV, SST, VIP)` matrix from `docs/laminar_motif/data/allen_v1_blocks.json` (`em._allen_collapse_probs(include_vip=True)`), including `S <-> D`, `PV -> SST`, `SST -> VIP`, and `VIP -> SST`, scaled by one uniform `scale_allen` (`mean local E->E = 0.10`, capped at `0.55`).
- **Conductance & Kinetics:** Campagnola kinetics (`tau_AMPA = 2.0 ms`, `tau_PV = 4/4/8 ms`, `tau_SST = 15.0 ms`, `tau_VIP = 8.0 ms`) + endogenous ephaptic coupling (`alpha_eph = 1.0`) + one uniform global recurrent weight scalar `w_rec_scale` (zero per-layer frequency tuning).
- **Homeostatic Rate Matching (Zero Spectral Term):** Calibrate per-population scalar external Poisson rate `ext_rate_hz[pop]` strictly against `INDEPENDENT_RATE_TARGETS_HZ` (`E: 2/4/5 Hz`, `PV: 15/18/16 Hz`, `SST: 6/7/8 Hz`, `VIP: 8/6/5 Hz`) so the column operates in an asynchronous-irregular / weakly coherent cortical regime (`CV_ISI >= 0.45`, `sync_frac < 0.05`, no comb harmonics).

---

## 3. Exact 7-Figure Programme & Modules (`A`–`E`)
1. **Fig. 01 (`Module A`):** Architecture overview (Chen 2023 macaque densities, full Allen 12×12 connectivity, and Spiking → Cable LFP pipeline).
2. **Fig. 02 (`Module A`, `n = 5` seeds `[1001..1005]`):** All-in-one Rate-Matched Spiking Raster → Achieved vs Target Firing Rates → Population PSDs → Layer RWS Traces → RWS-LFP SL Map → Physical Cable LFP SL Map (`0 deg` perpendicular, off-probe `pia_m0.70`, `kirchhoff_max_err < 1e-12`) → Empirical `PROTO`. Saves `S_12_mean(f)` (`[150, 12, 12]`).
3. **Fig. 03 (`Modules B & C`):**
   - **Panel A (3D Angular Probe):** Exact 3D Kirchhoff-conserving cable kernels (`n_cells = 60/layer` in `r <= 0.40 mm`) evaluated at `theta in {0, 15, 30, 45, 60, 75, 90}` degrees from perpendicular (`0 deg`) to parallel (`90 deg`), projecting `S_12_mean(f)` to SL maps and `r_ab(theta), r_gm40(theta), SSIM(theta), M(theta)`.
   - **Panel B (`2×2×2` Cell-Type Gain Sweep, `n = 3` seeds `[1001..1003]`):** All 8 corners `(g_E, g_PV, g_SST) in {0.7, 1.3}^3`.
4. **Fig. 04 (`Module C` — Lyapunov-like Dynamical Map of `E × PV × SST` Sweep):** Twin-trajectory perturbation (`+1.0 pA` on 50 E cells for `1 ms` at `t = 1000 ms`, identical RNG key) yielding `lambda_FTLE`, divergence `log d(t)`, `CV_ISI`, Fano factor, `(RWS_S, RWS_D)` phase portraits, and stability-vs-motif phase contours.
5. **Fig. 05 (`Module D` — `2×2×2` Laminar External Poisson Drive Sweep, `n = 3` seeds `[1001..1003]`):** All 8 corners `(drive_S, drive_M, drive_D) in {0.6, 1.4}^3`, 8 SL maps, firing-rate shifts, and factorial main effects/interactions.
6. **Fig. 06 (`Module D` — Lyapunov-like Dynamical Map of `S × M × D` Drive Sweep):** Twin-trajectory `lambda_FTLE`, divergence `log d(t)`, stability-vs-motif phase plane, `(RWS_S, RWS_D)` attractors, and intrinsic-vs-extrinsic sensitivity comparison.
7. **Fig. 07 (`Module E` — Vanilla Statistical Spatial Point-Process Toy Model):** 3D uncoupled random `E, PV, SST` Poisson neurons matched to Chen 2023 densities and `Fig. 02` firing rates, filtered by exponential synaptic kernels (`tau = 2, 4/4/8, 15 ms`) and projected through the exact `pia_m0.70` cable operator: closed-form Campbell-theorem $T \to \infty$ SL map (`rho = 0` and `rho in {0.005, 0.02, 0.05}`), Monte Carlo convergence (`T = 2, 5, 20, 60 s`), and comparison against coupled `Fig. 02` and `PROTO`.
