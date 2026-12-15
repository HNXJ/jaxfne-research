# Pre-Execution Addendum: P5-C — 3D Spatial Connectivity, Axonal Conduction Delays & Intralaminar PV Reconciliation

- **Date:** 2026-12-15
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `868c2be`
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched; `SPEC_P5B_BIOPHYSICAL_LFP_RECONCILIATION_2026-12-15.md` and all historical sealed artifacts untouched.

---

## 1. Observed P5-B Diagnostic Receipts (`task-17556`, `task-17575`)

1. **Uniform all-to-all connectivity + uniform 2.0 ms delays (`w_rec_scale = 0.35`, `sync = 0.0000`):**
   - `Module A (P_indep_only)` passes: `r_ab = +0.716`, `r_gm40 = +0.383`, `SSIM = +0.334`.
   - `Module A (P_indep + P_coh_within)` passes: `r_ab = +0.582`, `r_gm40 = +0.403`, `SSIM = +0.269`.
   - `Module A (P_total)` fails gamma: `r_ab = +0.810`, `r_gm40 = -0.671`, `SSIM = -0.024`, because uniform random connectivity + constant 2.0 ms delay induces `rho_hat = 0.95–0.98` cross-cell current coherence and destructive `S–D` inter-layer gamma interference (`-1.258e+10`).
2. **Stepwise biophysical ablation (`seed = 1001`, `duration = 5000 ms`, `discard = 1000 ms`, `pia_m0.70`):**
   - **C0** (2D horizontal spatial `sigma_xy = 0.20 mm` + delays `1–6 ms`, `w = 0.78`): `rho_hat` drops 15–60× (`0.98 -> 0.015–0.11`), `P_total r_ab = +0.890, r_gm40 = -0.338, SSIM = +0.080`; top inter-layer `40–100 Hz` driver is `(M_GABA_PV, D_GABA_PV) = +7.811e7`.
   - **C1** (3D spatial `sigma_xy = 0.20 mm`, `sigma_z = 0.15/0.50 mm` + 3D axonal delays `1–9 ms`, `w = 0.78`): `P_total r_ab = +0.861, r_gm40 = -0.088, SSIM = +0.139`.
   - **C2** (3D spatial + 3D delays + strictly intralaminar PV, `w = 0.78`): `P_total r_ab = +0.778, r_gm40 = +0.185, SSIM = +0.163`.
   - **C3** (3D spatial + 3D delays + strictly intralaminar PV, `w = 1.20`): `P_total r_ab = +0.574, r_gm40 = +0.340, SSIM = +0.157`.

---

## 2. Four Biophysical Refinements at Canonical `w_rec_scale = 1.00` (Zero Spectral Optimization)

1. **3D Soma Coordinates & Gaussian Spatial Connectivity:** Assign every neuron `(x_i, y_i, z_i)` inside the `r_sheet = 0.80 mm` disk × layer depth bounds `sgf.LAYER_DEPTH_BOUNDS_MM`, with `p_ij = min(0.55, p_local * exp(-d_xy^2 / (2 * 0.20^2) - dz^2 / (2 * sigma_z^2)))`, where `sigma_z = 0.15 mm` for `PV` and `0.50 mm` for `E`, `SST`, `VIP`.
2. **Distance-Dependent 3D Axonal + Synaptic Conduction Delays:** `d_ij = clip(1.0 + d_3d / 0.15 + U(0, 1.5), 1.0, 9.0) ms` (`dt = 0.2 ms`).
3. **Strictly Intralaminar Macaque PV Basket Cells:** `p(PV_l -> post_l') = 0` for `l != l'`, preserving all Allen translaminar `E`, `SST`, and `VIP` projections.
4. **Exact Realized In-Degrees in `Module E`:** Use realized `k_in = edge_counts[pre->post] / n_post` in the current-unit Campbell and Monte Carlo toy models for 1:1 structural parity with `Module A`.

---

## 3. Pre-Declared Acceptance Criteria (`--smoke` & Full 5-Seed Run)

- `Module A` (`P_total`, `pia_m0.70`, `recurrent_only`): `r_ab >= +0.50`, `r_gm40 >= +0.20`, `SSIM >= +0.15` (seed-mean map `SSIM` also reported).
- `Module A` (`P_indep_only`): `r_ab >= +0.45`, `r_gm40 >= +0.45`, `SSIM >= +0.30`.
- `Module E` (Current-unit Campbell `rho = 0`): `r_ab >= +0.45`, `r_gm40 >= +0.50`, `SSIM >= +0.30`.
- `Module B` (3D Angular Probe `0..90 deg`): `0 deg M_slope > 90 deg M_slope`.
