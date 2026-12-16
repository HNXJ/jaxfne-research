# Pre-Execution Specification: P7 — Collective Current Eigenmodes, Passive/Replay/Closed-Loop Decomposition, Matched Delay Isolation, Density vs. Radius Scaling, Spectral-Map Factorial & Ephaptic Strength

- **Date:** 2026-12-16
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `379499f`
- **Paired Seeds:** `[1001, 1002, 1003]` (`duration_ms = 5000.0`, `discard_ms = 1000`, `dt_ms = 0.2`)
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched; `SPEC_P5B`, `SPEC_P5C`, `SPEC_P6`, frozen Figure 7, `paper/jomission_lansa_v4_herrera/main.tex`, and all historical manuscripts/sealed artifacts untouched.

---

## 1. Mandatory Numerical Invariants & Observables
- **Kirchhoff conservation:** `kirchhoff_max_err < 1e-12` on every 32-segment Rall cable kernel.
- **Exact algebraic closure:** `max |P_exact - (P_self + P_within + P_between)| / max(P_exact) < 1e-5`.
- **Collective mode closure:** `max |sum_m P_mode[m] - P_exact| / max(P_exact) < 1e-5`.
- **Hermitian PSD check:** `min_eig(G) / max_eig(G) >= -1e-10` on every empirical Gram matrix `G = Q^H Q / n_real`.
- **Spectral-map observables (reported as `mean ± SEM`):** `r_ab`, `r_gm40`, `r_gm50`, `ssim_100`, `ds_ab`, `sd_gm40`, `z_cross_mm` (interpolated depth where normalized $\alpha/\beta$ crosses normalized $\gamma_{40}$), `l2_map_err` (RMSE of normalized 4–100 Hz map vs. `PROTO`), signed `P_self / P_within / P_between`, and `S–D` cross-spectrum coherency/phase.

---

## 2. Six Pre-Declared Experimental Blocks

1. **Block 1 (`sigma_inf` vs. Local Connectivity & Collective Current Eigenmodes):**
   - Compare `sigma_0.10_raw`, `sigma_0.20_raw`, `sigma_inf_Kmatched` (uniform connectivity with exact per-population-pair realized edge count matching `sigma_0.20_raw`), and `sigma_inf_raw` (`sigma_xy = inf`, full Allen local probabilities), all with `intralaminar_pv = True`, `delay_mode = "3d"`, rate-matched recalibrated per structural variant.
   - Compute thin SVD of $\mathbf{Q}(\omega) \in \mathbb{C}^{17960 \times 12}$ per frequency bin: source variance fractions of modes 1–3, participation ratio $\mathrm{PR} = (\sum \lambda_m)^2 / \sum \lambda_m^2$, exact geometry-weighted LFP power fractions of Mode 1 and Top-3 modes, Mode-1 laminar/receptor composition, and SL scores of Mode 1, Top-3, and Residual ($m \ge 4$) modes.
2. **Block 2 (4-Stage Passive $\to$ Independent Replay $\to$ Within-Layer Replay $\to$ Closed-Loop Ladder):**
   - Evaluated on both `sigma_0.20_raw` and `sigma_inf_raw` using identical `K_pia_r010`:
     - `L0_passive_shot`: exact analytical independent Poisson shot noise matching each cell's realized `k_in`, `w_syn`, `tau`, driving forces (`58 mV` AMPA, `22 mV` GABA), and realized closed-loop rates.
     - `L1_indep_replay`: per-cell independent circular time-shift ($\Delta t_i \sim \mathrm{Uniform}[0, T)$) of closed-loop currents.
     - `L2_within_replay`: per-layer circular time-shift ($\Delta t_S, \Delta t_M, \Delta t_D$).
     - `L3_closed_loop`: exact unshifted closed-loop $P_{\mathrm{exact}}$.
3. **Block 3 (Matched Delay Mean, Dispersion, and Distance-Dependence Isolation):**
   - `Del_det_2ms` ($\mu=2.0, \sigma=0$), `Del_det_lam` (deterministic intra `3.6 ms`, inter `4.8 ms`, $\sigma=0$), `Del_shuffled_strat` (exact within-intra and within-inter permutation of `Del_3d_orig` delays), and `Del_3d_orig` (`1.12–9.00 ms`), all on `sigma_0.20_raw`.
4. **Block 4 (Density vs. Radius Scaling, Signed Coherent Fractions, PSD Audit & `r0` Sensitivity):**
   - Fixed-$R$ density scaling ($f \in \{0.2, 0.4, 0.6, 0.8, 1.0\}$, 5 draws/level) and radius scaling ($R_{\mathrm{eval}} \in \{0.20, 0.35, 0.50, 0.65, 0.80\}\text{ mm}$) WITH and WITHOUT 3D radial volume-conductor falloff across `sigma_0.10_raw`, `sigma_0.20_raw`, `sigma_inf_Kmatched`, and `sigma_inf_raw`.
   - Signed `P_within < 0` and `P_between < 0` bin fractions + `r0 in {0.02, 0.05, 0.10, 0.15, 0.20} mm` sensitivity on `sigma_0.20_raw`.
5. **Block 5 (Full $2\times 2\times 2$ Morphology × Kinetics × PV Spectral-Map Factorial + Peak-Matched Counterexample):**
   - 9 conditions (`Morph: bio/flat` × `Kin: bio/flat_charge` × `PV: intra/cross`, plus `K_flat_peak`), reporting main effects and interactions on `SSIM`, `r_gm40`, `sd_gm40`, `ds_ab`, `z_cross_mm`, and `l2_map_err`.
6. **Block 6 (Physiological Ephaptic Coupling Quantification):**
   - `alpha_eph in {0.0, 1.0, 5.0, 20.0}` on `sigma_0.20_raw`, reporting `E_rms_mV_per_mm` (`S, M, D`), `dV_eph_rms_mV` (`S, M, D`), `P_self/within/between`, and SL spectral-map scores.
