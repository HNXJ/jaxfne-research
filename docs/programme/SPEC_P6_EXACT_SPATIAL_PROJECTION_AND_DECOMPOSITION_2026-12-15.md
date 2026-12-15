# Pre-Execution Specification: P6 — Exact 4,490-Cell 3D Spatially Resolved LFP Projection, Delay Rotation vs. Dispersion, Kinetic/Morphology/PV Ablations, Spatial Scaling ($N$ vs. $N^2$), and Ephaptic Covariance Reorganization

- **Date:** 2026-12-15
- **Repository:** `HNXJ/jaxfne-research` (`/mnt/d/repos/_jomission_clone_2`, branch `dev`)
- **Base SHA:** `84ae412`
- **Hard Locks Preserved:** `seed 2026` strictly locked; `G-FIXATION-OGLO` and all omission tokens/paths strictly untouched; `SPEC_P5B`, `SPEC_P5C`, frozen Figure 7, and all historical manuscripts/sealed artifacts strictly untouched.

---

## 1. Scientific Purpose
Test the mathematical qualification of P5-C by replacing the population-averaged kernel factorization ($\bar{\mathbf{k}}_l^{\mathsf{H}} \bar{\mathbf{S}}_{ll'} \bar{\mathbf{k}}_{l'}$) with the **exact $N_E = 4{,}490$-cell spatially paired Kirchhoff-conserving 3D Rall cable projection** at every neuron's exact 3D soma coordinate $(x_i, y_i, z_i)$:
$$P_{\phi,\mathrm{exact}}(\mathbf{r},\omega) = \sum_{i,j=1}^{N_E} \mathbf{k}_i^{\mathsf{H}} \mathbf{S}_{ij}(\omega) \mathbf{k}_j = P_{\mathrm{self}} + P_{\mathrm{within}} + P_{\mathrm{between}},$$
and quantify the causal contributions of delay rotation vs. dispersion, charge- and peak-matched synaptic kinetics, dendritic morphology, intralaminar PV localization, spatial correlation length $\sigma_{xy}$, and endogenous ephaptic coupling $\alpha_{\mathrm{eph}}$.

---

## 2. Five Pre-Declared Experimental Blocks (`n = 3` seeds `[1001, 1002, 1003]`, `duration = 5000 ms`, `discard = 1000 ms`)

1. **Block 1 (Exact 4,490-Cell Projection vs. Population Factorization):**
   - Record 1-ms binned 4-component local recurrent currents `[AMPA_rec_basal, AMPA_rec_tuft, GABA_PV, GABA_SST_VIP]` for all `N_E = 4,490` pyramidal cells (`S_E=1,513`, `M_E=1,811`, `D_E=1,166`), project through each cell's exact 3D Kirchhoff-conserving (`< 1e-12`) cable kernel $\mathbf{k}_i(z, \omega)$ with off-probe pial referencing (`-0.70 mm`) and guide-tube referencing (`-0.80 mm`) at both `r0 = 0.05 mm` and `r0 = 0.10 mm`.
   - Verify exact algebraic closure `max |P_exact - (P_self + P_within + P_between)| / max(P_exact) < 1e-5` and compare directly against P5-C's factorized 1D on-axis and 3D disk projections.
2. **Block 2 (Delay Mean [Phase Rotation] vs. Delay Dispersion [Decoherence]):**
   - 2×2 factorial at `w_rec_scale = 1.00`, `intralaminar_pv = True`, exact 4,490-cell 3D projection:
     - `D00`: deterministic `2.0 ms` ($\mu = 2.0, \sigma = 0.0\text{ ms}$)
     - `D10`: deterministic `4.8 ms` ($\mu = 4.8, \sigma = 0.0\text{ ms}$; pure phase rotation, $|D(\omega)| = 1$)
     - `D01`: dispersed short-mean (`Uniform[1.0, 3.0] ms`, $\mu = 2.0, \sigma = 0.58\text{ ms}$)
     - `D11`: full P5-C 3D distance-dependent delays (`1.12–9.00 ms`, $\mu = 3.92\text{ ms}$, inter-layer $\mu = 4.76\text{ ms}$)
   - Report $P_{\mathrm{self}}, P_{\mathrm{within}}, P_{\mathrm{between}}$, cross-layer coherency $|\langle \phi_S \phi_D^* \rangle| / \sqrt{P_S P_D}$, and effective phase $\psi_{SD}(\omega)$ in `10–30 Hz` and `40–100 Hz`.
3. **Block 3 (Charge-Matched & Peak-Matched Kinetic × Morphology × Intralaminar-PV Ablation):**
   - Exact 4,490-cell 3D projection with rate-matched recalibration per structural variant:
     - `K_flat_charge`: uniform $\tau_{\mathrm{PV}} = \tau_{\mathrm{SST}} = 6.0\text{ ms}$, charge-matched ($w \propto 1/\tau$)
     - `K_flat_peak`: uniform $\tau_{\mathrm{PV}} = \tau_{\mathrm{SST}} = 6.0\text{ ms}$, peak-matched ($w$ fixed)
     - `M_flat`: uniform morphology across S/M/D ($L = 0.50\text{ mm}$, $d = 2.4\text{ }\mu\text{m}$, soma $17\text{ }\mu\text{m}$)
     - `PV_cross`: `intralaminar_pv = False`
     - `KM_flat_charge`: uniform kinetics (charge-matched) + uniform morphology.
4. **Block 4 (Spatial Correlation Length $\sigma_{xy}$, Nested Disk-Radius Scaling $N$ vs. $N^2$, and Radial $C_{ll'}(r, \omega)$):**
   - Measure radial pairwise current correlation $C_{ll'}(r, \omega)$ across 8 radial bins $r \in [0, 0.80]\text{ mm}$.
   - Sweep $\sigma_{xy} \in \{0.10, 0.20, 0.40, \infty\}\text{ mm}$ (`n = 2` seeds each) and nested evaluation disk radii $R_{\mathrm{eval}} \in \{0.20, 0.35, 0.50, 0.65, 0.80\}\text{ mm}$ to fit empirical scaling exponent $\beta = \mathrm{d}\log P_{\mathrm{coh}} / \mathrm{d}\log N(R)$.
5. **Block 5 (Ephaptic Coupling Covariance Reorganization $\alpha_{\mathrm{eph}} \in \{0.0, 1.0, 5.0\}$):**
   - Exact 4,490-cell 3D projection (`n = 3` seeds) measuring $P_{\mathrm{self}}, P_{\mathrm{within}}, P_{\mathrm{between}}$, cross-layer coherency/phase, and `r_ab, r_gm40, SSIM`.
