# SPEC_P9: Prospective Ephaptic Coupling Programme (E0–E1 Pre-Execution Specification)

**Date:** 2026-12-16  
**Status:** DRAFT — Pending Owner Authorization (NO simulations executed; LANSA v4 publication closure remains strictly independent)  
**Baseline Circuit:** Frozen P8 `Baseline` (`sigma_xy = 0.20 mm`, intralaminar PV, 3D delays, `N = 5,000`, `N_E = 4,490`)  
**Fixed Observation Operator:** `O1_LSA_excl0.030` (analytical finite Line-Source Approximation, `rho_excl = 0.030 mm`, zero `r0` softening)

---

## 1. Scientific Question
> Does physiological endogenous ephaptic field coupling materially alter the collective dynamics and functional responsiveness of an otherwise fixed cortical circuit?

This specification governs **E0 (Physical Calibration)** and **E1 (Frozen-Circuit Acute Coupling Sweep)** only. Conditional stages **E2** (controlled perturbation), **E3** (independent constrained reoptimization), and **E4** (task-defined functional evaluation) remain gated on E0–E1 outcomes and require separate authorization.

---

## 2. E0 — Physical Calibration & Reconciliation of `alpha_eph = 20`

### 2.1 Existing `EPH-1` Implementation ([eph1.py](file:///mnt/d/repos/_jomission_clone_2/jomission/laminar/eph1.py))
- Extracellular potential and axial field are computed for a finite-column homogeneous conductor (`SIGMA_S_PER_M = 0.3 S/m`, `T_UM = 1750.0 um`, `N_AREAL_PER_MM2 = 200,000.0 mm^-2`, `LAYER_FRACTION = {"S": 0.28, "M": 0.45, "D": 0.27}`) using on-axis uniform disc sources of radius $R_m = \sqrt{N_m / (\pi n_A f_m)}$.
- Somatic polarization feedback current on neuron $j$ in layer $k(j)$ is:
  $$C[j, m] = \alpha_{\mathrm{eph}}\, g_{L,j}\, K_{\mathrm{eph}, c(j)}\, e[k(j), m],$$
  where $K_{\mathrm{EPH,MM}} = \{\mathrm{E}: 0.12\text{ mm},\; \mathrm{PV}: 0.0\text{ mm},\; \mathrm{SOM}: 0.0\text{ mm}\}$ (`eph1.py:30, 129`) and $e[k, m]$ has units of $\text{mV/mm}$ per $\text{pA}$.
- Define the dimensionless coupling ratio:
  $$\alpha_{\mathrm{eph}} = \frac{g_{\mathrm{eph}}}{g_{\mathrm{eph,phys}}},$$
  with $\alpha_{\mathrm{eph}} = 1.00$ explicitly defined as the **physiologically calibrated reference coupling** (never a tuned best-fitting value).

### 2.2 Reconciliation of `alpha_eph = 1.0` vs. Historical `alpha_eph = 20.0`
- At $\alpha_{\mathrm{eph}} = 1.0$ on the `N = 5,000` finite-column disc ($R_m \approx 85\text{--}105\;\mu\text{m}$), P7 measured $E_{\mathrm{rms}} = [0.049, 0.016, 0.186]\text{ mV/mm}$ and $dV_{\mathrm{rms}} = [0.006, 0.002, 0.022]\text{ mV}$.
- The historical $\alpha_{\mathrm{eph}} = 20.0$ sensitivity arm ($dV_{\mathrm{rms}} = 0.445\text{ mV}$ in deep layers) was a **dimensionless supra-physiological stress test** ($20\times$ nominal polarization sensitivity) whose SL contrast was inconclusive ($\Delta\mathrm{SSIM} = -0.003 \pm 0.018$, nominal 95% CI $[-0.081, +0.074]$).
- **Mandatory E0 Pre-E1 Checks (zero circuit tuning):**
  1. Verify whether finite-column disc geometry ($R_m \approx 0.1\text{ mm}$) underestimates the macroscopic cortical sheet field $E_{\mathrm{sheet}} = \lim_{R\to\infty} E_{\mathrm{disc}}(R)$ for uniform areal current density, and quantify the exact geometric ratio $E_{\mathrm{sheet}} / E_{\mathrm{disc}}(R_m)$.
  2. Audit $K_{\mathrm{eph,E}} = 0.12\text{ mm}$ against somatodendritic electrotonic length constants and verify that at $\alpha_{\mathrm{eph}} = 1.00$, $E_{\mathrm{rms}}$ ($\text{mV/mm}$) and $dV_{\mathrm{rms}}$ ($\text{mV}$) remain physiologically admissible without unphysical membrane polarization.

---

## 3. E1 — Frozen-Circuit Acute Coupling Sweep

### 3.1 Experimental Design
- **Coupling levels:** $\alpha_{\mathrm{eph}} \in \{0.00,\; 0.25,\; 0.50,\; 0.75,\; 1.00\}$ ($\alpha_{\mathrm{eph}} = 1.00$ = physiological reference).
- **Matched pairing:** Identical frozen `Baseline` connectivity/parameters (`sigma_xy = 0.20 mm`), identical `ext_hz` (no reoptimization), identical per-seed external Poisson input realizations, and fixed `O1_LSA_excl0.030` observation operator.
- **Seeds:** `SEEDS = [1001, 1002, 1003]` (`n = 3` initially; pre-declared expansion to `n = 5` `[1001..1005]` only if E1 reveals a borderline non-null effect requiring narrower seed precision).

### 3.2 Five Primary Functional Observable Dimensions
1. **Spectral organization:** `r_ab`, `r_gm40`, `SSIM_100`, `l2_map_err`, `z_cross_mm`, and within-depth laminar power spectra ($4\text{--}100\text{ Hz}$).
2. **Collective dynamics:** Exact thin-SVD gamma & alpha/beta participation ratios ($\mathrm{PR}_\gamma$, $\mathrm{PR}_{\alpha\beta}$), Mode-1 LFP power fractions ($M_{1,\gamma}$, $M_{1,\alpha\beta}$), and cross-layer current coherence.
3. **Stability:** Twin-trajectory finite-time Lyapunov exponent ($\lambda_{\mathrm{FTLE}}$), perturbation recovery time constant ($\tau_{\mathrm{rec}}$), and spontaneous firing excursion rate / $\mathrm{CV}_{\mathrm{ISI}}$.
4. **Responsiveness:** Band-limited (`2–150 Hz`, `80.0 pA`, `9,000 ms`) driven susceptibility $\hat{\chi}(\omega)$ (`S, M, D` injections), response latency, and pooled SNR.
5. **Resource efficiency:** Mean population firing rates (`E, PV, SST, VIP`) and total synaptic-event rate per second at matched external drive.

### 3.3 Controls, Uncertainty & Stopping Rules
- **Controls:** (a) $\alpha_{\mathrm{eph}} = 0.00$ matched-seed baseline; (b) open-loop `q_replay` control (replaying frozen $\alpha_{\mathrm{eph}} = 1.00$ field time-series onto a fresh seed) and time-shuffled field negative control to separate closed-loop ephaptic feedback from additive field noise.
- **Uncertainty:** Paired-seed contrasts ($\alpha_{\mathrm{eph}} - 0.00$) reported as `mean_delta ± sem_paired` with nominal `95% t-CI` (`df = n - 1`).
- **Stopping & Conditional Gate to E2–E4:**
  - If all five observable dimensions show negligible paired shift across $\alpha_{\mathrm{eph}} \in [0, 1.00]$ (e.g., $|\Delta\mathrm{SSIM}| < 0.02$, $|\Delta\mathrm{PR}_\gamma|/\mathrm{PR}_\gamma < 5\%$, $|\Delta\lambda_{\mathrm{FTLE}}| < 1\text{ s}^{-1}$, $|\Delta\bar{\chi}|/\bar{\chi} < 5\%$, $|\Delta r| / r < 2\%$) **and** E0 confirms $g_{\mathrm{eph,phys}}$ is not geometrically underestimated, **STOP at E1** and record a verified physiological null without running E2–E4.
  - Proceed to **E2** (controlled perturbation), **E3** (independent constrained reoptimization across $\alpha_{\mathrm{eph}}$), and **E4** (task-defined functional evaluation) **only** if E0–E1 establishes a reproducible, control-surviving functional effect or a calibrated geometric underestimation requiring macro-sheet $g_{\mathrm{eph,phys}}$.
