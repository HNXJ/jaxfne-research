# Canonical Scientific Reference — Multiscale Propofol Programme (`SCI-PROPOFOL-MULTISCALE`)

**Programme ID:** `SCI-PROPOFOL-MULTISCALE`
**Repository / Engine:** `HNXJ/jaxfne-research` using read-only `HNXJ/jaxfne@dev@c9d1c144`
**Owner:** HN
**Epistemic Boundary:** Exploratory computational neuroscience modeling only. No clinical dosing recommendations, human safety claims, or monkey-to-human translation are made anywhere in this programme.

---

## 1. Exact Component Equations, Units, and Source Reconciliation

### 1.1 Pharmacokinetics (PK): 3-Compartment + Effect-Site (Schnider 1998; Liang 2015 Eqs. 1–3)
State vector $y = [C_1, C_2, C_3, C_e]^\top$ in $\mu\mathrm{g/mL}$ ($= \mathrm{mg/L}$), infusion rate $u(t)$ in $\mathrm{mg/s}$, compartment volumes $V_1, V_2, V_3$ in $\mathrm{L}$, clearances $Cl_1, Cl_2, Cl_3$ in $\mathrm{L/min}$ divided by $60$ to convert to $\mathrm{L/s}$:
$$\dot{C}_1 = -(k_{10}+k_{12}+k_{13})C_1 + k_{21}\frac{V_2}{V_1}C_2 + k_{31}\frac{V_3}{V_1}C_3 + \frac{u(t)}{V_1},$$
$$\dot{C}_2 = k_{12}\frac{V_1}{V_2}C_1 - k_{21}C_2, \qquad \dot{C}_3 = k_{13}\frac{V_1}{V_3}C_1 - k_{31}C_3, \qquad \dot{C}_e = k_{e0}(C_1 - C_e),$$
with $k_{10} = Cl_1/V_1$, $k_{12} = Cl_2/V_1$, $k_{13} = Cl_3/V_1$, $k_{21} = Cl_2/V_2$, $k_{31} = Cl_3/V_3$, and $k_{e0} = 0.456/60\ \mathrm{s}^{-1}$.

- **Exact Mass-Conservation Invariant:** Defining total drug mass $M(t) = V_1 C_1 + V_2 C_2 + V_3 C_3$ (mg), the inter-compartment terms cancel identically:
  $$\frac{dM}{dt} = u(t) - Cl_1 C_1(t).$$
- **Source Defect Flagged (Prototype Bug):** In the legacy exploratory prototype `jaxfne/artifacts/etudes/papers/propofol_macaque_multiscale/multiscale_propofol_api.py` (lines 104–111), the concentration matrix omits the volume-ratio factors $V_2/V_1$, $V_3/V_1$, $V_1/V_2$, $V_1/V_3$. Because $V_3/V_1 \approx 55.7$, omitting these factors severely violates mass conservation in concentration coordinates. `jomission/propofol_multiscale.py` implements the exact mass-conserving matrix (`make_macaque_pk_params_exact`) and retains a `legacy_buggy_matrix=True` switch solely to quantify the historical discrepancy in Stage 1.
- **Species / Allometry Assumption:** Eisen et al. (2024) and Xiong et al. (2024) do not publish macaque plasma propofol assays. Scaling human Schnider (1998) volumes by $W/70$ and elimination $k_{10}$ by $(70/W)^{0.25}$ is an explicit approximation, not a measured macaque PK model.

### 1.2 Pharmacodynamics (PD): Hill Occupancy (`jaxfne.multiscale.pkpd`)
$$o(C_e) = \frac{C_e^{n_H}}{EC_{50}^{n_H} + C_e^{n_H}} \in [0, 1],$$
- Thalamic $\mathrm{GABA_A}$ potentiation multiplier: $\mathrm{spm}(C_e) = 1 + \Delta\mathrm{spm}_{\max}\,o(C_e)$ (scales both $\bar{g}_{\mathrm{GABA_A}}$ and $\tau_{\mathrm{GABA_A}}$).
- Cortical $\mathrm{GABA_A}$ potentiation multiplier: $\lambda(C_e) = 1 + \Delta\lambda_{\max}\,o(C_e)$ (Liang 2015 uses linear peak-normalized $\lambda(t) = 1 + 0.49\,C_e(t)/\max_t C_e(t)$).

### 1.3 Thalamic Biophysical Circuit: Soplata et al. (2017) TC–RE Network
Single-compartment Hodgkin–Huxley-type thalamocortical (`TC`, $N_{\mathrm{TC}}$) and reticular (`RE`, $N_{\mathrm{RE}}$) neurons integrated at $\Delta t = 0.01\ \mathrm{ms}$ (mV, ms, $\mu\mathrm{A/cm}^2$, $\mathrm{mS/cm}^2$):
- **TC currents:** $I_{\mathrm{Na}}$ ($\bar{g}=90$, $E=50$), $I_{\mathrm{K}}$ ($\bar{g}=10$, $E=-100$), $I_{\mathrm{T}}$ ($\bar{g}=2$, Nernst $E_{\mathrm{Ca}}$ with $F=96485.3\ \mathrm{C/mol}$ in `L1_clean`), $I_{\mathrm{H}}$ (Destexhe 3-state swapped kinetic scheme, $E=-43$, $\bar{g}_H \approx 0.0032\ \mathrm{mS/cm}^2$), $I_{\mathrm{leak}}$ ($\bar{g}=0.01$, $E=-70$), $I_{\mathrm{KLeak}}$ ($\bar{g}=0.0172$, $E=-100$), RE→TC $I_{\mathrm{GABA_A}}$ ($\bar{g}=0.069\cdot\mathrm{spm}$, $E=-80$), RE→TC $I_{\mathrm{GABA_B}}$ ($\bar{g}=0.001$, $E=-95$).
- **RE currents:** $I_{\mathrm{Na}}$ ($\bar{g}=200$, $E=50$), $I_{\mathrm{K}}$ ($\bar{g}=20$, $E=-100$), $I_{\mathrm{T}}$ ($\bar{g}=3$, $E=120$), $I_{\mathrm{leak}}$ ($\bar{g}=0.05$, $E=-90$), TC→RE $I_{\mathrm{AMPA}}$ ($\bar{g}=0.08$, $E=0$ in `L1_clean`), RE→RE $I_{\mathrm{GABA_A}}$ ($\bar{g}=0.069\cdot\mathrm{spm}$, $E=-80$, no autapses in `L1_clean`).
- **Source Defects Flagged (Prototype vs Canonical `soplata2017_api.py`):**
  1. In `multiscale_propofol_api.py` line 223, `k3_p = k4_p * (o1_h / 0.001)` introduces a spurious quadratic $o_1^2$ dependence instead of the Destexhe/Soplata calcium-gated `p_term = (1 - p0_h) / 0.01`.
  2. In `multiscale_propofol_api.py` lines 247–250, RE T-current voltage half-activations use `(52, 27, 102, 80, 48, 407)` rather than canonical `(50, 25, 100, 78, 46, 405)`.
  `jomission/propofol_multiscale.py` reconciles both equations to canonical `soplata2017_api.py` `L1_clean`.

### 1.4 Cortical Neural Mass Model: Liang (2015) / Steyn-Ross & 4-Region Macaque NMM
1. **Liang (2015) Adiabatic 1st-Order SDE (S1 Eqs. 11–22):**
   Spatially homogeneous excitatory/inhibitory mean soma potentials $(h_e, h_i)$ in mV, time constant $\tau_e = \tau_i = 40\ \mathrm{ms}$, sigmoids $S_e(h_e) = S_{\max}/(1+e^{-0.28(h_e+60)})$, $S_i(h_i) = S_{\max}/(1+e^{-0.14(h_i+60)})$, white-noise increments scaled by $\alpha = 0.01$.
   - **Known Unresolved Negative Result:** Literal adiabatic 1st-order white-noise SDE yields flat permutation entropy (`0.932 / 0.933 / 0.934` across Conscious / Unconscious / Recovery) vs published `0.93 / 0.80 / 0.89`. Stage 1 dissects this across 5 mechanistic controls including **non-adiabatic 2nd-order alpha-function synaptic PSP kinetics** ($\tau_e = 1/\gamma_e$, $\tau_i = \lambda/\gamma_i$).
2. **4-Region Macaque Cortical NMM (`PFC, FEF, PPC, STG`):**
   Coupled $(h_{e,r}, h_{i,r})$ rate/potential equations with structural connectivity $W_{\mathrm{cort}}$, optional regional heterogeneity, $\mathrm{GABA_A}$ amplitude & decay prolongation via $\lambda(C_e)$, ascending thalamic drive $g_{\mathrm{TC}\to\mathrm{C}}$, and descending cortical feedback $g_{\mathrm{C}\to\mathrm{TC}}$ with integer axonal delay $\delta_{\mathrm{TC}}$.

---

## 2. Parameter Provenance & Admissible Ranges

| Parameter | Nominal | Admissible Range | Provenance |
|---|---:|---|---|
| `weight_kg` (NHP1 / NHP2) | 6.6 / 13.0 | 5.0–15.0 | Eisen et al. (2024) |
| `load / maint` (NHP1, mg/kg/min) | 0.58 / 0.32 | fixed protocol | Eisen et al. (2024) |
| `load / maint` (NHP2, mg/kg/min) | 0.285 / 0.075 | fixed protocol | Eisen et al. (2024) |
| `k_e0` (min$^{-1}$) | 0.456 | 0.15–1.0 | Schnider (1998) human proxy |
| `ec50_ug_ml` | 2.2 | 1.0–5.0 | Human/NHP effective range (uncertain) |
| `hill_n` | 2.2 | 1.0–4.5 | Propofol PD literature range |
| `spm_max_add` | 2.8 | 0.5–4.5 | Soplata (2017) `spm in [1, 5.5]` |
| `g_h_tc` (mS/cm$^2$) | 0.0032 | 0.0005–0.015 | Soplata (2017) Figs. 3–4 |
| `nmm_lambda_max_add` | 0.58 | 0.2–1.5 | Liang (2015) `0.49` + Eisen (2024) slowing |
| `tc_to_cort_gain` | 1.6 | 0.0–4.0 | Exploratory coupling |
| `cort_to_tc_gain` | 0.35 | 0.0–1.0 | Exploratory feedback |

---

## 3. Empirical Targets, Access Boundaries & Existing Discrepancies

- **Published Targets (Xiong 2024, Eisen 2024, Bastos 2021):**
  - Awake cortical firing rate: `6–8 Hz`; LOC firing rate: `~1.0 Hz`;
  - DeLASE unconscious/awake timescale ratio: `~2.0x` (destabilized across `PFC, FEF, PPC, STG`, $p < 0.001$); dose-instability $R^2$: `0.873` (`NHP1`), `0.853` (`NHP2`);
  - Spike–LFP modulation change (LOC vs awake): within-TPT alpha/beta `-65.6%`, gamma `-81.1%`; within-FEF alpha/beta `-28.6%`, gamma `-79.9%`;
  - LOC latency under Xiong (2024) protocol: `37–77 min` (no burst suppression);
  - Oddball gamma peak: `82 Hz` awake → `40 Hz` LOC (absent from non-oddball models).
- **Access Boundaries:** Public archives provide Eisen analysis/DeLASE code (Zenodo `11167883`/`11168145`) and Xiong `TFR_all.mat` (Figshare `26980630.v1`). Raw continuous LFP/spikes, plasma propofol assays, and per-session LOC/ROC timestamps are NOT public and require authorized collaborator transfer (`DATA_REQUEST_ANDRE_PROPOFOL_V1.md`).
- **Existing Unresolved Discrepancies:**
  1. Liang (2015) flat permutation entropy (`0.932/0.933/0.934` vs `0.93/0.80/0.89`).
  2. Prototype PK concentration-matrix missing volume ratios (`multiscale_propofol_api.py`).
  3. Prototype TC `k3_p` / `v_t_re` divergence vs `soplata2017_api.py`.
  4. Cortical awake/LOC rate gap (`3.98 -> 2.76 Hz` vs `6–8 -> 1.0 Hz`) and `VAR(1)` slowing gap (`1.14x` vs `2.0x`).
  5. Matched-DC control (`i_app_tc_base=0.309`) reproducing TC alpha shift in unidirectional `M4`.

---

## 4. Seven Competing Mechanistic Hypotheses (Stage 4 Matrix)
1. **H1 (`M_tc_gabaa`):** Thalamic $\mathrm{GABA_A}$ prolongation (`spm`) is necessary and sufficient for propofol alpha emergence.
2. **H2 (`M_tc_ih`):** Thalamic $I_H$ conductance tunes the alpha/slow-wave operating regime and interacts with `spm`.
3. **H3 (`M_cort_gabaa`):** Cortical $\mathrm{GABA_A}$ potentiation & decay prolongation (`lambda_cort`) drives firing suppression and DeLASE timescale slowing.
4. **H4 (`M_cort_drive`):** Mean cortical tonic drive shifts account for rate suppression independently of inhibitory time-constant prolongation.
5. **H5 (`M_dynamic_tc_fb`):** Closed-loop bidirectional TC–cortex dynamics produce effects not reproducible by matched-DC constant TC input.
6. **H6 (`M_reg_hetero`):** Regional excitability/connectivity heterogeneity (`PFC/FEF/PPC/STG`) accounts for differential alpha/beta vs gamma modulation.
7. **H7 (`M_pk_delay`):** PK redistribution and effect-site equilibration ($k_{e0}, k_{12}, k_{21}, k_{13}, k_{31}$) govern induction/recovery hysteresis and dose-rate dependence.
