# SPEC_SCZ_M2B_DUAL_AMPA_NMDA — Dual-Component AMPA+NMDA Excitatory-to-PV Hypofunction Discrimination (Pre-Execution Specification)

**Status:** EXECUTED (`dev`, `2026-12-20`; receipt `results/lansa_scz/scz_m2b_dual_ampa_nmda_v1.json`, SHA-256 `1c0afff4f8502286d4f224a91baf3393bf3dd78a00424d7a8de8be949f2b067a`, `wall_clock_s = 2644.8`, `kirchhoff_err = 1.18e-16`, frozen verdict: `NULL_OR_INCONCLUSIVE`)  
**Programme:** `LANSA-SCZ` (Follow-up to `SCZ-M1–M4`, `SCZ-M3b`, and `SCZ-M3c`)  
**Execution Authority:** `jaxfne==0.5.17` (`gpu`, digest `c0a211045f95`), single 5,000-neuron macaque `V1` column, finite LSA `O1_LSA_excl0.030`, isolated per-seed via `/home/hamm/.cache/claude-tmp/gpu_queue_run.py` (`~/.claude/suite.lock` + `MemAvailable >= 60 GiB` + `12 GiB` cgroup).

---

## 1. Scientific Motivation & Scope Separation

In `SCZ-M1–M4`, arm `M2` reduced fast exponential AMPA conductance ($g_{E\to\mathrm{PV}}\times 0.5$, $\tau_{\mathrm{AMPA}}=2.0\text{ ms}$) because the baseline column contained no slow NMDA receptor channel. Consequently, `M2` tested *excitatory-drive-onto-PV reduction*, not kinetic or voltage-dependent NMDAR hypofunction (Gonzalez-Burgos & Lewis 2012).

**Strict Epistemic Separation:**
- **Mechanistic Identification (this specification):** Distinguishes slow, voltage-dependent NMDAR kinetics from fast AMPA kinetics and from nonspecific excitatory gain reduction at matched effective excitatory charge onto superficial PV interneurons.
- **External Biological / Clinical Validation (held separate):** Parameterizing cortical pathology from human postmortem meta-analysis (`SCZ-P0–P3`, Mulvey et al. 2025 `media-2.xlsx`) remains strictly held pending licensed human placement of `media-2.xlsx`; zero clinical values are estimated or assumed here.

---

## 2. Conductance Model, Charge Matching, and Six Rate-Matched Arms (`n = 5` paired seeds `[1001..1005]`)

Excitatory-to-PV (`{S_E, M_E, D_E} -> S_PV`) synaptic current is modeled explicitly with fast AMPA and slow voltage-dependent $\mathrm{Mg}^{2+}$-blocked NMDA components:

$$
I_{E\to\mathrm{PV}}(t) = \left[g_A\, s_A(t) + g_N\, s_N(t)\, B(V)\right](E_{\mathrm{exc}} - V),
$$

with $E_{\mathrm{exc}} = 0\text{ mV}$, exponential receptor kinetics $\tau_A = 2.0\text{ ms}$ (AMPA) and $\tau_N = 80.0\text{ ms}$ (NMDA), and Jahr–Stevens voltage-dependent magnesium block

$$
B(V) = \frac{1}{1 + \frac{[\mathrm{Mg}^{2+}]}{3.57}\exp(-0.062\,V)}, \qquad [\mathrm{Mg}^{2+}] = 1.0\text{ mM}.
$$

**Matched Effective Excitatory Charge (Reference Condition):**
At the defined subthreshold reference membrane potential $V_{\mathrm{ref}} = -60.0\text{ mV}$ ($B(V_{\mathrm{ref}}) = [1 + (1.0/3.57)\exp(3.72)]^{-1} \approx 0.07963$), the single-event effective integrated conductance is calibrated so that `N0a_AMPA_Only` and `N0b_Dual_AMPA_NMDA` deliver **identical total effective excitatory charge** $Q_{\mathrm{eff}}(V_{\mathrm{ref}}) = g_A \tau_A + g_N \tau_N B(V_{\mathrm{ref}}) = q_{E\to I}\tau_A = 6.0\text{ nS}\cdot\text{ms}$:
- `N0a_AMPA_Only` (100% AMPA): $g_A = 3.0\text{ nS}$, $g_N = 0.0\text{ nS}$ ($Q_{\mathrm{eff}} = 6.0\text{ nS}\cdot\text{ms}$).
- `N0b_Dual_AMPA_NMDA` (50% AMPA / 50% effective NMDA at $V_{\mathrm{ref}}$): $g_A = 1.50\text{ nS}$ ($Q_A = 3.0\text{ nS}\cdot\text{ms}$), $g_N = 3.0 / (80.0 \cdot B(V_{\mathrm{ref}})) \approx 0.47095\text{ nS}$ ($Q_{N,\mathrm{eff}}(V_{\mathrm{ref}}) = 3.0\text{ nS}\cdot\text{ms}$). *(Biophysical calibration note: because $B(-50\text{ mV}) \approx 0.138 > B(-60\text{ mV}) \approx 0.0796$ and adult fast-spiking PV interneurons often exhibit lower physiological NMDA/AMPA charge ratios $\sim 0.1\text{--}0.3$, execution will also include a physiological 75% AMPA / 25% effective NMDA sensitivity check.)*

| Arm (all rate-matched via `calibrate_rate_matched_drive`) | `E -> S_PV` AMPA | `E -> S_PV` NMDA | `S_PV` Output | Effective Charge at $V_{\mathrm{ref}}$ | Mechanistic Role |
|---|---:|---:|---:|---:|---|
| `N0a_AMPA_Only` | `2.0×` ($3.0\text{ nS}$) | `0.0×` | `1.0×` | `100%` | AMPA-only healthy baseline |
| `N0b_Dual_AMPA_NMDA` | `1.0×` ($1.5\text{ nS}$) | `1.0×` | `1.0×` | `100%` | Charge-matched AMPA+NMDA healthy baseline |
| `N1_NMDA_50pct` | `1.0×` | **`0.5×`** | `1.0×` | `75%` | Selective slow NMDAR-on-PV hypofunction |
| `N2_AMPA_50pct` | **`0.5×`** | `1.0×` | `1.0×` | `75%` | Charge-matched fast AMPA-on-PV perturbation |
| `N3_Nonspecific_Gain_75pct` | **`0.75×`** | **`0.75×`** | `1.0×` | `75%` | Nonspecific excitatory gain-reduction control |
| `N4_PV_Output_50pct` | `1.0×` | `1.0×` | **`0.5×`** | `100%` | Perisomatic PV output-loss benchmark |

---

## 3. Pre-Specified Contrasts, Observables & Falsification Rules (`df = 4`, 95% $t$-CI)

- **Required Controls & Contrasts (`StimDC`, paired across `n = 5` seeds):**
  - `C0 = N0b - N0a`: **AMPA+NMDA vs. AMPA-only** baseline effect at matched $Q_{\mathrm{eff}}(V_{\mathrm{ref}})$.
  - `C1 = N1 - N0b`: Selective NMDAR-on-PV hypofunction effect.
  - `C2 = N2 - N0b`: Charge-matched fast AMPA-on-PV reduction effect.
  - `C3 = N1 - N2`: **Receptor-specific kinetic discrimination** (NMDA vs. AMPA at matched `-25%` effective charge loss).
  - `C4 = N1 - N3`: **Receptor-specific vs. nonspecific excitatory gain reduction** (NMDA loss vs. uniform `0.75×` gain reduction at matched `-25%` effective charge loss).
  - `C5 = N1 - N4`: NMDAR-on-PV hypofunction vs. perisomatic PV output loss.
- **Required Observables (stored per seed and per arm):**
  1. Full 12-population realized firing rates (`Spont` and `StimDC`).
  2. Superficial E--PV gamma phase relationship ($\Delta\phi_{E\to\mathrm{PV}}(\gamma)$, $30\text{--}90\text{ Hz}$ cross-spectral phase lag) and magnitude-squared E--PV gamma coherence (`S_epv_gamma_coh`).
  3. Extracellular laminar spectral organization ($r_{\gamma 40}$, $\mathrm{SSIM}_{100}$, perisomatic PV current power `comp_PV`, and broadband aperiodic exponent $\chi_{12\text{--}140}$).
- **Verdict Rule:**
  - `NMDA_KINETIC_AND_VOLTAGE_SPECIFICITY`: Both `C3` (NMDA vs. AMPA) and `C4` (NMDA vs. nonspecific gain) 95% CIs exclude zero on `S_epv_gamma_coh`, $\Delta\phi_{E\to\mathrm{PV}}(\gamma)$, or $r_{\gamma 40}$.
  - `CHARGE_EQUIVALENT_EXCITATORY_DRIVE_LOSS`: `C1`, `C2`, and `N3 - N0b` exclude zero in the same direction while `C3` and `C4` span zero.
  - `NULL_OR_INCONCLUSIVE`: Otherwise (CI spanning zero is reported as inconclusive, never equivalence).
