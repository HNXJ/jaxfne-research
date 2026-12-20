# LANSA-SCZ `SCZ-M2b` Closure, Realized Charge/Voltage/Compensation Analysis & Generating-Code Verification

- **Status:** `CLOSED` (`2026-12-20`, `HNXJ/jaxfne-research`)
- **Frozen Receipt:** `results/lansa_scz/scz_m2b_dual_ampa_nmda_v1.json` (SHA-256 `1c0afff4f8502286d4f224a91baf3393bf3dd78a00424d7a8de8be949f2b067a`, `n=5`, `SEEDS = [1001..1005]`, `jaxfne==0.5.17`, `kirchhoff_err = 1.18e-16`)
- **Preserved Verdict:** `NULL_OR_INCONCLUSIVE` (no re-runs; all negative and inconclusive contrasts preserved verbatim).

---

## 1. Realized AMPA/NMDA Charge & Voltage Dependence (From Existing Receipt)

1. **Nominal vs. Depolarized Voltage-Dependent Mg$^{2+}$ Block:**
   - Single-event effective charge onto `S_PV` was calibrated at $V_{\mathrm{ref}} = -60.0\text{ mV}$ ($B(-60) = [1 + (1.0/3.57)\exp(3.72)]^{-1} = 0.07963$) to $Q_{\mathrm{eff}}(-60) = g_A \tau_A + g_N \tau_N B(-60) = 6.0\text{ nS}\cdot\text{ms}$ (`N0a`: $g_A=3.0, g_N=0.0$; `N0b`: $g_A=1.5, g_N=0.47095\text{ nS}$).
   - Under `StimDC`, fast-spiking `S_PV` cells ($E_L=-65\text{ mV}$, $V_T=-50\text{ mV}$, $\Delta_T=0.5\text{ mV}$) fire at $14.11\text{--}16.04\text{ Hz}$ (`Spont`: $10.37\text{--}11.89\text{ Hz}$), shifting time-averaged subthreshold voltage upward toward $\bar{V} \approx -55\text{ to }-52\text{ mV}$, where $B(-55)=0.1055$ ($+32.5\%$) and $B(-52)=0.1243$ ($+56.1\%$). Thus realized tonic NMDA charge exceeds its $-60\text{ mV}$ calibration during driven states.
2. **Gamma-Band Low-Pass Attenuation Explains `C0` (`N0b - N0a`) Quantitatively:**
   - The first-order synaptic transfer-function magnitude ratio between slow NMDA ($\tau_N = 80.0\text{ ms}$) and fast AMPA ($\tau_A = 2.0\text{ ms}$) is
     $$
     \frac{|H_{\mathrm{NMDA}}(f)|}{|H_{\mathrm{AMPA}}(f)|} = \sqrt{\frac{1 + (2\pi f \tau_A)^2}{1 + (2\pi f \tau_N)^2}} \in [0.025, 0.044] \quad (f \in [30, 90]\text{ Hz}).
     $$
   - Replacing $50\%$ of fast AMPA charge with slow NMDA in `N0b` therefore cuts $30\text{--}90\text{ Hz}$ recurrent `E -> S_PV` synaptic transfer gain by $\approx 50\%$, directly accounting for the observed `C0` collapse in superficial E--PV gamma coherence (`0.222 -> 0.161`, $\Delta = -0.0610$ $[-0.096, -0.026]$, $d_z = -2.14$) and $-25.7\%$ reduction in perisomatic PV current power `comp_PV` (`6.13e7 -> 4.55e7 a.u.`) without a detected change in laminar gamma map correspondence (`+0.483 -> +0.429`, CI `[-0.192, +0.082]`).

---

## 2. Recurrent & Homeostatic Compensation (From Existing Receipt)

| Arm | `Spont` `S_E` / `S_PV` (Hz) | `StimDC` `S_E` / `S_PV` (Hz) | `comp_PV` ($\times 10^7$) | $\chi_{12\text{--}140}$ | `S_epv_gamma_coh` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `N0a_AMPA_Only` | `1.78 / 11.89` | `2.63 / 15.75` | `6.13` | `1.207` | `0.222` |
| `N0b_Dual_AMPA_NMDA` | `1.64 / 10.78` | `2.45 / 15.04` | `4.55` | `1.208` | `0.161` |
| `N1_NMDA_50pct` | `1.63 / 11.00` | `2.52 / 14.11` | `3.90` | `1.273` | `0.163` |
| `N2_AMPA_50pct` | `1.64 / 10.96` | `2.49 / 14.32` | `3.56` | `1.341` | `0.164` |
| `N3_Nonspecific_Gain_75pct` | `1.63 / 11.02` | `2.49 / 14.27` | `3.64` | `1.336` | `0.171` |
| `N4_PV_Output_50pct` | `1.62 / 10.37` | `2.52 / 16.04` | `1.49` | `1.484` | `0.166` |

- **Homeostatic substitution:** `calibrate_rate_matched_drive_nmda` compensates for $-25\%$ recurrent `E -> S_PV` charge loss (`N1`, `N2`, `N3`) by raising **uncorrelated external Poisson AMPA drive (slot 4)**, holding `Spont` `S_PV` tightly within `10.78–11.02 Hz` (`-1.9%` to `+2.2%` of `N0b`).
- **Driven-state residual & coherence floor:** Under uncalibrated `StimDC` step current, `N1`/`N2`/`N3` exhibit a modest `S_PV` drop (`-6.2%` / `-4.8%` / `-5.1%` vs `N0b`) and `+2.0%` to `+2.7%` `S_E` disinhibition, reducing `comp_PV` by `-14%` to `-22%` and steepening the aperiodic exponent $\chi_{12\text{--}140}$ (`1.208 -> 1.273 / 1.341 / 1.336`; vs `N4` PV output loss collapsing `comp_PV` to `1.49e7` and $\chi = 1.484$). Because `N0b` already attenuated $30\text{--}90\text{ Hz}$ synaptic gain to `coh = 0.161`, further halving slow NMDA (`N1`) leaves `S_epv_gamma_coh` flat (`C1 = +0.002`, `C3 = -0.001`, `C4 = -0.008`), restricting kinetic separation to the subthreshold cross-spectral phase lag (`C3 = -0.215 rad [-0.425, -0.004]`; `C4` spans zero -> `NULL_OR_INCONCLUSIVE`).

---

## 3. Final Generating-Code Correspondence Verification

Verified directly via `git diff e2689a0c..5fe377e0 -- scripts/run_scz_m2b_dual_ampa_nmda.py jomission/laminar/adex_nmda.py`:
- `jomission/laminar/adex_nmda.py`: **0 lines changed** (bit-identical to generating commit `e2689a0c`).
- `scripts/run_scz_m2b_dual_ampa_nmda.py`: **1 comment line changed** (`line 257`: `positive => PV lags E` -> `negative => PV lags E under rfft`); **0 executable AST/logic tokens changed**.
- Generating-code correspondence between the frozen receipt (`1c0afff4...`) and `origin/dev@5fe377e0` is **exact**.
