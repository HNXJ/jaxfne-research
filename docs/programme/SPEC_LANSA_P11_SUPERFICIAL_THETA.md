# SPEC_LANSA_P11_SUPERFICIAL_THETA — Endogenous Superficial Theta Emergence

**Programme:** LANSA (`jaxfne-research`)  
**Status:** `EXECUTED — BOUNDED NEGATIVE (FAILURE TO REPRODUCE)` (3-seed GPU, `JaxFNE v0.5.8`, `O1_LSA_excl0.030`; see §5)  
**Outputs (to be generated):**
- `results/lansa_divergence/lansa_p11_superficial_theta_v1.json`
- `results/lansa_divergence/fig_lansa_p11_superficial_theta.png`

---

## 1. Scientific Problem & Empirical Reference (`PROTO`)

In the empirical macaque laminar LFP atlas (`docs/laminar_motif/data/lansa_lfp_Y.json`, 21 depth bins `-0.60..+0.40 mm` relative to L4 across 11 areas), superficial theta (`4–8 Hz`) sits above alpha/beta (`10–30 Hz`) even where both sit below gamma (`40–100 Hz`):
- **Across 11 cortical areas:** **11/11 areas** have $z_{\mathrm{peak},\theta} < z_{\mathrm{peak},\alpha\beta}$ (6/11 peak supragranularly at $z < 0$: V3 `-0.25`, MST `-0.05`, TEO `-0.25`, PMD `-0.10`, 7A `-0.30`, PFC `-0.05`; 8A at `0.00`).
- **11-area mean `PROTO`:** $z_{\mathrm{peak},\theta} = 0.00\text{ mm}$ vs.\ $z_{\mathrm{peak},\alpha\beta} = +0.30\text{ mm}$ and $z_{\mathrm{peak},\gamma} = -0.20\text{ mm}$.
- **Channel-matched S/D ratios** ($S$: $z \in [-0.55, -0.15]\text{ mm}$, $D$: $z > +0.25\text{ mm}$):
  $$\frac{S}{D}_\theta = 0.9381, \qquad \frac{S}{D}_{\alpha\beta} = 0.7422, \qquad \frac{S}{D}_\gamma = 1.2472,$$
  giving a non-monotonicity index
  $$\Delta_{\theta-\alpha\beta} \equiv \log_{10}\!\left(\frac{S}{D}_\theta\right) - \log_{10}\!\left(\frac{S}{D}_{\alpha\beta}\right) = +0.1017.$$
- **Isolated column baseline gap (`lansa_p8_scientific_closure_v1.json`, $R=0.80\text{ mm}$, $N=5{,}000$):** `Baseline__O1_LSA_excl0.030` yields $S/D_\theta = 0.4785 < S/D_{\alpha\beta} = 0.5567 < S/D_\gamma = 0.7909$ ($\Delta_{\theta-\alpha\beta} = -0.0658$), peaking deeper in theta ($z_{\mathrm{peak},\theta} = +0.20\text{ mm}$) than alpha/beta ($z_{\mathrm{peak},\alpha\beta} = 0.00\text{ mm}$).

---

## 2. Three Hypotheses Tested & Controlled Arms (11 Arms × 3 Seeds `[1001, 1002, 1003]`)

We progressively extend spatial scale, layer-specific horizontal connectivity, and slow synaptic/cellular dynamics on the frozen LANSA substrate to distinguish:
1. **Spatial extent alone (`T1a`, `T1b`, `T2a`):** Conduction phase lag $\Delta\phi = 2\pi f d / v$ lets lower frequencies stay correlated across larger radii, but isotropic expansion without superficial bias does not by itself selectively boost superficial theta over deep layers.
2. **Layer-specific superficial horizontal connectivity (`T2b`, `T2c`):** Broad horizontal L2/3 lateral spread ($\sigma_{\mathrm{horiz}} = 1.60\text{ or }3.20\text{ mm}$, $f_{\mathrm{horiz}}=0.30$) at matched total in-degree to `T2a` increases supragranular spatial integration and coherent cross-cell theta summation without altering deep connectivity.
3. **Slow cellular/synaptic timescales (`T3a`, `T3b`, `T3c`) & joint interaction (`T4`, `T5`):** Charge-matched slow NMDA ($\tau_{\mathrm{NMDA}} = 80\text{ ms}$) vs.\ superficial AdEx spike-frequency adaptation ($\tau_w = 150\text{ ms}$, $b = 100\text{ pA}$) combined with horizontal extent (`T4` at $R=3.20\text{ mm}, N=5{,}000$; `T5` at constant areal density $R=1.60\text{ mm}, N=20{,}000$).

| Arm ID | $N$ | $R_{\mathrm{sheet}}$ (mm) | Horizontal Spread | Conduction $v_{\mathrm{horiz}}$ | Slow Timescale (Charge-Matched) |
| --- | --- | --- | --- | --- | --- |
| `T0_Baseline_R0.8_N5k` | 5,000 | 0.80 | None (`sigma_xy=0.20`) | Local (`0.15 m/s`) | None |
| `T1a_ConstDens_R1.13_N10k` | 10,000 | 1.1314 | Local (`sigma_xy=0.20`, const density) | Local | None |
| `T1b_ConstDens_R1.60_N20k` | 20,000 | 1.60 | Local (`sigma_xy=0.20`, const density) | Local | None |
| `T2a_UniformHoriz_R3.2_N5k` | 5,000 | 3.20 | Uniform 30% (`sigma_h=1.60`, $k$-matched) | 0.30 m/s | None |
| `T2b_SupHoriz_R3.2_N5k` | 5,000 | 3.20 | Superficial 30% (`sigma_h=1.60`, $k$-matched) | 0.30 m/s | None |
| `T2c_SupHoriz_R6.4_N5k` | 5,000 | 6.40 | Superficial 30% (`sigma_h=3.20`, $k$-matched) | 0.50 m/s | None |
| `T3a_SlowNMDA_Uniform_R0.8` | 5,000 | 0.80 | None | Local | 50% `E->*` NMDA ($\tau=80\text{ ms}$) uniform |
| `T3b_SlowNMDA_SupEnriched_R0.8` | 5,000 | 0.80 | None | Local | 65% `*->S` / 15% `*->M,D` NMDA ($\tau=80\text{ ms}$, `rec 0->7`) |
| `T3c_Adapt150ms_Sup_R0.8` | 5,000 | 0.80 | None | Local | `S_E` $\tau_w=150\text{ ms}$, $b=100\text{ pA}$ |
| `T4_Joint_SupHoriz_R3.2_SlowNMDA` | 5,000 | 3.20 | Superficial 30% (`sigma_h=1.60`) | 0.30 m/s | 65% `*->S` / 15% `*->M,D` NMDA ($\tau=80\text{ ms}$, `rec 0->7`) |
| `T5_ConstDens_SupHoriz_R1.60_N20k` | 20,000 | 1.60 | Superficial 30% (`sigma_h=0.80`, const dens.) | 0.30 m/s | 65% `*->S` / 15% `*->M,D` NMDA ($\tau=80\text{ ms}$, `rec 0->7`) |

Each arm independently calibrates stationary Poisson external drive via `calibrate_rate_matched_drive(sp, n_iters=6)` targeting `INDEPENDENT_RATE_TARGETS_HZ` (zero spectral loss) and simulates `DURATION_MS = 5000.0`, `DISCARD_MS = 1000`, `DT_MS = 0.2`, projected through exact Kirchhoff finite LSA `O1_LSA_excl0.030`.

---

## 3. Primary Observables, Decompositions & Paired Contrasts

- **Spectral & laminar similarity:** `ssim_100`, `r_th` (`4–8 Hz`), `r_ab` (`10–30 Hz`), `r_gm40` (`40–100 Hz`), peak depths (`z_pk_th_mm`, `z_pk_ab_mm`, `z_pk_gm_mm`, `z_pk_th_minus_ab_mm`), and non-monotonicity index $\Delta_{\theta-\alpha\beta} = \log_{10}(S/D_\theta) - \log_{10}(S/D_{\alpha\beta})$.
- **Theta peak & aperiodic slope:** Fit $1/f^\chi$ on `[12..140 Hz]` anchor to measure superficial `[4–8 Hz]` residual bump (`sup_theta_peak_db`, `sup_theta_peak_hz`) distinguishing broadband tilt from a theta bump.
- **Self vs.\ cross & circular-shift control:** `sup_theta_self`, `sup_theta_cross`, `sup_f_cross_theta` vs.\ per-neuron circularly shifted null (`circ_sup_f_cross_theta`, `circ_th_sup_deep_ratio`).
- **Synaptic current components (`sup_theta_components`):** Exact additive budget `AMPA_NMDA_local + AMPA_S2D + PV + SST_VIP + cross_component == sup_theta_raw`.
- **Radial-shell LFP decomposition ($R > 0.80\text{ mm}$):** Split $\phi_{\mathrm{tot}} = \phi_{\mathrm{core}}(r < 0.80\text{ mm}) + \phi_{\mathrm{annulus}}(r \ge 0.80\text{ mm})$ to measure distant coherent volume-conduction fraction (`sup_theta_frac_core`, `sup_theta_frac_annulus`, `sup_theta_frac_core_annulus_cross`).
- **Distance-resolved spike coherence $C(d,f)$ & phase lag $\Delta\phi(d,f)$:** Between central patch ($r < 0.40\text{ mm}$) and concentric rings (`0.4–0.8`, `0.8–1.6`, `1.6–3.2`, `3.2–6.4 mm`) in `S_E` and `D_E` at theta (`4–8 Hz`), alpha/beta (`10–30 Hz`), and gamma (`40–90 Hz`), compared directly against $\Delta\phi = 2\pi f d / v$.
- **Paired 3-seed 95% $t$-CIs (`df=2`):** Every arm vs.\ `T0_Baseline_R0.8_N5k`, plus matched-geometry/density contrasts `T2b_vs_T2a`, `T3b_vs_T3a`, and `T5_vs_T1b`.

---

## 4. Strict Guards

1. **Zero oscillatory theta drive:** `I_stim_1ms_pA = 0` everywhere; stationary external Poisson rate only.
2. **Zero empirical optimization:** No gradient or hyperparameter tuning against `PROTO`, `r_th`, `r_ab`, `r_gm40`, or `ssim_100`.
3. **Preserve negative/null results:** If spatial expansion or slow NMDA shifts `S/D_theta` upward without recovering `r_th` or without outperforming aperiodic $1/f$ tilt or `T2a` uniform control, report the exact null/partial outcome verbatim.
4. **Holds untouched:** Frozen LANSA v4/v5 manuscripts, `manifests/sealed_artifacts.json`, Fixation-GLO/OGLO, AGSDR, and `seed 2026`.

---

## 5. Results (3-Seed GPU Execution)
**Execution provenance (`OBSERVED`):** Full 3-seed GPU sweep (`seeds = [1001, 1002, 1003]`, `jax_backend = gpu`, `jaxfne_version = 0.5.8`, `runtime_s = 3648.01 s`, `kirchhoff_err = 1.67e-16`, `external_theta_drive = false`) recorded in `results/lansa_divergence/lansa_p11_superficial_theta_v1.json` and `results/lansa_divergence/fig_lansa_p11_superficial_theta.png` (verified by `tests/test_lansa_p11_superficial_theta.py`).

**Empirical PROTO reference (channel-matched):** `th_S/D = 0.9181`, `ab_S/D = 0.7263`, `gm_S/D = 1.2222`, `Delta_(th-ab) = log10(S/D_th) - log10(S/D_ab) = +0.1018`.

| Arm | `Delta_(th-ab)` (mean ± SEM) | `th_S/D` | `ab_S/D` | `r_th` | `r_ab` | `r_gm40` | `SSIM_100` | `f_cross(th)` | `Annulus (r>=0.8)` |
|---|---|---|---|---|---|---|---|---|---|
| `T0_Baseline_R0.8_N5k` | `+0.0172 ± 0.0707` | `0.4128` | `0.3816` | `0.7963` | `0.9621` | `+0.1945` | `0.2862` | `0.9015` | `0.0000` |
| `T1a_ConstDens_R1.13_N10k` | `+0.0407 ± 0.0777` | `0.4458` | `0.4024` | `0.8793` | `0.9470` | `+0.2909` | `0.3166` | `0.9078` | `0.0062` |
| `T1b_ConstDens_R1.60_N20k` | `-0.0035 ± 0.0365` | `0.3936` | `0.3937` | `0.8244` | `0.9623` | `+0.1088` | `0.2639` | `0.9256` | `0.0091` |
| `T2a_UniformHoriz_R3.2_N5k` | `-0.3316 ± 0.0244` | `0.4029` | `0.8665` | `0.6278` | `0.8283` | `-0.2541` | `0.1589` | `0.4917` | `0.0221` |
| `T2b_SupHoriz_R3.2_N5k` | `-0.2843 ± 0.0124` | `0.4761` | `0.9160` | `0.6596` | `0.7927` | `-0.1965` | `0.1882` | `0.5011` | `0.0191` |
| `T2c_SupHoriz_R6.4_N5k` | `-0.3338 ± 0.0506` | `0.7587` | `1.6131` | `0.4523` | `0.0656` | `+0.0679` | `0.1498` | `0.4459` | `0.0169` |
| `T3a_SlowNMDA_Uniform_R0.8` | `-0.0552 ± 0.0513` | `0.3454` | `0.3877` | `0.7617` | `0.9658` | `+0.2364` | `0.3123` | `0.8911` | `0.0000` |
| `T3b_SlowNMDA_SupEnriched_R0.8` | `-0.0421 ± 0.1267` | `0.4437` | `0.4710` | `0.8254` | `0.9473` | `+0.1894` | `0.3057` | `0.9142` | `0.0000` |
| `T3c_Adapt150ms_Sup_R0.8` | `-0.0342 ± 0.1134` | `0.3801` | `0.3972` | `0.8112` | `0.9554` | `+0.1553` | `0.2838` | `0.9064` | `0.0000` |
| `T4_Joint_SupHoriz_R3.2_SlowNMDA` | `-0.1902 ± 0.0586` | `0.4449` | `0.6838` | `0.5872` | `0.9094` | `-0.2766` | `0.1809` | `0.4386` | `0.0205` |
| `T5_ConstDens_SupHoriz_R1.60_N20k` | `-0.0224 ± 0.0420` | `0.4412` | `0.4623` | `0.8358` | `0.9581` | `+0.2165` | `0.3247` | `0.9302` | `0.0103` |

**Preregistered paired contrasts (3-seed mean ± paired SEM, 95% $t$-CI with `df = 2`):**
- `T2b vs T2a` (superficial vs uniform horizontal at `R = 3.2 mm, N = 5k`): `Delta_(th-ab) = +0.0473 ± 0.0363` (`[-0.1089, +0.2034]`), `r_th = +0.0318 ± 0.0269` (`[-0.0839, +0.1474]`), `SSIM_100 = +0.0292 ± 0.0284` (`[-0.0929, +0.1513]`).
- `T3b vs T3a` (superficial-enriched vs uniform slow NMDA at `R = 0.8 mm`): `Delta_(th-ab) = +0.0131 ± 0.1376` (`[-0.5790, +0.6053]`), `r_th = +0.0637 ± 0.0193` (`[-0.0195, +0.1469]`), `SSIM_100 = -0.0066 ± 0.0067` (`[-0.0354, +0.0223]`).
- `T5 vs T1b` (superficial horizontal + slow NMDA vs local constant-density at `R = 1.60 mm, N = 20k`): `Delta_(th-ab) = -0.0189 ± 0.0125` (`[-0.0729, +0.0350]`), `r_th = +0.0114 ± 0.0180` (`[-0.0662, +0.0890]`), `SSIM_100 = +0.0608 ± 0.0304` (`[-0.0702, +0.1917]`).

**Scientific verdict (`BOUNDED NEGATIVE — FAILURE TO REPRODUCE`):** Across all 11 tested local-column arms (`n = 3` seeds, zero external theta drive), none reproduces the empirical superficial theta-over-alpha/beta inversion (`PROTO Delta_(th-ab) = +0.1018`). All three preregistered paired contrasts have 95% CIs spanning zero, distant annulus contributions remain small (`<= 2.2%`), and diluted fixed-`N` expansion (`T2a–T2c`, `T4`) degrades both cross-cell coherence (`f_cross ~ 0.44–0.50`) and laminar motif similarity (`Delta_(th-ab) ~ -0.19 to -0.33`). With `n = 3` seeds and broad confidence intervals, this establishes **failure to reproduce** under the tested local-column parameterizations rather than general mechanism falsification; endogenous interareal recurrent dynamics remain an open hypothesis.

### 5.1 Existing-Output Mechanistic Decomposition (`DERIVED` from `lansa_p11_superficial_theta_v1.json`)

1. **Observation-operator cancellation ruled out; deep coherent amplification dominates:**
   - Under per-cell circular-shift control (`circ`, destroying cross-cell covariance while preserving single-cell spectra, morphology, and the LSA observation operator), `T0` already exhibits **superficial-dominant theta** (`circ_th_S/D = 1.3205`, `circ_ab_S/D = 1.074`, `circ_Delta_(th-ab) = +0.0897`, close to `PROTO +0.1018`). Across all 11 arms, `circ_th_S/D` remains `1.07–1.98` (always `> 1.0`).
   - Turning on live recurrent cross-cell covariance (`T0`) does **not** cancel superficial theta: `sup_theta_self = 7.97e6` amplifies `10.2×` to `sup_theta_raw = 8.14e7` (`f_cross = 0.9015`). However, deep theta amplifies `~32.7×` (`deep_theta_self ≈ 6.03e6 -> deep_theta_raw = 1.97e8`), outpacing superficial amplification by `3.20×` (vs. `2.82×` in alpha/beta), which flips `th_S/D` from `1.3205` down to `0.4128` (`Delta_(th-ab) = +0.0172`).
2. **Absence of endogenous narrowband theta peak & synaptic current attribution:**
   - Across all 11 arms, `sup_theta_peak_db` is negative (`-7.81 dB` in `T0`, range `-6.36` to `-8.87 dB`, peaking at the upper band edge `7.0–8.0 Hz`), confirming broadband aperiodic/low-frequency slope rather than an endogenous theta oscillation.
   - In `T0`, `sup_theta_raw = 8.14e7` decomposes into `SST_VIP = 3.73e7` (`45.8%`), `cross_component = 2.64e7` (`32.4%`), `PV = 1.58e7` (`19.4%`), `AMPA_NMDA_local = 1.92e6` (`2.4%`), and `AMPA_S2D = 4.29e4` (`0.05%`).
3. **Spatial coherence favors alpha/beta and deep theta over superficial theta:**
   - In `T2c` (`R = 6.4 mm`), `S_E` horizontal alpha/beta coherence stays strong (`0.335 -> 0.308` at `0.82 -> 4.54 mm`), while `S_E` theta coherence decays (`0.130 -> 0.056`) and remains **lower than `D_E` theta coherence** (`0.152 -> 0.156 -> 0.095`) at every distance. In constant-density `T5` (`N = 20k`), `D_E` theta coherence (`0.135 -> 0.052`) likewise exceeds `S_E` (`0.098 -> 0.037`).
   - Diluted fixed-`N` expansion (`T2b`, `T2c`) collapses `sup_theta_raw` by `24×–131×` (`8.14e7 -> 3.35e6 -> 6.21e5`) while raising `ab_S/D` (`0.382 -> 0.916 -> 1.613`) faster than `th_S/D` (`0.413 -> 0.476 -> 0.759`), driving `Delta_(th-ab)` more negative (`-0.284`, `-0.334`).
