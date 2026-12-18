# SPEC_SCZ_M1_M4_DISCRIMINATION — Mechanistic Discrimination of Four Schizophrenia Interneuron-Dysfunction Hypotheses

**Status:** CLOSED (`DISCRIMINATED_4WAY`, `n = 3`, `origin/dev @ da4c5c6`; sealed pre-execution `f13ba23`)  
**Programme:** `SCZ` / `LANSA-SCZ` (unblocked mechanistic circuit discrimination; independent of data-blocked `data/external/mulvey2025/media-2.xlsx` and held `SCZ-P3`)  
**Execution Authority:** `jaxfne==0.5.17` (`/home/hamm/.venvs/jomission0517gpu`, `envbind.PROBE` digest `c0a211045f9587e5f55e6c69542c14a976d650482286310f01ddde72547e508f`), 5,000-neuron LANSA column, finite LSA `O1_LSA_excl0.030`, `JAX_DEFAULT_MATMUL_PRECISION=highest`.  
**Scope & Firewall:** Strictly separate from frozen LANSA manuscripts (`paper/jomission_lansa_v4_herrera/`, `paper/jomission_lansa_v5/`), `manifests/sealed_artifacts.json`, `Fixation-GLO`, `Fixation-OGLO`, `AGSDR`, and `seed 2026`. Zero fitting to empirical schizophrenia outcomes; zero imposed 30–90 Hz oscillatory input.

---

## 1. Scientific Question & OCMA Analytical Derivation (`(+1,-1)` + `(+1,+1)` EMS)

`SCZ-H3` established (`SPEC_LANSA_SCZ_P0_P3.md` §5.2–§5.3) that homeostatically rate-matched `-50%` superficial PV synaptic output (`S_PV -> {S_E, S_PV}`) degrades spatial laminar gamma organization (`r_gm40`: `+0.308 -> -0.011`, `ssim_100`: `0.323 -> 0.180`) via inhibitory current-source redistribution, whereas rate-matched `-50%` superficial SST output does not.

However, schizophrenia neuropathology and circuit theory propose **four distinct mechanistic loci** of superficial inhibitory dysfunction (Lewis et al. 2012; Gonzalez-Burgos & Lewis 2012; Lisman et al. 2008; Dienel & Lewis 2019; Mulvey et al. 2025). Under the exact extracellular power decomposition $P_\phi(z,\omega) = P_{\mathrm{self}} + P_{\mathrm{cross}}$ and perisomatic PV current scaling:

$$P_{\mathrm{PV}}(z,\omega) \propto g_{\mathrm{PV}\to E}^2 \Bigl[ N_{\mathrm{PV}}\,\nu_{\mathrm{PV}}(\omega) + N_{\mathrm{PV}}(N_{\mathrm{PV}}-1)\,c_{\mathrm{PV}}(\omega) \Bigr],$$

the four mechanisms generate **non-degenerate, falsifiable signatures** at matched population firing rates:

| Arm | Mechanistic Hypothesis | Exact Circuit Perturbation (on `S` layer) | Analytical Prediction (`(+1,-1)` / `(+1,+1)`) |
|---|---|---|---|
| `M0_Healthy` | Reference healthy column | None (exact `SCZ-H0/H1` StimDC + Spont baseline on `jaxfne 0.5.17`) | High `PV` current power, destructive `cross_component < 0`, positive `r_gm40` & `S_epv_gamma_coh`. |
| `M1_PV_Output_Loss` | `GAD67` / PV synaptic output deficit | `g(S_PV -> {S_E, S_PV}) * 0.5` (homeostatically rate-matched) | `P_PV` drops $\sim 0.25\times$ (`-75%`); `cross_component` collapses/flips; `r_gm40` and `ssim_100` degrade sharply. |
| `M2_NMDAR_on_PV` | NMDAR hypofunction on PV interneurons | `g({S_E, M_E, D_E} -> S_PV) * 0.5` (homeostatically rate-matched) | `g(S_PV -> S_E)` is intact, so `P_PV,self` is preserved at matched $\nu_{\mathrm{PV}}$, **while** `E->PV->E` loop gain is halved: predicts selective drop in `S_epv_gamma_coh` with **smaller** `r_gm40` / `P_PV` loss than `M1`. |
| `M3_PV_Density_Loss` | Structural PV cell loss with compensated mean conductance | Silence 50% of `S_PV` neurons (`N_PV -> 0.5 N_PV`) + `g(S_PV -> {S_E, S_PV}) * 2.0` (mean inhibitory current invariant, rate-matched) | Mean current $N_{\mathrm{PV}} g$ and coherent power $(N_{\mathrm{PV}} g)^2 c_{\mathrm{PV}}$ are invariant, while shot-noise self-power $N_{\mathrm{PV}} g^2 \nu_{\mathrm{PV}}$ **doubles** ($2\times$): predicts **preserved/elevated `P_PV`** and **higher `r_gm40` than `M1`**, directly separating structural cell loss from synaptic efficacy loss. |
| `M4_SST_Disinhibition` | Superficial SST dendritic-targeting deficit | `g(S_SST -> S_E) * 0.5` (homeostatically rate-matched) | Distal dendritic `SST` current drops while perisomatic `PV` is intact: predicts preserved `r_gm40` and `S_epv_gamma_coh` relative to `M1`. |

---

## 2. Frozen Experimental Protocol

- **Seeds:** Paired seeds `[1001, 1002, 1003]` (`n = 3`, `df = 2`, $t_{0.975,2} = 4.30265$).
- **Simulation:** `DURATION_MS = 5000.0`, `DISCARD_MS = 1000`, `DT_MS = 0.2`, both **Spontaneous** (`H0`) and **Tonic Visual Drive (`StimDC`)** (`H1_DC_Step`, zero gamma-band input power).
- **Rate Matching:** Frozen 6-iteration homeostatic external-rate calibration (`calibrate_rate_matched_drive`) targeting `M0_Healthy` spontaneous rates per seed, with residual rate mismatches explicitly logged for all 12 populations.
- **Primary Observables (both Spontaneous & StimDC):**
  1. Spatial-spectral laminar gamma organization: `r_gm40`, `ssim_100`, `sup_deep_gamma_ratio`.
  2. Collective coordination: `S_epv_gamma_coh`, `sup_f_cross_gamma`.
  3. Exact synaptic current attribution: `sup_gamma_components` (`PV`, `SST_VIP`, `AMPA_local`, `AMPA_S2D`, `cross_component`).
  4. Aperiodic $1/f^\chi$ spectral slope (`chi_12_140`) and narrowband gamma peak (`sup_gamma_peak_db`).
- **Pre-Specified Primary Contrasts (paired across seeds, 95% $t$-CI, Cohen's $d_z$):**
  - `C1 (M1 - M0)`: Replicate `PV` output-loss spatial degradation on `jaxfne 0.5.17`.
  - `C2 (M2 - M1)`: Test whether `NMDAR-on-PV` hypofunction dissociates `S_epv_gamma_coh` from `P_PV` / `r_gm40` relative to `PV` output loss.
  - `C3 (M3 - M1)`: Test whether compensated structural `PV` cell loss (`N/2, 2g`) preserves `r_gm40` and `P_PV` relative to synaptic efficacy loss (`N, g/2`).
  - `C4 (M1 - M4)`: Direct paired `PV` output loss vs. `SST` dendritic disinhibition on `jaxfne 0.5.17`.

---

## 3. Pre-Specified Decision & Qualification Rules

- **No equivalence from nonsignificance:** With `n = 3` (`df = 2`), any CI spanning zero is reported as *no detected difference*, never equivalence.
- **Residual rate-mismatch guard:** Any population with `|Δν / ν_M0| > 10%` in StimDC or Spontaneous is flagged explicitly in the receipt and qualification block.
- **Verdict labels (computed deterministically by script):**
  - `DISCRIMINATED_4WAY`: `C1` (`r_gm40 < 0` CI excludes 0) AND (`C2` or `C3` separates `M2`/`M3` from `M1` with CI excluding 0 on `r_gm40` or `P_PV`).
  - `PARTIAL_DISCRIMINATION`: `C1` holds, but `C2`/`C3` CIs span zero.
  - `NULL_OR_INCONCLUSIVE`: `C1` CI spans zero.

---

## 4. Outputs & Verification
- Script: `scripts/run_scz_m1_m4_discrimination.py`
- Tests: `tests/test_scz_m1_m4_discrimination.py`
- Receipt: `results/lansa_scz/scz_m1_m4_discrimination_v1.json`
- Figure: `results/lansa_scz/fig_scz_m1_m4_discrimination.png`

---

## 5. Observed 3-Seed Results (`DISCRIMINATED_4WAY`, `jaxfne==0.5.17`)

- **Receipt:** `results/lansa_scz/scz_m1_m4_discrimination_v1.json` (`fig_scz_m1_m4_discrimination.png`, `jaxfne==0.5.17`, `envbind` digest `c0a211045f95`, GPU RTX A4000, `runtime_s = 1655.58 s`, `seeds = [1001, 1002, 1003]`, `kirchhoff_err = 1.18e-16`, zero gamma-band input power).
- **Verdict:** **`DISCRIMINATED_4WAY`** (all four pre-specified paired contrasts `C1–C4` on `StimDC r_gm40` exclude zero with $|d_z| = 2.77\text{–}53.28$).

### 5.1 StimDC 3-Seed Arm Summary (`mean ± SEM`)

| Arm | `r_gm40` | `ssim_100` | `S_epv_gamma_coh` | `comp_PV` | `comp_cross` | `chi_12_140` |
|---|---:|---:|---:|---:|---:|---:|
| `M0_Healthy` | `+0.520 ± 0.075` | `0.381 ± 0.024` | `0.247 ± 0.006` | `5.93e7 ± 5.40e6` | `-2.84e7 ± 2.55e6` | `1.199 ± 0.034` |
| `M1_PV_Output_Loss` | `+0.089 ± 0.080` | `0.235 ± 0.031` | `0.177 ± 0.012` | `1.84e7 ± 1.81e6` | `-1.58e7 ± 1.63e6` | `1.325 ± 0.016` |
| `M2_NMDAR_on_PV` | `+0.422 ± 0.017` | `0.360 ± 0.017` | `0.152 ± 0.011` | `3.41e7 ± 3.39e6` | `-2.00e7 ± 8.68e5` | `1.269 ± 0.052` |
| `M3_PV_Density_Loss` | `+0.589 ± 0.043` | `0.393 ± 0.013` | `0.165 ± 0.010` | `6.41e7 ± 7.10e6` | `-2.21e7 ± 1.87e6` | `1.061 ± 0.047` |
| `M4_SST_Disinhibition` | `+0.511 ± 0.091` | `0.364 ± 0.024` | `0.216 ± 0.010` | `6.16e7 ± 5.25e6` | `-3.27e7 ± 2.88e6` | `1.013 ± 0.037` |

### 5.2 Pre-Specified Paired Contrasts (`StimDC`, `n = 3`, `df = 2`, 95% $t$-CI)

| Contrast | `r_gm40` (95% CI, $d_z$) | `ssim_100` (95% CI, $d_z$) | `comp_PV` (95% CI, $d_z$) | `S_epv_gamma_coh` (95% CI, $d_z$) | `chi_12_140` (95% CI, $d_z$) |
|---|---|---|---|---|---|
| `C1 (M1 - M0)` | **`-0.4315 [-0.4516, -0.4113]`** ($-53.28$) | **`-0.1464 [-0.1916, -0.1011]`** ($-8.04$) | **`-4.09e7 [-7.13e7, -1.06e7]`** ($-3.35$) | **`-0.0699 [-0.1211, -0.0186]`** ($-3.38$) | `+0.126 [-0.089, +0.340]` ($+1.46$) |
| `C2 (M2 - M1)` | **`+0.3332 [+0.0345, +0.6319]`** ($+2.77$) | **`+0.1253 [+0.0266, +0.2240]`** ($+3.15$) | `+1.57e7 [-3.11e6, +3.46e7]` ($+2.07$) | `-0.0245 [-0.1118, +0.0627]` ($-0.70$) | `-0.056 [-0.323, +0.212]` ($-0.52$) |
| `C3 (M3 - M1)` | **`+0.5000 [+0.3372, +0.6628]`** ($+7.63$) | `+0.1576 [-0.0177, +0.3329]` ($+2.23$) | **`+4.57e7 [+9.09e6, +8.24e7]`** ($+3.10$) | `-0.0112 [-0.0803, +0.0579]` ($-0.40$) | **`-0.264 [-0.507, -0.020]`** ($-2.69$) |
| `C4 (M1 - M4)` | **`-0.4226 [-0.5723, -0.2728]`** ($-7.01$) | **`-0.1287 [-0.2267, -0.0307]`** ($-3.26$) | **`-4.32e7 [-7.19e7, -1.45e7]`** ($-3.74$) | `-0.0396 [-0.1025, +0.0234]` ($-1.56$) | **`+0.312 [+0.119, +0.504]`** ($+4.02$) |

### 5.3 Mechanistic Interpretation & Qualifications

1. **Direct falsification of naive cell-loss / efficacy equivalence (`C3`):** Compensated 50% structural PV cell loss (`M3`: $N/2, 2g$, matched alive `S_PV` rate `16.0–16.3 Hz` vs `M0`'s `15.5–16.0 Hz`) preserves/elevates perisomatic `PV` current power (`6.41e7` vs `5.93e7`) and spatial gamma organization (`r_gm40 = +0.589` vs `M1`'s `+0.089`, $\Delta = +0.5000$ $[+0.3372, +0.6628]$, $d_z = +7.63$), while lowering `S_epv_gamma_coh` (`0.165`) and flattening the aperiodic slope (`chi_12_140 = 1.061` vs `1.325`).
2. **Dissociation of `E–PV` coherence from laminar gamma architecture (`C2`):** NMDAR hypofunction on PV (`M2`) reduces `S_epv_gamma_coh` (`0.152`) at least as strongly as `M1` (`0.177`), yet retains substantially higher `r_gm40` (`+0.422` vs `+0.089`, $\Delta = +0.3332$ $[+0.0345, +0.6319]$, $d_z = +2.77$) and `ssim_100` (`+0.1253 [+0.0266, +0.2240]`).
3. **Qualifications:** Exploratory `n = 3` (`df = 2`) circuit-level discrimination; CIs spanning zero (e.g., `C2`/`C3` on `S_epv_gamma_coh`, `C1` on `chi_12_140`) denote *no detected difference*, not equivalence. Rate matching held within `±7.5%` on `S_E` and `S_PV` across all 5 arms (`M2` `S_PV` `14.74–14.82 Hz` vs `M0` `15.53–15.97 Hz`, `-6.2%`). Empirical schizophrenia parameterization (`SCZ-P0`–`SCZ-P3`) remains held pending human-downloaded `data/external/mulvey2025/media-2.xlsx`.
