# SPEC_SCZ_M1_M4_DISCRIMINATION — Mechanistic Discrimination of Four Schizophrenia Interneuron-Dysfunction Hypotheses

**Status:** SEALED PRE-EXECUTION SPECIFICATION (`dev`, `2026-12-17`)  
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

## 5. Observed 3-Seed Results (`PENDING EXECUTION`)
*(To be populated verbatim from `results/lansa_scz/scz_m1_m4_discrimination_v1.json` after GPU execution and independent referee audit.)*
