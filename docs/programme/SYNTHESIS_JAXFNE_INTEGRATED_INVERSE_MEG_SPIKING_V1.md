# Synthesis: `jaxfne-integrated-inverse` (District 5 — MEG/EEG → Spiking & Macaque Transfer)

**Date:** 2026-12-23 · **Baseline:** `jaxfne-research@dev@d411a26c` · **Engine:** pinned `jaxfne==0.5.18`  
**Pre-Execution Spec:** [`SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V1.md`](SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V1.md)  
**Receipt:** [`results/integrated_city/integrated_inverse_meg_spiking_v1.json`](../../results/integrated_city/integrated_inverse_meg_spiking_v1.json) (`99.48 s`, `MACRO_PATCH_COLUMNS = 1.0e4`)  
**Disjoint Dev Seeds:** `INVERSE_MEG_DEV_8 = [8018..8025]` (`[8027..8034]` locked)  
**Firewalls:** `empirical_omission_data_accessed = false` · `empirical_human_or_macaque_data_accessed = false`

## 1. Fundamental Identifiability Bounds (Honest Discovery)

1. **Single-unit permutation nullity (`VERIFIED`):** Permuting neuron indices within cell classes yields **`max|ΔMEG| = 0.0 T`**, **`max|ΔEEG| = 0.0 V`** with `unit_spike_disagreement_frac = 0.0745` (`2p(1-p)` sparse expectation). Unnamed single-unit spike rasters are strictly unidentifiable from macroscopic `MEG/EEG` alone; non-invasive inference targets **population/laminar/cell-class dynamics**.
2. **Exact `jax.jacfwd` FIM / CRLB modal complementarity:**
   - Folded cortex (`Joint_MEG_EEG` beats both `MEG_only` and `EEG_only` in `log_det_fim` across all 3 domains):
     - `sensory`: `-53.274` (Joint) vs `-56.704` (MEG) / `-53.307` (EEG)
     - `motor`: `-53.672` (Joint) vs `-57.360` (MEG) / `-53.697` (EEG)
     - `cognitive`: `-53.522` (Joint) vs `-58.181` (MEG) / `-53.532` (EEG)
   - **Purely radial dipole:** `MEG_only` collapses to **`rank = 0`**, `cond = ∞`, `log_det = -82.893`, whereas `EEG_only` retains `rank = 1`, `log_det = -53.871`.
   - **Preserved rank-1/4 degeneracy:** Under single-patch evoked `MEG/EEG` features without perturbations or pharmacology, **effective FIM rank is `1/4`**: `i_ext_scale` is sharply identified (`CRLB SD = 0.0117–0.0143`), whereas `g_PV`, `g_SST`, and `g_NMDA` sit on the ridge prior floor (`CRLB SD = 31,622.78`). High laminar rate `R²` in Table 2 therefore reflects **circuit-constrained forward dynamics driven by inferred `i_ext_scale`**, NOT independent `MEG/EEG` identification of all three inhibitory/NMDA conductances. Breaking that degeneracy is the concrete experimental justification for coupling District 5 with District 1 pharmacology (`Propofol`/`Ketamine`/`ACh`/`DA`) and invasive macaque recordings.

## 2. Three-Domain Inversion & Human → Macaque Cross-Species Transfer (`10 dB` SNR)

| Domain | $\theta^*$ (`I_ext, g_PV, g_SST, g_NMDA`) | $\hat\theta_{\text{mean}}$ | Mean Rel Err | LM `R²` (`E / PV / SST`) | Linear MNE `R²` (`E / PV / SST`) | Macaque LFP `R²` (Scaled vs Naive) | Macaque CSD `R²` | Kirchhoff (nA) |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: |
| `sensory` | `(1.15, 1.25, 0.90, 0.85)` | `(1.391, 1.000, 1.000, 1.000)` | `17.44%` | **`0.987 / 0.997 / 0.982`** | `-0.292 / 0.000 / 0.000` | **`0.903`** vs `-3.233` | `0.000` | `0.0` |
| `motor` | `(1.05, 0.95, 1.35, 0.80)` | `(1.374, 1.000, 1.000, 1.000)` | `21.76%` | **`0.942 / 0.922 / 0.872`** | `-0.487 / 0.000 / 0.000` | **`0.823`** vs `-4.385` | `-2.515` | `0.0` |
| `cognitive` | `(0.95, 1.15, 0.85, 1.40)` | `(1.235, 1.000, 1.000, 1.000)` | `22.33%` | **`0.921 / 0.986 / 0.941`** | `-0.532 / 0.000 / 0.000` | **`0.824`** vs `-5.409` | `0.000` | `0.0` |

*Preserved negative:* Allometry-scaled transfer (`dz_mac = 1.8 mm` vs `dz_hum = 2.6 mm` + `macaque` `JDNA` fractions) dramatically rescues macaque invasive `LFP` (`+0.82..+0.90` vs naive `-3.23..-5.41`), but 9-bin `CSD` `R²` remains poor (`0.000 / -2.515 / 0.000`) because matching scalar `LFP` does not guarantee matching the spatial laminar sink–source profile.

## 3. Honest Failure-Mode Stress Tests (`sensory`)

- **SNR degradation (`20 → 0 dB`):** Monotonic parameter error growth: `20 dB = 13.68%` → `10 dB = 18.60%` → `3 dB = 24.80%` → `0 dB = 27.95%` (while circuit-constrained `r_PV` temporal `R²` remains `0.998 → 0.995` due to the known task waveform).
- **`2×` skull-conductivity misspecification (`0.66` vs true `0.33 S/m`):** Severe compensatory bias — inferred `i_ext_scale` inflates **`1.15 → 2.340`** (`38.07%` mean relative error), directly compensating for the halved predicted EEG amplitude.

## 4. Scientific Takeaway for Human → Macaque Experimental Validation

1. Non-invasive `MEG/EEG` + physics-constrained laminar priors outperform unconstrained linear MNE on task-evoked population/laminar trajectories across all 3 domains.
2. **Allometric cortical thickness & species cell-class scaling are non-optional** when transferring human-inferred parameters to macaque LFP.
3. **Individualized skull conductivity calibration** and **multi-condition perturbations** (e.g., pharmacology / sensory contrast / optogenetic PV–SST) are necessary to escape the rank-1/4 conductance degeneracy.
4. Earlier unit-scaling bug (`0.05 nA` single column yielding `1e-4 µV` EEG glued to prior `(1,1,1,1)`) was caught and fixed by introducing `MACRO_PATCH_COLUMNS = 1.0e4`.
