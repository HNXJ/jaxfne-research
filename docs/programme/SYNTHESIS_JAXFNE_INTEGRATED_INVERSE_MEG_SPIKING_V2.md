# Synthesis: `jaxfne-integrated-inverse` (District 5 v2 — Fixed JDNA Fractions, Pharmacology OED & Structural Mismatch)

**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@761ed1ab` · **Engine:** pinned `jaxfne==0.5.18`  
**Pre-Execution Spec:** [`SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md`](SPEC_JAXFNE_INTEGRATED_INVERSE_MEG_SPIKING_V2.md)  
**Receipt:** [`results/integrated_city/integrated_inverse_meg_spiking_v2.json`](../../results/integrated_city/integrated_inverse_meg_spiking_v2.json) (`444.03 s`)  
**Supersedes (additively, v1 immutable):** [`results/integrated_city/integrated_inverse_meg_spiking_v1.json`](../../results/integrated_city/integrated_inverse_meg_spiking_v1.json)  
**Disjoint Dev Seeds:** `INVERSE_MEG_DEV_8 = [8018..8025]` (`[8027..8034]` locked)  
**Firewalls:** `empirical_omission_data_accessed = false` · `empirical_human_or_macaque_data_accessed = false`

## 1. Root-Cause Correction of v1 (`jdna_species.py::_count_cell_types`)

- District 5 v1 silently ran with `frac_e = frac_pv = frac_sst = 0.0` because `jomission/integrated/jdna_species.py` read nonexistent `layer.cell_type_fractions` instead of `jaxfne.neuronal_tensor.Layer.neuron_types`.
- That bug clamped `species_tensor_to_integrated_column_config` to `(8, 2, 2, 2)` for all species and zeroed `i_ampa / i_nmda / i_pv_inh / i_sst_inh`, producing an **artificial `rank = 1/4`** FIM (`g_PV/g_SST/g_NMDA` CRLB = `31,622.78`) and identical human/macaque ground-truth firing rates.
- Fixed via exact largest-remainder allocation from `layer.neuron_types` (`tests/test_jdna_species_compression.py` red-first then green):
  - `human`: `E = 0.706, PV = 0.122, SST = 0.078, VIP = 0.094, l23_share = 0.46`
  - `macaque`: `E = 0.756, PV = 0.112, SST = 0.068, VIP = 0.064, l23_share = 0.38`
  - Ground-truth species rate separation (`max |r_human - r_macaque|`): `sensory = 4.431 Hz`, `motor = 3.220 Hz`, `cognitive = 10.557 Hz`.
- Exact invariants verified: `zero_dose_identity_max_abs_delta = 0.0`, single-unit permutation nullity (`max|ΔMEG| = 0.0 T`, `max|ΔEEG| = 0.0 V`, `unit_spike_disagreement_frac = 0.0745`), Kirchhoff net current `0.0 nA` on macaque dipoles.

## 2. True Post-Fix Modal FIM & District 1 Pharmacology Perturbation OED (`jax.jacfwd`)

With nonzero JDNA cell-class fractions, **folded-cortex FIM lifts from `1/4` to full `4/4` rank across all 3 domains** (even `MEG_only` and `EEG_only` achieve `rank = 4/4`, while purely radial `MEG_only` still collapses to `rank = 0`, `cond = ∞`, `log_det = -82.893`).

| Domain | `MEG_only` `log_det` | `EEG_only` `log_det` | `Passive Joint` `log_det` / `cond` / `worst CRLB` | `Pharmacology OED` (`Base + Propofol 1.0 + Ketamine 0.25`) `log_det` / `cond` / `worst CRLB` | `Δlog_det` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sensory` | `6.495` | `29.884` | `29.901` / `736.5` / `0.1255` | **`34.889` / `279.5` / `0.0452`** | **`+4.988`** |
| `motor` | `4.544` | `27.706` | `27.724` / `2622.0` / `0.1822` | **`34.464` / `560.8` / `0.0540`** | **`+6.739`** |
| `cognitive` | `8.809` | `30.030` | `30.054` / `1228.4` / `0.0925` | **`36.059` / `536.6` / `0.0391`** | **`+6.006`** |

## 3. Three-Domain Inversion (`10 dB` SNR, `INVERSE_MEG_DEV_8 = [8018..8025]`) & Macaque Transfer

| Domain | Passive `θ` Rel Err | OED `θ` Rel Err | Passive LM `R²` (`E / PV / SST`) | OED LM `R²` (`E / PV / SST`) | Linear MNE `R²` (`E / PV / SST`) | Macaque LFP `R²` (Passive / OED / Naive) | Macaque CSD `R²` (OED) |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| `sensory` | `14.46%` | `15.91%` | `0.873 / 0.993 / 0.991` | `0.903 / 0.983 / 0.984` | `-1.049 / 0.000 / 0.000` | `0.901 / 0.912 / -0.578` | `-0.489` |
| `motor` | `75.34%` | **`51.62%`** | `-1.392 / 0.861 / 0.830` | `-0.926 / 0.917 / 0.911` | `-3.183 / 0.000 / 0.000` | `0.657 / 0.884 / -1.524` | `-0.584` |
| `cognitive` | `82.06%` | **`66.76%`** | `-0.818 / 0.881 / 0.531` | `-0.659 / 0.917 / 0.571` | `-1.312 / 0.000 / 0.000` | `-0.022 / 0.079 / 0.525` | `-0.234` |

**Preserved negatives & diagnostics:**
- Even at full `4/4` local FIM rank, **`g_sst_scale` remains the sloppiest direction** (`0.093–0.182` passive CRLB SD). At `10 dB` SNR, `motor` and `cognitive` passive LM push `g_sst_scale` into the `2.50` box ceiling (`75.34%` / `82.06%` error); pharmacology OED cuts error substantially (`51.62%` / `66.76%`) and boosts `motor` macaque LFP transfer (`0.657 → 0.884`), yet **`r_E R²` stays negative** on both domains under a neutral `θ₀ = (1,1,1,1)` start.
- In `cognitive`, the biased `OED` parameter vector gives poor allometry-scaled macaque LFP `R² = 0.079` vs naive unscaled `0.525` (error cancellation), demonstrating that **allometric scaling only beats naive transfer once `θ̂` itself is accurately identified**.
- Nine-bin macaque `CSD` `R²` remains negative across all three domains (`-0.489 / -0.584 / -0.234`).

## 4. Failure-Mode & Non-Inverse-Crime Stress Tests (`sensory`)

- **SNR sweep (Passive vs OED `θ` mean rel err):**
  - `20 dB`: `2.71%` vs **`1.97%`** (`r_PV R²`: `0.9998 / 0.9997`)
  - `10 dB`: `11.60%` vs `15.28%` (`r_PV R²`: `0.9933 / 0.9858`)
  - `3 dB`: `30.32%` vs `36.71%` (`r_PV R²`: `0.9597 / 0.9350`)
  - `0 dB`: `39.89%` vs `46.84%` (`r_PV R²`: `0.9257 / 0.8920`)
- **`2×` skull-conductivity misspecification (`0.66` vs true `0.33 S/m`):** Both Passive (**`90.00%` err**, `θ̂ = [2.18, 1.73, 2.50, 1.32]`) and OED (**`97.11%` err**, `θ̂ = [2.22, 1.81, 2.50, 1.47]`, `r_E R² = -0.390`) fail severely. Pharmacology does not cure head-model conductivity bias.
- **Non-inverse-crime `1.4×` structural `tau` mismatch (`tau_nmda = 105 ms, tau_gb = 154 ms` true vs `75/110 ms` assumed, clean):** Pharmacology OED **sharply improves robustness**:
  - `θ` mean rel err: `16.35%` (Passive) → **`8.60%` (OED)**
  - `r_E R²`: `0.566` (Passive) → **`0.930` (OED)**
  - `r_PV R²`: `0.990` (Passive) → **`0.999` (OED)**
  - `r_SST R²`: `0.914` (Passive) → **`0.983` (OED)**

## 5. Takeaway

1. Fixing `jdna_species._count_cell_types` revealed the true full-rank (`4/4`) identifiability structure and real human-vs-macaque rate divergence (`3.2–10.6 Hz`) that v1's zero-count bug had masked.
2. District 1 pharmacological perturbations (`Propofol + Ketamine`) consistently improve FIM conditioning (`2.3–4.7×`), `log_det_FIM` (`+5.0..+6.7`), `20 dB` accuracy, `motor`/`cognitive` error, and `1.4×` structural-mismatch robustness — yet **do not substitute for individualized skull-conductivity calibration, low-SNR noise control, or global multi-start optimization** on `g_sst_scale`.
3. Next scientific step (District 5 v3): global multi-start / bounded-prior inversion for `g_sst_scale` in `motor`/`cognitive`, full-spiking (AdEx/LIF) validation, and empirical human `MEG/EEG` + macaque `LFP`-spiking dataset bridge once authorized.
