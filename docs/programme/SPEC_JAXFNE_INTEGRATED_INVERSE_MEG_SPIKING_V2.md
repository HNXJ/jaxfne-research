# `jaxfne-integrated-inverse` (District 5) — Pre-Execution Spec (v2)

**Status:** `SEALED_PRE_EXECUTION` (additive v2 upgrade; sealed `v1` receipt `results/integrated_city/integrated_inverse_meg_spiking_v1.json` remains **immutable**).  
**Date:** 2026-12-24 · **Baseline:** `jaxfne-research@dev@761ed1ab` · **Engine:** pinned `jaxfne==0.5.18` (`~/.venvs/jomission0518gpu`)  
**Disjoint Dev Seeds:** `INVERSE_MEG_DEV_8 = [8018..8025]` ONLY (`INVERSE_MEG_LOCKED_8 = [8027..8034]`, `OGLO5_CONF_SEEDS_8`, `seed 1377`, `seed 2026`, and `/mnt/f/nwb-omission` locked).

## 1. Root-Cause Correction of District 5 v1

Independent source inspection after v1 revealed a **silent zero-count defect** in `jomission/integrated/jdna_species.py`:
- `_count_cell_types()` (old line 136) read `getattr(layer, "cell_type_fractions", None) or {}`.
- `jaxfne.neuronal_tensor.Layer` stores cell-type proportions on **`layer.neuron_types`** (`Sequence[NeuronType]` with `(name, fraction)`), NOT `layer.cell_type_fractions`.
- Consequently, `decompress_species_genome(...)["cell_type_counts"]` returned `{"E": 0, "PV": 0, "SST": 0, "VIP": 0}` for `mouse`, `macaque`, and `human`:
  1. `species_tensor_to_integrated_column_config` clamped every species to identical `(8, 2, 2, 2)` columns.
  2. District 5 v1 had `frac_e = frac_pv = frac_sst = 0.0 → e_w = pv_w = sst_w = 0.0`, zeroing `i_ampa`, `i_nmda`, `i_pv_inh`, and `i_sst_inh`, which **artificially collapsed FIM rank to `1/4`** (`g_PV/g_SST/g_NMDA` CRLB = `31,622.78 = 1/sqrt(1e-9)` and `theta_hat[1:] == [1, 1, 1]`) and made human and macaque ground-truth firing rates identical.

v2 fixes `_count_cell_types()` using exact largest-remainder allocation from `layer.neuron_types` (summing identically to `total_neurons`), removes `float64 -> float32` JAX truncation warnings, and preserves `integrated_inverse_meg_spiking_v1.json` untouched for full provenance transparency.

## 2. District 1 Pharmacological Perturbation OED Coupling

To test whether multi-condition pharmacological perturbations genuinely break conductance degeneracy beyond passive single-condition `MEG/EEG`, v2 couples District 5 directly to `jomission.integrated.pharmacology`:

- **Protocol (`build_perturbation_oed_protocol`):**
  1. `baseline`: `ReceptorModulation.identity("baseline")` (verified exact zero-dose identity `max|delta| == 0.0` vs `pharm = None`).
  2. `propofol_1p0`: `propofol_gabaa_modulation(1.0)` (positive allosteric `GABA_A` conductance & decay prolongation).
  3. `ketamine_0p25`: `ketamine_nmda_modulation(0.25)` (preferential PV vs E `NMDA` antagonism).
- **Forward coupling in `_simulate_smooth_laminar`:** `g_gabaa_mult` scales `g_pv_s`, `tau_gabaa_mult` scales `tau_ga = 8.0 * tau_gabaa_mult`, `g_nmda_e_mult` scales `g_nmda_s` on E (`i_nmda`), and `g_nmda_pv_mult` scales `g_nmda_s` on PV (`t_pv`).

## 3. Pre-Registered v2 Benchmarks & Stress Tests

1. **Exact single-unit permutation nullity:** Verified `max|ΔMEG| == 0.0 T`, `max|ΔEEG| == 0.0 V`.
2. **True post-fix modal & perturbation FIM/CRLB (`jax.jacfwd`):**
   - `MEG_only` vs `EEG_only` vs `Joint_MEG_EEG` (folded cortex + radial-only column).
   - `Passive_Joint_MEG_EEG` vs 3-condition `Perturbation_OED_MEG_EEG` across `sensory`, `motor`, and `cognitive` (rank, condition number, `log_det_fim`, `worst_crlb_sd`, per-parameter `crlb_sd`).
3. **Three-domain inversion (`INVERSE_MEG_DEV_8 = [8018..8025]`, `10 dB` SNR, neutral start $\theta_0 = (1,1,1,1)$):**
   - `passive_lm_inverse` vs `perturbation_oed_lm_inverse` vs `human_linear_mne_baseline` (`theta_hat_mean`, `theta_mean_rel_err`, per-parameter MAE, `r_E/PV/SST` `R²` & RMSE).
   - Allometry-scaled **Human → Macaque** transfer (`LFP`, 9-bin Kirchhoff-conserved `CSD`, `r_E/PV/SST`) from both passive and OED $\hat\theta$ vs naive unscaled human geometry, plus `human_vs_macaque_gt_rate_max_abs_diff_hz` proving distinct species ground truth.
4. **Honest failure-mode & non-inverse-crime stress tests (`sensory`):**
   - SNR sweep `{20, 10, 3, 0} dB` for both Passive LM and Perturbation OED LM.
   - `2×` skull-conductivity misspecification (`0.66` vs true `0.33 S/m`).
   - **Non-inverse-crime `structural_tau_mismatch_1p4x`:** Ground truth generated with `tau_scale_nmda_sst = 1.4` (`tau_nmda = 105 ms`, `tau_gb = 154 ms`), inverted with assumed `tau_scale_nmda_sst = 1.0` under both Passive LM and Perturbation OED LM.

## 4. Epistemic Boundaries

- All District 5 v2 results remain **computational biophysical forward-inverse benchmarks** atop qualitative `human`/`macaque` `JDNA` scaffolds (`empirical_omission_data_accessed = false`, `empirical_human_or_macaque_data_accessed = false`).
- Any residual rank deficiency, ill-conditioning, negative/null OED gain, or structural-mismatch degradation will be reported verbatim without retuning.
