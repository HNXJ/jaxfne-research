# `jaxfne-integrated-inverse` (District 5) — Pre-Execution Spec (v1)

**Status:** `SEALED_PRE_EXECUTION` (disjoint dev seeds `INVERSE_MEG_DEV_8 = [8018..8025]` ONLY; `INVERSE_MEG_LOCKED_8 = [8027..8034]`, `OGLO5_CONF_SEEDS_8`, `seed 1377`, `seed 2026`, and `/mnt/f/nwb-omission` locked).  
**Date:** 2026-12-23 · **Baseline:** `jaxfne-research@dev@d411a26c` · **Engine:** pinned `jaxfne==0.5.18` (`~/.venvs/jomission0518gpu`)

## 1. Scientific Question & Epistemic Scope

Can a differentiable, biophysically constrained laminar cortical forward–inverse model (`MEG/EEG` → hidden `E/PV/SST/VIP` population activity & synaptic parameters) reliably recover **task-evoked laminar spiking and inhibitory microcircuit state** across three distinct domains (**Sensory**, **Motor**, **Cognitive**), and transfer **human-inferred parameters** to predict **invasive macaque LFP, Kirchhoff-conserved CSD, and laminar spiking**?

**Hard epistemic boundary (honest reporting):**
- Single-neuron index permutations inside a homogeneous cell class produce **identically zero** change in `MEG` and `EEG` (`max|ΔMEG| == 0`, `max|ΔEEG| == 0`). Thus non-invasive `MEG/EEG` alone cannot reconstruct unnamed single-unit spike rasters; it can constrain **population/laminar/cell-class** dynamics and effective circuit parameters.
- All District 5 results are **computational biophysical benchmarks and falsifiable cross-species predictions** atop the qualitative `human`/`macaque` `JDNA` scaffolds (`jdna_species.py`), NOT empirical human or macaque recordings.

## 2. Species Allometry & Forward Physics

- **Human non-invasive observation operator:** `human` `JDNA` scaffold (`jdna_species.py`) + folded cortical surface (`8` columns, `radius = 0.075 m`, `fold_amp = 0.008 m`, cortical thickness `dz = 2.6 mm`), **Sarvas (1987) sphere `MEG`** (`r = 0.110 m`, 16 sensors) + **Frank (1952) sphere `EEG`** (`r = 0.090 m`, 16 sensors, `σ = 0.33 S/m`, average reference).
- **Macaque invasive verification operator:** `macaque` `JDNA` scaffold (`jdna_species.py`) + allometric cortical thickness **`dz = 1.8 mm`** (`sigma_ctx = 0.33 S/m`), Kirchhoff-conserved dipole (`conserved_dipole_sources`) + 9-bin laminar `CSD`/`LFP` (`laminar_csd_from_dipole`) + `(r_E, r_PV, r_SST)` laminar rates.

## 3. Three Task Domains & Latent Parameter Vector

Latent biophysical parameters: $\theta = (I_{\mathrm{ext}}, g_{\mathrm{PV}}, g_{\mathrm{SST}}, g_{\mathrm{NMDA}}) \in [0.3, 2.5]^4$.

| Domain | Task Schedule (`duration = 1000 ms, dt = 2 ms`) | Ground-Truth $\theta^*$ | Key Microcircuit Signature |
| --- | --- | --- | --- |
| `sensory` | Visual grating step (`200–550 ms`) + contrast bump (`550–750 ms`) | `(1.15, 1.25, 0.90, 0.85)` | Fast L4 drive + PV gamma balance |
| `motor` | Prep ramp (`150–400 ms`) + execution pulse (`400–580 ms`) + post-movement rebound (`580–880 ms`) | `(1.05, 0.95, 1.35, 0.80)` | Slow SST/GABA_B rebound dominance |
| `cognitive` | Cue (`150–300 ms`) + delay maintenance (`300–850 ms`) + brief distractor (`520–600 ms`) | `(0.95, 1.15, 0.85, 1.40)` | Slow NMDA persistent delay activity |

## 4. Falsifiable Benchmarks & Failure-Mode Controls

1. **Single-unit permutation unidentifiability proof:** Explicit spike-raster matrix (`N_E = 40, N_PV = 10, N_SST = 6`); permute neuron identities within each class → assert `max|ΔMEG| == 0.0`, `max|ΔEEG| == 0.0`, while `unit_spike_disagreement_frac > 0.1`.
2. **Exact `jax.jacfwd` FIM / CRLB modal complementarity:** Compare `Joint_MEG_EEG` vs `MEG_only` vs `EEG_only` (folded cortex and purely radial column): rank, condition number, `log_det_FIM`, diagonal CRLBs.
3. **Biophysical LM inverse vs unconstrained Linear MNE + Human → Macaque transfer (`INVERSE_MEG_DEV_8 = [8018..8025]`, `10 dB` SNR, neutral start $\theta_0 = (1,1,1,1)$):**
   - Score `E`, silent `PV`, and silent `SST` recovery ($r$, $R^2$, RMSE) and parameter relative error.
   - Compare **allometry-scaled transfer** (human-inferred $\hat\theta$ + macaque `dz = 1.8 mm` & macaque `JDNA` fractions) vs **unscaled naive transfer** on macaque invasive `LFP`, `CSD`, and `(r_E, r_PV, r_SST)`.
4. **Honest failure-mode stress suite (`sensory`):** SNR sweep `{20, 10, 3, 0} dB` and `2×` skull-conductivity misspecification (`0.66` vs true `0.33 S/m`).
