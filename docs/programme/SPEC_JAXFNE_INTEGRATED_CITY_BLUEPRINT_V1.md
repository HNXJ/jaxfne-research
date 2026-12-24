# `jaxfne-integrated-*` — Constructive Cortical City Blueprint (v1)

**Status:** `ACTIVE_FOUNDATION` (Districts 0–2 implemented atop pinned `jaxfne==0.5.17`)  
**Date:** 2026-12-23  
**Disjoint Dev Seeds:** `INTEGRATED_CITY_DEV_8 = [7018..7025]` (`[7027..7034]` reserved/locked)  
**Firewall:** `empirical_omission_data_accessed = false` · Zero retired seeds permitted (`2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `1377`).

## Constructive Architecture ("Building a City in JaxFNE")

Rather than constructing isolated single-purpose scripts, `jaxfne-integrated-*` layers physically conserved cortical districts constructively atop `jaxfne==0.5.17`:

| District | Module / Lineage | Capability | Invariants / Gates |
| --- | --- | --- | --- |
| **District 0** | `jomission/integrated/core.py` (`jaxfne-integrated-core`) | Conductance-based laminar E/PV/SST/VIP column + tiled cortical surface (`folded_sphere_surface`), exact 4-modality forward stack: **`SPK` + `LFP/CSD` + `EEG` + `MEG`** | Kirchhoff `sum(s_k) = 0`, Sarvas (1987) radial MEG nullity (`< 1e-15 T`), Frank (1952) EEG sensitivity (`> 0 V`), Parseval PSD identity, `ScaleN` `1/sqrt(N)` augmentation invariance |
| **District 1** | `jomission/integrated/pharmacology.py` (`jaxfne-integrated-pharm`) | Composable receptor/PK-PD engine wrapping `jaxfne.multiscale.pkpd`: **Propofol (`GABA_A`)**, **Ketamine (`NMDA`, PV vs E differential affinity)**, **ACh (`mAChR` M-current & lateral suppression + `nAChR` L4 FF & VIP disinhibition)**, **DA (`D1` inverted-U NMDA/GABA_A + `D2` gating)** | Exact zero-dose identity (`max|delta| == 0.0`), associative drug composition `compose(a, b)`, 2-compartment PK mass conservation (`< 1e-14`) |
| **District 2** | `jomission/integrated/city_benchmarks.py` (`jaxfne-integrated-meg-eeg-lfp-spk`) | CRN-paired 4-modality drug/neuromodulator fingerprint suite across 8 fresh dev seeds (`Baseline`, `Propofol_Low/High`, `Ketamine_Subanesthetic/Anesthetic`, `ACh_High`, `DA_Optimal_D1/Excess_D1`, `Ketamine+Propofol` composite) + `ScaleN ∈ {1, 2, 4}` augmentation check | All physics invariants verified; all negative/null or non-monotonic effects preserved verbatim |
| **District 3 (bridge)** | `jomission/fixation_hierarchy/` + `jomission/fixation_dms/` | Task-embedded cognitive pharmacology linking `da_modulation` directly to `Fixation-DMS` distractor resistance in the 7-area cortical hierarchy | Shared `ReceptorModulation` interface; disjoint seed banks |
| **District 4 (planned)** | Thalamocortical `TC–RE` + multi-area `MEG/EEG` coupling | CouplingDistrict 0/1 with Soplata (2017) `TC–RE` rebound loops & `Propofol v8` findings | Pending empirical `R1–R4` primary-data release |
| **District 5** | `jomission/integrated/inverse_meg_eeg_spiking.py` (`jaxfne-integrated-inverse`) | Non-invasive **Human `MEG/EEG` → laminar/cell-class spiking** reverse engineering across **Sensory, Motor, and Cognitive** domains atop `jdna_species.py` (`human` + `macaque` scaffolds) and `core.py` (Sarvas 1987 `MEG` + Frank 1952 `EEG` + Kirchhoff `CSD`), coupled in **v2** to District 1 pharmacology (`Baseline + Propofol + Ketamine` OED) with allometry-scaled **Human → Macaque LFP/CSD/spiking** cross-species verification | Exact single-unit permutation nullity (`max|ΔMEG| = max|ΔEEG| = 0`), `jax.jacfwd` FIM/CRLB modal & perturbation OED complementarity, LM circuit inverse vs unconstrained linear MNE, SNR (`20–0 dB`), `2×` skull-conductivity & `1.4×` non-inverse-crime `tau` mismatch stress tests; fixed `jdna_species._count_cell_types` (`layer.neuron_types`) |

## Epistemic Boundary
All District 0–2 outputs are **computational simulations and physics-invariant forward-model benchmarks**, not clinical dosing advice or empirical human pharmacology validation.
