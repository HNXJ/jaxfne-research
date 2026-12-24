# Synthesis: `jaxfne-integrated-*` City & Multi-Area Fixation Stack (v1)

**Date:** 2026-12-23 · **Baseline:** `jaxfne-research@dev@699821ee` · **Engine:** pinned `jaxfne==0.5.17`  
**Independent Audit:** `b47024e4` (`REJECT` → all `CRITICAL` and `MAJOR` findings repaired before execution)  
**Test Gate:** `71 passed in 23.01s` (`JAX_ENABLE_X64=1`, 0 failures, 0 skips)  
**Firewalls:** `empirical_omission_data_accessed = false` · `use_is_stim_flag = false` · All retired/locked seed banks mechanically refused (`1377`, `2018..2042`, `2050..2057`, `3018..3034`, `4018..4034`, `5027..5034`, `6027..6034`, `7027..7034`).

## 1. `jaxfne-integrated-*` City (`results/integrated_city/jaxfne_integrated_city_v1.json`, `34.57 s`)
- **Physics & PK invariants (`all_physics_pass = true`):**
  - Exact zero-dose identity (`propofol_0`, `ketamine_0`, `ach_0`, `da_0`: `max|delta| = 0.0`).
  - Sarvas (1987) radial MEG nullity: **`0.00e+00 T/(A·m)`** vs Frank (1952) radial EEG sensitivity `> 1e-3 V/(A·m)`.
  - Closed 2-compartment PK mass balance: **`1.78e-16`** relative error; open PK mass balance `passed = true`.
  - Kirchhoff conservation (`max|net_nA| < 1e-12` across all 8 seeds) and Parseval PSD identity (`rel_err < 1e-4`).
- **4-Modality pharmacology (CRN-paired, `INTEGRATED_CITY_DEV_8 = [7018..7025]`):**
  - **Propofol (`GABA_A`):** `propofol_high_suppresses_e = true` (`ΔE = -12.597 Hz`).
  - **Preserved negative — Ketamine (`NMDA`):** `ketamine_subanes_disinhibits_vs_anes = false` (`ΔE = -0.003 Hz` at `0.25 µg/mL` vs `+0.009 Hz` at `2.5 µg/mL`), showing recurrent NMDA weight in District 0 is currently weak relative to tonic L4 drive (`14.8`) and `GABA_A`.

## 2. `Fixation-GLO` 7-Area Gain-Budgeted WX v2 (`results/fixation_boat/fixation_glo_7area_wx_v2.json`, `27.17 s`)
- Fresh `GLO_7AREA_DEV_8 = [2060..2067]` ONLY (frozen `2f8b1ac9` untouched).
- `GLO7_C0_Baseline`: `V1 S−M = -2.283 Hz`, `PFC E = 5.557 Hz`.
- `GLO7_C1_GainBudget_MS_SS` (`M→S 1.35, S→S 1.60`): **`V1 S−M = +0.942 Hz`**, `PFC E = 5.557 Hz` (`c1 - c0 = +3.225 Hz, p_Holm = 0.01562`).
- `GLO7_C2_GainBudget_Aug2x` (`ScaleN = 2.0`): **`V1 S−M = +0.939 Hz`**, `PFC E = 5.557 Hz` (`0.003 Hz` invariance).

## 3. `Fixation-OGLO` 7-Area Stage 6 (`results/fixation_oglo/fixation_oglo_7area_stage6_v1.json`, `45.47 s`)
- Fresh `OGLO_7AREA_DEV_8 = [4050..4057]` ONLY (`OGLO5_CONF_SEEDS_8 = [4027..4034]` and `/mnt/f/nwb-omission` locked).
- **Positive:** `PFC E = 6.35–6.55 Hz` (headroom bounded well under `18.0 Hz`); `T_hat` nails `1.00 s` (`0.995 s, -0.50%`) and `1.20 s` (`1.195 s, -0.42%`); `A5_Aug2x` matches `A3` identically (`1.195 s, sel = -0.195`).
- **Preserved negatives:**
  1. `A4` (`SOA = 1.50 s`) locks low at `0.980 s (-34.67%)` because the first beat moves `t_hat` from `0.70` to `0.980 s`, prematurely activating `max_valid_ioi = 1.45 * t_hat = 1.421 s < 1.50 s`.
  2. `gate_selectivity < 0` (`-0.116 / -0.195 / -0.402`) in the simplified continuous-rate engine; full-spiking Stage 5 remains the positive 5-area OGLO benchmark (`sel = +0.769`).

## 4. `Fixation-FourGLO` v1 (`results/fixation_fourglo/fixation_fourglo_v1.json`, `63.42 s`)
- Fresh `FOURGLO_DEV_SEEDS_8 = [5018..5025]` (`[5027..5034]` locked), zero omissions.
- `FG_A0_DynamicSTD_Context`: **`SSA = -2.327 Hz`**, **`LO = +0.053 Hz`**, **`GO_rep = -1.503 Hz`**, **`GO_nov = +0.100 Hz`**.
- `FG_A1_NoSTD_Context`: `SSA = -1.236 Hz`, `LO = +0.065 Hz`, `GO_rep = -1.151 Hz`, `GO_nov = +0.093 Hz`.
- `FG_A2_DynamicSTD_NoContext`: `SSA = -0.683 Hz`, `LO = -0.005 Hz`, `GO_rep = +0.000 Hz`, `GO_nov = +0.005 Hz` (clean negative control).

## 5. `Fixation-DMS` v1 (`results/fixation_dms/fixation_dms_v1.json`, `30.73 s`)
- Fresh `DMS_DEV_SEEDS_8 = [6018..6025]` (`[6027..6034]` locked), bridged directly to `jomission.integrated.pharmacology.da_modulation`.
- `DMS_A0_NoNMDA_NoSTF_Clean` (negative control): `AUC = 0.522` (shuf `0.427`), `acc = 0.262` (chance `0.25`).
- `DMS_A1_NMDA_STF_Clean`: **`AUC = 0.996`** (shuf `0.536`), **`acc = 0.949`**.
- `DMS_A2_NMDA_STF_Distractor`: `AUC = 0.803` (shuf `0.500`), `acc = 0.305`.
- `DMS_A3_DA_D1_Mod_Distractor` (**preserved trade-off**): 4-way argmax `acc` rises `0.305 → 0.344`, while `AUC` falls `0.803 → 0.658` under D1 lateral inhibition sharpening.
