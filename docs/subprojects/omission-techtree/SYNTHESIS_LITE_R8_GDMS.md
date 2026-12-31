# Lite Rung 8 (`fixation gdms`, `EGM-GWM`) — Qualification Synthesis (`QUALIFIED`, `6/6 PASS`)

**Author:** HN  
**Verdict:** **`QUALIFIED`** (`6/6` unchanged gates **`PASS`**, zero waivers, zero retrospective retuning — **completes `Lite` tier `R1–R8`**)  
**Pre-execution freeze SHA:** `3808a1268cd415c9cca16fd45123006bf07bd25a`  
**Receipt:** [`works/fixation-oglo/data/techtree_lite_r8_gdms_qual.json`](../../../works/fixation-oglo/data/techtree_lite_r8_gdms_qual.json) (`QUAL_LITE_R8_GDMS`, `n = 20` on `[14521..14540]`, `dt = 0.05 ms` on `[14521..14526]`, `1304.7 s` compute)  
**Firewall:** `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero schedule/slot/distractor/identity oracles · zero diff on `adexeph_tfne.py` and `lite_r1..r7*`.  
**Visualization:**
- `V0`: [`figures/lite_r8_v0_schematic.png`](figures/lite_r8_v0_schematic.png) (reused 135-neuron schematic + ephaptic kernel)
- `V1`: [`figures/lite_r8_v1_spont_raster.png`](figures/lite_r8_v1_spont_raster.png) (reused 1 s spontaneous raster)
- `V2`: [`figures/lite_r8_v2_closed_loop.png`](figures/lite_r8_v2_closed_loop.png) (seed `14521`: bitwise-identical pre-Test `p_x`, clean 3-way graded post-Test divergence across `λ ∈ {0.00, 0.50, 1.00}`)
- `V3`: [`figures/lite_r8_v3_atlas.png`](figures/lite_r8_v3_atlas.png) (`passed=True`: monotonic psychometric curves `ρ = 1.00`, 45° diagonal blends, orthogonal `y`-axis double dissociation)

---

## 1. Gate Outcomes (`R8-G1..R8-G6`, frozen `SPEC_LITE_R8_GDMS.md`)

| Gate | Status | Observed Evidence |
|---|---|---|
| **`R8-G1` Closure, determinism & firewall** | **`PASS`** | `600/600` done, `0` aborts, `all_finite=true`, `max_r_50=0.9235 < 1.0`, `max_cell_rate_hz=23.27 < 40.0`, `repeat_diff=0.0`, `g_om_pA=0.0`. |
| **`R8-G2` NoStim silence & zero premature comparison** | **`PASS`** | `nostim_max_m_l2 = 0.0`, `nostim_max_d = 0.0`, `d100_max_sample_d = 0.0`. |
| **`R8-G3` Vector retention & distractor immunity** | **`PASS`** | `cos_ret_y_d100 = 1.0 (p=1.91e-6, 20/20)`, `cos_ret_dist = 1.0 (p=1.91e-6, 20/20)`, `dist_max_m_other = 0.0`, `AC_AC delay_cos_ret_mean = 0.9373`. |
| **`R8-G4` Graded psychometric curve & diagonal blends** | **`PASS`** | `spearman_d_diff = 1.000`, `comp_nm_minus_m_y_d100 = +1.2442 (p=1.91e-6, 20/20)`, `comp_ac_bd_minus_ac_ac = +1.1830 (p=1.91e-6, 20/20)`, `pfc_s_choice_nm_minus_m_y_d100 = +1.4583 Hz (p=1.45e-4, 18/20)`. |
| **`R8-G5` Unconfounded closed-loop behavior & ablations** | **`PASS`** | `spearman_dpx = 1.000`, `delta_px_nm_minus_m_y_d100 = +0.0578 (p=1.91e-6, 20/20, y_ortho_acc = 1.0)`; `NoWM = -0.0037 (p=0.0783, acc=0.50, max_d=0.0, abl=+0.0614, p=1.91e-6, 20/20)`; `NoComp = -0.0012 (p=0.4491, acc=0.40, cos_ret=1.0, max_d=0.0, abl=+0.0590, p=1.91e-6, 20/20)`. |
| **`R8-G6` `dt = 0.05 ms` robustness** | **`PASS`** | `36/36` done, `0` aborts, `max_cell_rate_hz = 19.43 < 40.0`, `dt005_nostim_m_l2 = 0.0`, `dt005_cos_ret = 1.0`. |

## 2. Graded Psychometric Curves & Diagonal Generalization (`n = 20`)

- **Graded orthogonal `y`-axis mixtures (`λ ∈ {0.00, 0.25, 0.50, 0.75, 1.00}`):**
  - Neural `d_NM - d_M`: `[-0.569, -0.327, +0.140, +0.648, +0.675]` (**`Spearman ρ = 1.000`**)
  - Behavioral `delta_px`: `[-0.0214, -0.0180, +0.0190, +0.0315, +0.0364]` (**`Spearman ρ = 1.000`**)
- **Diagonal 45° blends (`cos_ret = 0.9373`, `m_l2 = 0.8765`, `0` aborts):**
  - `AC_AC`: `d_diff = -0.3355`, `delta_px = -0.0746`
  - `AC_C`: `d_diff = +0.0371`, `delta_px = -0.0042`
  - `AC_BD`: `d_diff = +0.8475`, `delta_px = +0.0760`
- **Variable delay & distractor accuracies (`n = 20`):**
  - `y_d060_acc = 0.95`, `y_ortho_acc = 1.00`, `y_d180_acc = 0.95`, `y_dist_acc = 1.00` (`delta_px = +0.0489, p=1.91e-6, 20/20`), `y_alpha0_acc = 1.00` (`delta_px = +0.0794, p=1.91e-6, 20/20`) vs `y_nowm_acc = 0.50`, `y_nocomp_acc = 0.40`.

## 3. Provenance & Next Tech-Tree Tier

- Qualification seeds **`[14521..14540]`** are now consumed/archived.
- **`Lite` tier (`V1, V4, PFC`, `N = 135`) is `8/8 QUALIFIED` (`R1–R8`).** Next eligible tier: **`Mid` (`V1, V4, TEO, FEF, PFC`, `N = 225`, seeds `[15100..15899]`, confirmatory `[15127..15134]` locked)**.
