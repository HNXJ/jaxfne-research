# Synthesis: Tier 2 `Mid` — Rung 5 (`fixation oglo`, `v1`) — `PARTIAL_NEGATIVE`

**Date:** 2026-12-30  
**Author:** HN  
**Status:** **`PARTIAL_NEGATIVE`** (`7/10` gate keys `True`; `MR5-G4b`, `MR5-G4c`, and `MR5-G4` `False` solely on `n = 10` power for `AAAB_omit` vs `NoStim`/`C0`; receipt preserved immutably without threshold relaxation)  
**Pre-exec freeze SHA:** `6f61b22d` (`origin/dev`, critic `6aa9bc40` `ACCEPT 97/100`)  
**Post-exec critic:** `6bd54873` (`VERDICT: ACCEPT 97/100`, 0 P0, 0 P1; both P2 doc items resolved below)  
**Parent baseline:** `Mid R4 v1` `QUALIFIED` (`a0eb6571`, `6/6` PASS, `10/10` keys, critic `ACCEPT 98/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r5_oglo_v1.json`](../../../works/fixation-oglo/data/techtree_mid_r5_oglo_v1.json) (`elapsed_s = 1681.03 s`, `jaxfne==0.5.19`)  
**Seeds:** `MID_R5_DEV_SEEDS_10 = [15201..15210]` (disjoint; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR5-G1..MR5-G6`, Exact Frozen `Lite R5` Thresholds)

| Gate Key | Result | Evidence |
|---|---|---|
| `MR5-G1_parity_psth_aborts_and_zero_leak` | `PASS` | Cross-path `g_om=0` vs `Mid R4`: `0.0` across rate/v_corr/`y_hat`/`T_mat`/`e_prev`; `all_psth_complete = True`; `total_aborts = 0`; `max_pre_p4_leak_hz = 0.0` |
| `MR5-G2_admissibility_bounds_and_stationarity` | `PASS` | `all_finite = True`; `NoStim p_temp = 0.0000` (`< 0.05`); `E/PV` rates and `x_syn`/`y_hat`/`p_temp` bounds all PASS |
| `MR5-G3_continuous_16s_fixation` | `PASS` | `120/120` trials completed (`10/10` in all 12 conditions), `err ∈ [0.1687, 0.2721]` (`< 0.50`) |
| `MR5-G4a_tempo_entrainment_specificity` | `PASS` | `pt_AO = 0.3994`, `pt_BO = 0.3698`, `pt_NS = 0.0000`; `AO−Jitter = +0.372` (`10/10`, `p_sf = 0.001953`); `AO−CoOmit = +0.393` (`10/10`, `p_sf = 0.001953`) |
| `MR5-G4b_omission_vs_controls_and_v1_silence` | **`FAIL`** | 5/6 sub-checks PASS; missed **`pfc_aaab_omit_minus_nostim = +2.031 Hz` (`SE = 1.273`, `7/10`, `p_sf = 0.148438` vs `< 0.05`)** |
| `MR5-G4c_identity_flip_and_c0_collapse` | **`FAIL`** | 4/5 sub-checks PASS (`flip = +18.021 Hz`, `10/10`, `p_sf = 0.001953`; `full−C0 flip = +18.542 Hz`, `10/10`, `p_sf = 0.001953`); missed **`pfc_aaab_omit_minus_c0 = +1.285 Hz` (`SE = 0.976`, `7/10`, `p_sf = 0.250000` vs `< 0.05`)** |
| `MR5-G4d_r4_glo_backward_compat` | `PASS` | `V1 dev−std = +2.066 Hz` (`10/10`, `p_sf = 0.001953`); `PFC dev−std = +4.045 Hz` (`10/10`, `p_sf = 0.001953`) |
| `MR5-G5_dt005_and_determinism` | `PASS` | `dt=0.05 ms` (`[15201..15203]`, `15/15` completed, `0` aborts, `max_rate = 12.69 Hz`, `AO−NS = +5.613 Hz`, `id_flip = +28.472 Hz`); repeat-run `max_rel_diff = 0.000000` |
| `MR5-G6_visualizations_generated` | `PASS` | 4/4 `V0–V3` figures generated and visually inspected |

## 2. All 17 Paired Contrasts (Reported Verbatim, `n = 10`)

- **Realized omission currents:** `AAAA_omit I_om_A = 114.79 pA` (peak `155.70 pA`); `AAAB_omit I_om_B = 106.81 pA` (peak `169.71 pA`) — both well below `stim_pA = 220.0 pA` and `g_ctx_pA = 640.0 pA`.
- **Temporal entrainment (`p_temp`):**
  - `ptemp_aaaa_omit_minus_jitter`: `+0.372` (`SE = 0.084`, `10/10`, `p_sf = 0.001953`)
  - `ptemp_aaaa_omit_minus_coomit`: `+0.393` (`SE = 0.081`, `10/10`, `p_sf = 0.001953`)
- **R4 `GLO` compatibility (`[0, 160) ms`):**
  - `r4_compat_v1_dev_minus_std`: `+2.066 Hz` (`SE = 0.301`, `10/10`, `p_sf = 0.001953`)
  - `r4_compat_pfc_dev_minus_std`: `+4.045 Hz` (`SE = 0.617`, `10/10`, `p_sf = 0.001953`)
- **Omission & controls (`PFC`/`V1`, `[40, 200) ms`):**
  - `pfc_aaaa_omit_minus_nostim`: `+3.802 Hz` (`SE = 1.319`, `8/10`, `p_sf = 0.019531`)
  - `pfc_aaab_omit_minus_nostim`: `+2.031 Hz` (`SE = 1.273`, `7/10`, `p_sf = 0.148438`) *(missed `p < 0.05`)*
  - `pfc_aaaa_omit_minus_jitter`: `+5.122 Hz` (`SE = 1.539`, `9/10`, `p_sf = 0.007812`)
  - `pfc_aaaa_omit_minus_coomit`: `+4.340 Hz` (`SE = 1.752`, `7/10`, `p_sf = 0.041016`)
  - `pfc_aaaa_omit_minus_aaa__std` *(un-gated boundary)*: `+1.076 Hz` (`SE = 1.645`, `4/10`, `p_sf = 0.541016`)
  - `v1_aaaa_dev_minus_aaaa_omit`: `+2.674 Hz` (`SE = 0.668`, `9/10`, `p_sf = 0.003906`)
  - `v1_aaaa_std_minus_aaaa_omit`: `+1.944 Hz` (`SE = 0.359`, `9/10`, `p_sf = 0.003906`)
- **Identity flip & `C0` necessity:**
  - `id_bias(AAAA_omit) = +10.625 Hz`, `id_bias(AAAB_omit) = -7.396 Hz`
  - `id_flip_aaaa_minus_aaab`: `+18.021 Hz` (`SE = 4.387`, `10/10`, `p_sf = 0.001953`)
  - `pfc_aaaa_omit_minus_c0`: `+3.385 Hz` (`SE = 1.498`, `7/10`, `p_sf = 0.044922`)
  - `pfc_aaab_omit_minus_c0`: `+1.285 Hz` (`SE = 0.976`, `7/10`, `p_sf = 0.250000`) *(missed `p < 0.05`)*
  - `id_flip_full_minus_c0`: `+18.542 Hz` (`SE = 4.160`, `10/10`, `p_sf = 0.001953`)
- **Un-gated ephaptic ablation (`Full − α=0.0`):**
  - `ephaptic_pfc_aaaa_omit_diff`: `+1.997 Hz` (`SE = 1.661`, `6/10`, `p_sf = 0.263672`)
  - `ephaptic_pfc_aaa__std_diff`: **`+4.462 Hz` (`SE = 1.306`, `10/10`, `p_sf = 0.001953`)** — replicates the `Lite R5` un-gated ephaptic `AAA__std` boost in the 5-area `Mid` architecture.

## 3. Visualizations & Next Action

- `V0`: [`figures/mid_r5_v0_schematic.png`](figures/mid_r5_v0_schematic.png)
- `V1`: [`figures/mid_r5_v1_spont_raster.png`](figures/mid_r5_v1_spont_raster.png)
- `V2`: [`figures/mid_r5_v2_closed_loop.png`](figures/mid_r5_v2_closed_loop.png)
- `V3`: [`figures/mid_r5_v3_atlas.png`](figures/mid_r5_v3_atlas.png)

All `14/14` gated contrasts cleared their mean thresholds (`12/14` at `p_sf < 0.05`, `0/135` aborts). Next: run **`Mid R5 v2`** with **zero parameter changes** and **zero threshold relaxations** on a fresh disjoint **`n = 20`** cohort (`[15211..15230]`, matching `Lite R5 v9`).
