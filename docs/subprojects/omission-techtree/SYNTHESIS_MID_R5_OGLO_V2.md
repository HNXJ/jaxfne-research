# Synthesis: Tier 2 `Mid` — Rung 5 (`fixation oglo`, `v2`) — `QUALIFIED`

**Date:** 2026-12-30  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `10/10` gate keys `True`, `14/14` gated contrasts `p_sf ≤ 0.009792`, `270/270` completed with `0` aborts; `v1` `PARTIAL_NEGATIVE` preserved immutably at `450294d0`)  
**Pre-exec freeze SHA:** `142c286c` (`origin/dev`, exact frozen `LiteR5Params()`, `n = 20`, `dt=0.05` `n = 6` matching `Lite R5 v9`)  
**Post-exec critic:** `af5d9206` (`VERDICT: ACCEPT 99/100`, 0 P0, 0 P1; exact `pfc_aaab_omit_minus_nostim.p_sf = 0.0097923`)  
**Parent baseline:** `Mid R5 v1` `PARTIAL_NEGATIVE` (`450294d0`, critic `ACCEPT 97/100`) / `Mid R4 v1` `QUALIFIED` (`a0eb6571`, critic `ACCEPT 98/100`)  
**Receipt:** [`works/fixation-oglo/data/techtree_mid_r5_oglo_v2.json`](../../../works/fixation-oglo/data/techtree_mid_r5_oglo_v2.json) (`elapsed_s = 3240.56 s`, `jaxfne==0.5.19`)  
**Seeds:** `MID_R5_V2_DEV_SEEDS_20 = [15211..15230]` (disjoint; `dt=0.05 ms` on `[15211..15216]`; locked confirmatory `[15127..15134]` untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`MR5-G1..MR5-G6`, Exact Frozen `Lite R5` Thresholds)

| Gate Key | Result | Evidence |
|---|---|---|
| `MR5-G1_parity_psth_aborts_and_zero_leak` | `PASS` | Cross-path `g_om=0` vs `Mid R4`: `0.0` across rate/v_corr/`y_hat`/`T_mat`/`e_prev`; `all_psth_complete = True`; `total_aborts = 0`; `max_pre_p4_leak_hz = 0.0` |
| `MR5-G2_admissibility_bounds_and_stationarity` | `PASS` | `all_finite = True`; `NoStim p_temp = 0.0048` (`< 0.05`); `E/PV` rates and `x_syn`/`y_hat`/`p_temp` bounds all PASS |
| `MR5-G3_continuous_16s_fixation` | `PASS` | `240/240` trials completed (`20/20` in all 12 conditions), `err ∈ [0.1826, 0.2708]` (`< 0.50`) |
| `MR5-G4a_tempo_entrainment_specificity` | `PASS` | `pt_AO = 0.3965`, `pt_BO = 0.4705`, `pt_NS = 0.0048`; `AO−Jitter = +0.388` (`18/20`, `p_sf = 0.000008`); `AO−CoOmit = +0.362` (`19/20`, `p_sf = 0.000027`) |
| `MR5-G4b_omission_vs_controls_and_v1_silence` | `PASS` | `6/6` sub-checks PASS (`p_sf ≤ 0.009792`), incl. `AO−NS = +3.194`, `BO−NS = +3.212`, `AO−Jitter = +4.028`, `AO−CoOmit = +3.342`, `V1 dev−omit = +2.526`, `V1 std−omit = +1.693 Hz` |
| `MR5-G4c_identity_flip_and_c0_collapse` | `PASS` | `5/5` sub-checks PASS: `id_flip = +22.135 Hz` (`20/20`, `p_sf = 0.000002`), `AO−C0 = +3.576`, `BO−C0 = +3.611`, `full−C0 flip = +23.646 Hz` (`18/20`, `p_sf = 0.000008`) |
| `MR5-G4d_r4_glo_backward_compat` | `PASS` | `V1 dev−std = +2.109 Hz` (`20/20`, `p_sf = 0.000002`); `PFC dev−std = +5.330 Hz` (`20/20`, `p_sf = 0.000002`) |
| `MR5-G5_dt005_and_determinism` | `PASS` | `dt=0.05 ms` (`[15211..15216]`, `30/30` completed, `0` aborts, `max_rate = 12.60 Hz`, `AO−NS = +4.369 Hz`, `id_flip = +26.215 Hz`); repeat-run `max_rel_diff = 0.000000` |
| `MR5-G6_visualizations_generated` | `PASS` | 4/4 `V0–V3` figures generated and visually inspected (`passed = True` in `V3` suptitle) |

## 2. All 17 Paired Contrasts (Reported Verbatim, `n = 20`)

- **Realized omission currents:** `AAAA_omit I_om_A = 92.87 pA` (peak `140.79 pA`); `AAAB_omit I_om_B = 123.38 pA` (peak `189.13 pA`) — both well below `stim_pA = 220.0 pA` and `g_ctx_pA = 640.0 pA`.
- **Temporal entrainment (`p_temp`):**
  - `ptemp_aaaa_omit_minus_jitter`: `+0.388` (`SE = 0.050`, `18/20`, `p_sf = 0.000008`)
  - `ptemp_aaaa_omit_minus_coomit`: `+0.362` (`SE = 0.057`, `19/20`, `p_sf = 0.000027`)
- **Omission & controls (`PFC`/`V1`, `[40, 200) ms`):**
  - `pfc_aaaa_omit_minus_nostim`: `+3.194 Hz` (`SE = 0.720`, `17/20`, `p_sf = 0.000141`)
  - `pfc_aaab_omit_minus_nostim`: `+3.212 Hz` (`SE = 1.088`, `14/20`, `p_sf = 0.009792`)
  - `pfc_aaaa_omit_minus_jitter`: `+4.028 Hz` (`SE = 0.772`, `18/20`, `p_sf = 0.000029`)
  - `pfc_aaaa_omit_minus_coomit`: `+3.342 Hz` (`SE = 0.688`, `16/20`, `p_sf = 0.000126`)
  - `pfc_aaaa_omit_minus_aaa__std` *(un-gated boundary)*: `+0.964 Hz` (`SE = 1.070`, `12/20`, `p_sf = 0.381378`)
  - `v1_aaaa_dev_minus_aaaa_omit`: `+2.526 Hz` (`SE = 0.321`, `18/20`, `p_sf = 0.000008`)
  - `v1_aaaa_std_minus_aaaa_omit`: `+1.693 Hz` (`SE = 0.262`, `19/20`, `p_sf = 0.000011`)
- **Identity flip & `C0` necessity:**
  - `id_bias(AAAA_omit) = +11.146 Hz`, `id_bias(AAAB_omit) = -10.990 Hz`
  - `id_flip_aaaa_minus_aaab`: `+22.135 Hz` (`SE = 3.030`, `20/20`, `p_sf = 0.000002`)
  - `pfc_aaaa_omit_minus_c0`: `+3.576 Hz` (`SE = 0.745`, `16/20`, `p_sf = 0.000156`)
  - `pfc_aaab_omit_minus_c0`: `+3.611 Hz` (`SE = 0.957`, `15/20`, `p_sf = 0.001657`)
  - `id_flip_full_minus_c0`: `+23.646 Hz` (`SE = 3.712`, `18/20`, `p_sf = 0.000008`)
- **R4 `GLO` compatibility (`[0, 160) ms`):**
  - `r4_compat_v1_dev_minus_std`: `+2.109 Hz` (`SE = 0.218`, `20/20`, `p_sf = 0.000002`)
  - `r4_compat_pfc_dev_minus_std`: `+5.330 Hz` (`SE = 0.382`, `20/20`, `p_sf = 0.000002`)
- **Un-gated ephaptic ablation (`Full − α=0.0`):**
  - `ephaptic_pfc_aaaa_omit_diff`: `+2.326 Hz` (`SE = 0.867`, `14/20`, `p_sf = 0.013212`)
  - `ephaptic_pfc_aaa__std_diff`: `+3.316 Hz` (`SE = 0.947`, `18/20`, `p_sf = 0.003307`)

## 3. Visualizations

- `V0`: [`figures/mid_r5_v2_v0_schematic.png`](figures/mid_r5_v2_v0_schematic.png)
- `V1`: [`figures/mid_r5_v2_v1_spont_raster.png`](figures/mid_r5_v2_v1_spont_raster.png)
- `V2`: [`figures/mid_r5_v2_v2_closed_loop.png`](figures/mid_r5_v2_v2_closed_loop.png)
- `V3`: [`figures/mid_r5_v2_v3_atlas.png`](figures/mid_r5_v2_v3_atlas.png)

## 4. Next Rung

Un-gated `AAA__std` remains indistinguishable from `AAAA_omit` (`+0.964 Hz`, `p = 0.381`), motivating **Tier 2 `Mid R6` (`fixation fourglo`)** using the qualified `Lite R6 v4` EGM substrate.
