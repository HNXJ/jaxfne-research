# Pre-Execution Specification: Tier 2 `Mid` — Rung 5 (`fixation oglo`, `v1`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R4 v1` `QUALIFIED` (`origin/dev@a0eb6571`, `6/6` PASS, `10/10` keys, critic `ACCEPT 98/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds `MID_R5_DEV_SEEDS_10 = [15201..15210]` (strictly disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, `Mid R2 v2` `[15121..15126, 15137..15140]`, `Mid R3 v1` `[15141..15150]`, `Mid R3 v2` `[15161..15170]`, `Mid R3 v3` `[15171..15180]`, `Mid R4` `[15151..15160]`, diagnostic `{15135, 15136, 15191, 15192}`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r5_oglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen Zero-Shot Transfer from `Lite R5 v9`

- **Model parameters:** **100% identical to frozen `LiteR5Params()` (`v9`/`v8` physics):** `g_om_pA=600.0`, `e_om_thr=0.05`, `veto_gain=4.0`, `om_lag_steps=0`, `osc_periods_s=(0.32, 0.40, 0.50, 0.64, 0.80)`, `damping_cycles=1.6`, `kappa_osc=0.55`, `eta_osc=10.0`, `th_temp=0.12`, `th_temp_width=0.25`, `w_conc_thr=0.05`, `w_conc_width=0.05`, `om_win_steps=[807, 815)`, `r4_win_steps=[805, 813)`, plus exact frozen `LiteR4Params()`.
- **12 paired CRN conditions (`OGLO_CONDITIONS`):** `AAAA_omit`, `AAAB_omit`, `AAA__std` (un-gated boundary control), `AAAA_std`, `AAAA_dev`, `AAAA_jitter_omit`, `AAAA_coomit`, `NoStim`, `C0_AAAA_omit`, `C0_AAAB_omit`, `Alpha0_AAAA_omit`, `Alpha0_AAA__std`.
- **Pre-exec 2-seed pilot (`[15135, 15136]`, `206.55 s` at 2 CPUs):** `0` aborts, `err_mean=0.2332`, `p_temp`: `AAAA_omit=0.6224, AAAB_omit=0.8252, Jitter=0.0, CoOmit=0.0, NoStim=0.0`; `PFC` diffs: `AO−NS=+3.646, BO−NS=+7.465, AO−Jitter=+7.813, AO−CoOmit=+4.948, AO−C0=+7.031, BO−C0=+10.069 Hz`; `V1` silence: `dev−omit=+2.170, std−omit=+0.608 Hz`; `id_bias`: `AAAA=+10.938, AAAB=-21.875, flip=+32.812 Hz` (`C0_flip=-1.562 Hz`); `R4` compat: `V1 dev−std=+1.910, PFC dev−std=+5.556 Hz`.

## 2. Qualification Gates (`MR5-G1..MR5-G6`, Exact `Lite R5` Thresholds)

- **`MR5-G1_parity_psth_aborts_and_zero_leak`:** Cross-path `g_om_pA=0.0` vs `run_adexeph_glo_trial` (`max_rate_diff == 0.0`, `max_v_corr_diff == 0.0`, `max_yhat_diff == 0.0`, `max_t_mat_diff == 0.0`, `max_e_prev_diff == 0.0`), `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- **`MR5-G2_admissibility_bounds_and_stationarity`:** `all_finite`, `max_cell_rate < 80 Hz`, `x_syn in [0.45, 1.0]`, `y_hat in [0, 1]`, `p_temp in [0, 1]`, `AAAA_omit` area `E in [1, 25] Hz`, `PV in [2, 50] Hz`, `NoStim |drift_e| < 1.5 Hz`, `NoStim p_temp < 0.05`, `NoStim max(e_om_mean) < 0.05`.
- **`MR5-G3_continuous_16s_fixation`:** `n_completed >= 9/10` and `active_err.mean < 0.50` across all 12 conditions.
- **`MR5-G4a..d`:** Exact `Lite R5` thresholds from [`SPEC_LITE_R5_OGLO.md`](SPEC_LITE_R5_OGLO.md) §3 (`p_temp`, `PFC` omission vs controls & `V1` silence, `id_bias` flip `> 4.0 Hz` with `>= 8/10` pos & `C0` collapse, `R4` `GLO` compat).
- **`MR5-G5_dt005_and_determinism`:** `dt=0.05 ms` on `[15201..15203]` (`15` trials: `all_completed`, `0` aborts, `all_finite`, `max_rate < 80 Hz`, positive `AO−NS` and `id_flip`) and repeat-run `max_rel_diff <= 0.01`.
- **`MR5-G6_visualizations_generated`:** All 4 `V0–V3` figures saved under `docs/subprojects/omission-techtree/figures/`.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.
