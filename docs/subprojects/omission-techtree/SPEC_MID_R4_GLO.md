# Pre-Execution Specification: Tier 2 `Mid` — Rung 4 (`fixation glo`, `v1`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R3 v3` `QUALIFIED` (`origin/dev@a086fc36`, `6/6` PASS, `9/9` keys, critic `ACCEPT 99/100`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `180 E + 45 PV`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds `MID_R4_DEV_SEEDS_10 = [15151..15160]` (strictly disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, `Mid R2 v2` `[15121..15126, 15137..15140]`, `Mid R3 v1` `[15141..15150]`, `Mid R3 v2` `[15161..15170]`, `Mid R3 v3` `[15171..15180]`, diagnostic `[15135, 15136, 15191, 15192]`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r4_glo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Frozen Zero-Shot Transfer from `Lite R4 v2`

- **Model parameters:** **100% identical to frozen `LiteR4Params()`**: `n_hab_seqs=4`, `seq_start_step=150`, `soa_steps=25` (`500 ms`), `stim_dur_steps=5` (`100 ms`), `seq_period_steps=145`, `tail_steps=25`, `stim_pA=220.0`, `evoked_window_steps=8` (`[0, 160) ms`), `pre_p4_steps=5` (`[-100, 0) ms`), `tau_r_ctx_s=0.08`, `r_ctx_base_hz=10.0`, `y_norm_hz=8.0`, `env_decay=0.85`, `onset_gain=1.4`, `onset_lag_steps=8`, `tau_rep_s=0.85`, `th_rep=1.15`, `th_width=0.25`, `eta_T=6.0`, `tau_T_s=8.0`, `g_ctx_pA=640.0`, `g_fb=0.25`, `u_dep=1.20`, `x_min=0.45`.
- **Top-down contextual feedback target:** `PFC(S)` and `V4(S)` receive `e_prev` with frozen `g_fb = 0.25`, identical to `Lite R4`.
- **Arms (21 trials/seed):** `full`, `c0_no_ctx` (`g_ctx_pA=0, g_fb=0`), `no_std` (`u_dep=0`), `no_fb` (`g_fb=0`), `full_alpha000` (`alpha=0.0`) across all 4 `GLO_CONDITIONS` (`AAAA_std`, `AAAA_dev`, `AAAB_std`, `AAAB_dev`) + `no_stim_full` (`stim_pA=0.0`).
- **Pre-exec 2-seed pilot (`[15135, 15136]`, `281.98 s` at 2 CPUs):** `0` aborts, `err_full=0.2314`, `nostim_yhat_max=0.0`, `yhat_A=+0.5420`, `yhat_B=+0.6231`, `e_B=+0.3795`, `e_A=+0.0456`; `LO_full = {V1: 1.866, V4: 2.344, TEO: 1.953, FEF: 1.823, PFC: 2.344} Hz`, `LO_diff(Full−NoSTD) = {V1: +3.212..PFC: +3.863} Hz`; `GO_full = {V1: 0.043, V4: 0.000, TEO: -0.130, FEF: 0.521, PFC: +3.125} Hz`, `GO_on_B(PFC) = +7.899 Hz`, `GO_diff(PFC, Full−C0) = +1.953 Hz`.

## 2. Qualification Gates (`MR4-G1..MR4-G6`, Exact `Lite R4` Thresholds)

- **`MR4-G1_parity_psth_aborts_and_zero_leak`:** `alpha=0` parity & `w_scale=1` sSTD parity `0.0 mV`/`0` spikes (`n_steps=200`), `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- **`MR4-G2_admissibility_bounds_and_stationarity`:** `all_finite`, `max_cell_rate_hz < 80.0`, `x_syn in [0.45, 1.0]`, `y_hat in [0.0, 1.0]`, area `E in [1, 25] Hz`, `PV in [2, 50] Hz`, `NoStim |drift_e| < 1.5 Hz` across all 5 areas, `NoStim max(yhat_p4) < 0.05`.
- **`MR4-G3_continuous_16s_fixation`:** `n_completed >= 9/10` and `active_err.mean < 0.50` across all 4 `full` conditions and `no_stim_full`.
- **`MR4-G4_glo_dissociation_and_necessity`:**
  - **`MR4-G4a`:** `yhat_A(AAAA−AAAB) > 0.30` (`>=8/10` pos, `p_sf < 0.05`) and `yhat_B(AAAB−AAAA) > 0.30` (`>=8/10` pos, `p_sf < 0.05`).
  - **`MR4-G4b`:** `V1 LO_mean > 1.0 Hz` (`p_sf < 0.05`) and `V1 LO(Full−NoSTD) > 0.5 Hz` (`p_sf < 0.05`).
  - **`MR4-G4c`:** `PFC GO_mean > 1.0 Hz` (`p_sf < 0.05`), `PFC GO_on_B > 1.0 Hz` (`p_sf < 0.05`), and `PFC GO(Full−C0) > 0.8 Hz` (`p_sf < 0.05`).
  - **`MR4-G4d`:** `e_B(dev−std) > 0.15` (`p_sf < 0.05`) and `e_A(dev−std) > 0.05` (`p_sf < 0.05`).
- **`MR4-G5_ephaptic_dt_and_determinism`:** `dt=0.05` (`[15151, 15152]`) `all_completed`, `0` aborts, `all_finite`, `max_rate < 80 Hz`, `LO_v1 > 0`, `GO_pfc > 0`, and repeat-run `max_rel_diff <= 0.01`.
- **`MR4-G6_visualizations_generated`:** All 4 `V0–V3` figures saved under `docs/subprojects/omission-techtree/figures/`.

Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.
