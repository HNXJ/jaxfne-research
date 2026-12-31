# Pre-Execution Specification: Tier 3 `Large` — Rung 4 (`fixation glo`, `v1`, `r1.motor_gain = 0.30`)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R3 v6` `QUALIFIED` (`origin/dev@bcc35f93`, `6/6` top-level / `9/9` keys, `0/120` aborts, critic `ACCEPT_WITH_NOTES 98/100`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA cache in main and spawn workers, `build_adexeph_network("large")`, `N = 315`, `252 E + 63 PV`, `7` areas `V1, V2, V4, TEO, LIP, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_cross_area_edges = 0`, `5474` kernel pairs)  
**Seed firewall:** Fresh disjoint dev seeds **`LARGE_R4_DEV_SEEDS_10 = [16151..16160]`** (`dt=0.05 ms` on `[16151, 16152]`; strictly disjoint from `R1` `[16101..16110]`, `R2` `[16111..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `R3 v1` `[16141..16150]`, `R3 v2` `[16161..16180]`, `R3 v3` `[16181..16200]`, reserved `R5–R8` `[16201..16300]`, `R3 v4` `[16301..16320]`, `R3 v5` `[16321..16340]`, and `R3 v6` `[16341..16360]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r4_glo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · `g_om_pA = 0.0` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Zero-Shot GLO Transfer on Qualified `Large R3 v6` Controller

- **Model parameters:** All GLO and `sSTD` parameters are **100% identical to frozen `LiteR4Params()`**: `n_hab_seqs=4`, `seq_start_step=150`, `soa_steps=25` (`500 ms`), `stim_dur_steps=5` (`100 ms`), `seq_period_steps=145`, `tail_steps=25`, `stim_pA=220.0`, `evoked_window_steps=8` (`[0, 160) ms`), `pre_p4_steps=5` (`[-100, 0) ms`), `tau_r_ctx_s=0.08`, `r_ctx_base_hz=10.0`, `y_norm_hz=8.0`, `env_decay=0.85`, `onset_gain=1.4`, `onset_lag_steps=8`, `tau_rep_s=0.85`, `th_rep=1.15`, `th_width=0.25`, `eta_T=6.0`, `tau_T_s=8.0`, `g_ctx_pA=640.0`, `g_fb=0.25`, `u_dep=1.20`, `x_min=0.45`.
- **Single inherited controller setting from `Large R3 v6`:** `r1.motor_gain = 0.30` (`LARGE_R4_PARAMS = LiteR4Params(r3=LiteR3Params(r1=LiteR1Params(motor_gain=0.30)))`), matching the qualified 7-area `16 s` loop-damping controller. (`Large R1` `949842db` and `Large R2` `e88f2424` remain sealed verbatim at `motor_gain = 0.45`; `mg = 0.30` yields `Large R1` `10/10` completed, `mean_active_error = 0.5151 > LR1-G3 < 0.50`.)
- **Top-down contextual feedback target:** `PFC(S)` and `V4(S)` receive `e_prev` with frozen `g_fb = 0.25`, identical to `Lite R4` and `Mid R4`.
- **Arms (21 trials/seed, balanced per-`(seed, arm)` spawn dispatch):** `full`, `c0_no_ctx` (`g_ctx_pA=0, g_fb=0`), `no_std` (`u_dep=0`), `no_fb` (`g_fb=0`), `full_alpha000` (`alpha=0.0`) across all 4 `GLO_CONDITIONS` (`AAAA_std`, `AAAA_dev`, `AAAB_std`, `AAAB_dev`) + `no_stim_full` (`stim_pA=0.0`).
- **Pre-exec 4-seed diagnostic pilot (`[16135..16138]`, `357.22 s`, `104` trials, `full`/`c0`/`nostd`/`nostim`, zero reserved/fresh seeds touched):**

| Config | Aborts | `err_full` | `max_rate` (Hz) | `ns_yh` | `yhat_A` | `yhat_B` | `e_B` | `e_A` | `HxO` (Hz) | `V1 LO` / `diff` (Hz) | `PFC GO` / `GO_B` / `diff` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`mg_030`** (`0.30`) | `0` | `0.2167` | `12.671` | `0.0000` | `+0.5654` | `+0.5654` | **`+0.1592`** | `+0.1309` | `+2.995` | `+1.454` / `+1.519` | `+3.060` / `+4.297` / `+2.214` |
| `mg_045` (`0.45`) | `0` | `0.2842` | `12.602` | `0.0000` | `+0.5502` | `+0.5417` | `+0.1284` | `+0.0724` | `+1.823` | `+1.150` / `+1.411` | `+2.344` / `+4.036` / `+1.953` |

- **Honest pilot note:** `mg_030` decisively outperformed `mg_045` on every control and oddball/dissociation metric (`max_cell_rate_hz` was `12.671` vs `12.602 Hz`, both far below `80 Hz`) and cleared every frozen `MR4-G1..MR4-G6` point-estimate threshold measured in the pilot (at `n = 4`, exact two-sided `p_sf` cannot be `< 0.05`; `no_fb`, `full_alpha000`, `dt = 0.05`, parity, repeat-run, `x_syn`, `E/PV`, and `drift_e` are run only in full qualification). Its script-level `eligible` flag was `false` strictly because `e_B = +0.1592` missed the extra pilot headroom filter `e_B > 0.17` by `0.0108` (`mg_045` missed both `v1_lo_gt_115` [`+1.150`] and `e_B_gt_017` [`+0.1284 < 0.15`], so `"selected_mg": null` in the pilot summary). On the frozen `LR4-G4d` gate (`e_B > 0.15`), `mg_030` clears with narrow margin (`+0.0092`, inferred from `Large`'s `~68 ms` stimulus-onset-to-PFC `t20` latency — `57.1 ms` `V1→PFC` hop delta per `SYNTHESIS_LARGE_R2_FLASH.md` — shifting `PFC(M)` arrival deeper into the `[0, 160) ms` evoked window). No gate threshold is relaxed.
- **Per-area `mg_030` pilot `LO_full` / `GO_full` (Hz):** `V1: +1.454 / -0.152`, `V2: +1.389 / +0.174`, `V4: +1.367 / +0.195`, `TEO: +1.324 / +0.412`, `LIP: +1.649 / +0.825`, `FEF: +1.497 / +0.456`, `PFC: +1.671 / +3.060`.

## 2. Qualification Gates (`LR4-G1..LR4-G6`, All 10 Keys, Exact `MR4-G1..MR4-G6` Thresholds)

- **`LR4-G1_parity_psth_aborts_and_zero_leak`:** `alpha=0` parity & `w_scale=1` sSTD parity `0.0 mV`/`0` spikes (`n_steps=200`), `eph_cross_area_edges == 0`, `all_psth_complete`, `total_aborts == 0`, `max_pre_p4_leak_hz == 0.0`.
- **`LR4-G2_admissibility_bounds_and_stationarity`:** `all_finite`, `max_cell_rate_hz < 80.0`, `x_syn in [0.45, 1.0]`, `y_hat in [0.0, 1.0]`, area `E in [1, 25] Hz`, `PV in [2, 50] Hz`, `NoStim |drift_e| < 1.5 Hz` across all `7` areas, `NoStim max(yhat_p4) < 0.05`.
- **`LR4-G3_continuous_16s_fixation`:** `n_completed >= 9/10` and `active_err.mean < 0.50` across all `4` `full` conditions and `no_stim_full`.
- **`LR4-G4_glo_dissociation_and_necessity`:** composite (`LR4-G4a and LR4-G4b and LR4-G4c and LR4-G4d`):
  - **`LR4-G4a_context_yhat_dissociation`:** `yhat_A(AAAA−AAAB) > 0.30` (`>=8/10` pos, `p_sf < 0.05`) and `yhat_B(AAAB−AAAA) > 0.30` (`>=8/10` pos, `p_sf < 0.05`).
  - **`LR4-G4b_local_oddball_and_sstd`:** `V1 LO_mean > 1.0 Hz` (`p_sf < 0.05`) and `V1 LO(Full−NoSTD) > 0.5 Hz` (`p_sf < 0.05`).
  - **`LR4-G4c_global_oddball_and_ctx`:** `PFC GO_mean > 1.0 Hz` (`p_sf < 0.05`), `PFC GO_on_B > 1.0 Hz` (`p_sf < 0.05`), and `PFC GO(Full−C0) > 0.8 Hz` (`p_sf < 0.05`).
  - **`LR4-G4d_surprise_current_dissociation`:** `e_B(dev−std) > 0.15` (`p_sf < 0.05`) and `e_A(dev−std) > 0.05` (`p_sf < 0.05`).
- **`LR4-G5_ephaptic_dt_and_determinism`:** `dt=0.05` (`[16151, 16152]`) `all_completed`, `0` aborts, `all_finite`, `max_rate < 80 Hz`, `LO_v1 > 0`, `GO_pfc > 0`, and repeat-run `max_rel_diff <= 0.01`.
- **`LR4-G6_visualizations_generated`:** All `4` `V0–V3` figures saved under `docs/subprojects/omission-techtree/figures/`.

## 3. Mechanistic Scope & Boundary

Evaluates continuous `16.6 s` non-reset local–global oddball (`GLO`) dissociation using frozen `LiteR4Params` `sSTD` + Hebbian transition memory `T[m, n]` on top of `Large R3 v6`'s damped autonomous fixation controller (`r1.motor_gain = 0.30`, `N = 315`, `7` areas, `dt = 0.1 ms`, `jaxfne==0.5.20`). Preserves `Large R1` (`949842db`), `Large R2` (`e88f2424`), and `Large R3 v1–v6` (`v6`: `bcc35f93`) immutably. Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`. Does not establish omission (`OGLO`), multi-element sequence, or working-memory capability, biophysical uniqueness, or biological validation.
