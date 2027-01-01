# Synthesis: Tier 4 `Extra` — Rung 6 (`fixation fourglo`, EGM `v2`) — **`QUALIFIED`**

**Date:** 2027-01-01  
**Author:** HN  
**Verdict:** **`QUALIFIED`** (**`6/6` gates PASS**: `ER6-G1..ER6-G6` all `True`, `passed = true`; `900/900` `dt = 0.1 ms` + `30/30` `dt = 0.05 ms` completed, **`0/930` aborts**, `max_r50_01 = 0.7652`; zero threshold relaxation; `v1` `PARTIAL_NEGATIVE` preserved immutably)  
**Pre-exec freeze SHA:** `6668035f` (parent `Extra R6 v1` `PARTIAL_NEGATIVE` sealed at `dcdead34`)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, CPU, `xla_cache_enabled = true`, `N = 450` across `V1→V2→V4→MT→TEO→TE→LIP→7A→FEF→PFC`, `7820` ephaptic pairs, `0` cross-area ephaptic edges)  
**Single delta vs `v1`:** pre-registered sample size **`n: 20 → 60`** (`[17451..17510]`, zero circuit, controller, `EGMParams`, or gate threshold changes; zero pooling with `v1`; deterministic Phipson–Smyth MC sign-flip `B = 100,000, seed = 20270101` for `n > 20`)  
**Seeds:** `EXTRA_R6_V2_DEV_SEEDS_60 = [17451..17510]` (`dt = 0.05 ms` on `[17451..17456]`; locked confirmatory `[17127..17134]` untouched)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r6_fourglo_v2.json`](../../../works/fixation-oglo/data/techtree_extra_r6_fourglo_v2.json) (`elapsed_s = 4342.93 s`, strict JSON with zero `NaN`/`Infinity`)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset neural `state` carry · `eph_cross_area_edges == 0`.

## 1. Gate Summary (`ER6-G1..ER6-G6`, Exact Unchanged `Lite/Mid/Large R6` Thresholds)

| Gate | Key evidence (`n = 60`, `[17451..17510]`) | Status |
|---|---|---|
| `ER6-G1_closure_determinism_firewall` | `900/900` `dt = 0.1 ms` completed (`incomplete_by_cond = {}`), **`0/900` aborts** across all `15` conditions, `all_finite_01 = true`, `max_r50_01 = 0.7652 < 1.0`, `max_rate_01_hz = 16.96 Hz < 40`, `repeat_diff = 0.0`, `g_om_pA = 0.0`, `eph_cross_area_edges = 0` | **PASS** |
| `ER6-G2_adaptation_lo_sstd` | `expch_lo_v1_ch = +3.7037 Hz` (`55/60`, `d = 1.2683`, `p_sf = 1.00e-5`); **`expch_lo_sstd_ablation = +2.4537 Hz`** (`SD = 3.8410`, `43/60`, `d = 0.6388`, **`p_sf = 3.00e-5`**) | **PASS** |
| `ER6-G3_context_selectivity_nostim` | `t_selectivity_aaab = +0.5427` (`60/60`, `p_sf = 1.00e-5`), `t_ab_vs_nostim = +0.5574` (`60/60`, `p_sf = 1.00e-5`), `nostim_yh_max_ev = 0.0 < 0.05`, `nostim_e_sum_ev = 0.0 < 0.05` | **PASS** |
| `ER6-G4_go_dissociation_noctx` | `rep_go_pfc = +4.2390` (`50/60`, `p_sf = 1.00e-5`), `rep_go_ctx_ablation = +4.0625` (`50/60`, `p_sf = 1.00e-5`), `nov_go_pfc = +7.3582` (`51/60`, `p_sf = 1.00e-5`), `nov_go_ctx_ablation = +7.0428` (`49/60`, `p_sf = 1.00e-5`) Hz | **PASS** |
| `ER6-G5_dt005_robustness` | `30/30` completed (`[17451..17456]`), `0` aborts, `all_finite_005 = true`, `max_rate_005_hz = 15.50 Hz < 40`, `dt005_t_selectivity = +0.6120 > 0`, `dt005_nostim_yh_max_ev = 0.0 < 0.05` | **PASS** |
| `ER6-G6_ephaptic_audit_and_viz` | All 4 `V0–V3` PNGs saved and visually inspected | **PASS** |

## 2. All Contrasts & Holm–Bonferroni (`n = 60`, `mc_sign_flip_100000_seed20270101`)

Inference: deterministic chunked Phipson–Smyth MC two-sided sign-flip test (`B = 100,000, seed = 20270101`; floor `1 / 100,001 = 9.9999e-6`, displayed `1.00e-5` in table below). Display `ci95` uses Wald `mean ± 1.96 · SE` (`t_{59,0.975} = 2.001`); no gate reads `ci95`. Receipt metadata `r4_max_total_s = 30.6` reflects `ExtraR4Params.max_total_s` (`16.6 + 14.0 s`); the actual FourGLO timeout is `30.7 s` (`n_active = 835`, `16.7 + 14.0 s`).

| Contrast | Mean (SD) | SE | Wald 95% CI | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|---:|
| `expch_lo_v1_ch` (Hz) | `+3.7037` (`2.9203`) | `0.3770` | `[+2.9648, +4.4426]` | `55/60` | `1.00e-5` |
| `expch_lo_v1_ch_nostd` (Hz) | `+1.2500` (`2.4353`) | `0.3144` | `[+0.6338, +1.8662]` | `29/60` | `9.00e-5` |
| `expch_lo_sstd_ablation` (Hz) | `+2.4537` (`3.8410`) | `0.4959` | `[+1.4818, +3.4256]` | `43/60` | `3.00e-5` |
| `pure_ssa_v1_ch` (Hz) | `+3.8542` (`2.9640`) | `0.3827` | `[+3.1042, +4.6042]` | `51/60` | `1.00e-5` |
| `pure_ssa_v1_ch_nostd` (Hz) | `+1.7130` (`2.6681`) | `0.3445` | `[+1.0378, +2.3881]` | `28/60` | `2.00e-5` |
| `pure_ssa_sstd_ablation` (Hz) | `+2.1412` (`3.9081`) | `0.5045` | `[+1.1523, +3.1301]` | `42/60` | `1.10e-4` |
| `expch_lo_v1_matched` (Hz) | `+0.0752` (`1.3033`) | `0.1682` | `[-0.2545, +0.4050]` | `29/60` | `0.6704` |
| `t_selectivity_aaab` | `+0.5427` (`0.1417`) | `0.0183` | `[+0.5068, +0.5785]` | `60/60` | `1.00e-5` |
| `t_ab_vs_nostim` | `+0.5574` (`0.1373`) | `0.0177` | `[+0.5226, +0.5921]` | `60/60` | `1.00e-5` |
| `rep_go_pfc` (Hz) | `+4.2390` (`2.7758`) | `0.3584` | `[+3.5366, +4.9414]` | `50/60` | `1.00e-5` |
| `rep_go_pfc_lag4` (Hz, companion) | `+0.8247` (`1.7301`) | `0.2234` | `[+0.3869, +1.2624]` | `40/60` | `5.90e-4` |
| `rep_go_pfc_noctx` (Hz) | `+0.1765` (`0.8052`) | `0.1039` | `[-0.0272, +0.3802]` | `18/60` | `0.1012` |
| `rep_go_ctx_ablation` (Hz) | `+4.0625` (`3.0130`) | `0.3890` | `[+3.3001, +4.8249]` | `50/60` | `1.00e-5` |
| `nov_go_pfc` (Hz) | `+7.3582` (`4.6029`) | `0.5942` | `[+6.1935, +8.5229]` | `51/60` | `1.00e-5` |
| `nov_go_pfc_lag4` (Hz, companion) | `+2.8588` (`2.3559`) | `0.3042` | `[+2.2627, +3.4549]` | `48/60` | `1.00e-5` |
| `nov_go_pfc_noctx` (Hz) | `+0.3154` (`0.8821`) | `0.1139` | `[+0.0922, +0.5386]` | `23/60` | `0.00794` |
| `nov_go_ctx_ablation` (Hz) | `+7.0428` (`4.6587`) | `0.6014` | `[+5.8640, +8.2216]` | `49/60` | `1.00e-5` |
| `nov_go_vs_dbac` (Hz) | `+6.9705` (`4.7479`) | `0.6129` | `[+5.7691, +8.1719]` | `52/60` | `1.00e-5` |
| `rep_go_pfc_s` (Hz) | `+6.6406` (`4.2773`) | `0.5522` | `[+5.5583, +7.7229]` | `48/60` | `1.00e-5` |
| `nov_go_pfc_s` (Hz) | `+11.3802` (`7.0629`) | `0.9118` | `[+9.5931, +13.1674]` | `49/60` | `1.00e-5` |
| `ephaptic_aaab` (Hz) | `+0.1331` (`2.2364`) | `0.2887` | `[-0.4328, +0.6990]` | `30/60` | `0.6531` |
| `ephaptic_aaac` (Hz) | `+0.3704` (`5.9778`) | `0.7717` | `[-1.1422, +1.8830]` | `30/60` | `0.6380` |

- **Holm–Bonferroni (`m = 4`):** `pure_ssa_V1_ch_DCBA_minus_AAAA`: `p_holm = 4.00e-5`; `global_repeat_GO_PFC_AAAA_minus_AAAB`: `p_holm = 4.00e-5`; `novel_identity_GO_PFC_AAAC_minus_AAAB`: `p_holm = 4.00e-5`; `expected_change_LO_V1_AAAB_minus_DCAB`: `p_holm = 0.6704` (NS).

## 3. Two-Cohort Trajectory (`1260/1260` Completed, `0/1260` Aborts Across `v1–v2`)

| Version (seeds, `n`) | Gates | Aborts (`dt=0.1` / `0.05`) | `max_r50` | `T_sel` | `Rep GO` (`p_sf`) | `Nov GO` (`p_sf`) | `LO` (`p_sf`) | `sSTD abl` (`d`, `p_sf`) | `SSA sSTD abl` (`p_sf`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (`[17431..17450]`, `20`) | `5/6` | `0/300` / `0/30` | `0.8288` | `+0.485` | `+3.741` (`4.58e-5`) | `+7.248` (`1.53e-5`) | `+2.813` (`0.00175`) | `+1.910` (`0.381`, `0.1023`) | `+1.285` (`0.2965`) |
| **`v2` (`[17451..17510]`, `60`)** | **`6/6`** | **`0/900` / `0/30`** | **`0.7652`** | **`+0.543`** | **`+4.239` (`1.00e-5`)** | **`+7.358` (`1.00e-5`)** | **`+3.704` (`1.00e-5`)** | **`+2.454` (`0.639`, `3.00e-5`)** | **`+2.141` (`1.10e-4`)** |

## 4. Scientific Conclusions & Preserved Residuals / Nulls

- **Zero-abort 10-area stability at scale:** `0/1260` total aborts across `v1` + `v2` (`1200` main + `60` `dt = 0.05 ms` trials) at `kp = 320.0, mg = 0.24, kd = 70.0`, with frozen `EGMParams()` and `max_r50_01 = 0.7652`.
- **Clean local–global dissociation in 10 areas:** Both `expch_lo_sstd_ablation` (`+2.4537 Hz`, `43/60`, `d = 0.6388`, `p_sf = 3.00e-5`) and `pure_ssa_sstd_ablation` (`+2.1412 Hz`, `42/60`, `d = 0.5479`, `p_sf = 1.10e-4`) pass cleanly alongside strong `NoCtx`-ablated global oddballs (`rep_go_ctx_ablation = +4.0625 Hz`, `nov_go_ctx_ablation = +7.0428 Hz`; `T_sel = +0.5427`, `60/60`; `aaab_pre_p4_yhat = 0.7096`, `aaab_max_p3_eneg = 0.0791`).
- **Preserved residuals & honest observations:**
  - **Spontaneous `NoStim` `T[0,0]`/`T[0,3]` residual:** Visually spotted in `V3` Panel C — `NoStim` `T_row0_mean = [0.0264, 0.0, 0.0, 0.0005]` (non-zero spontaneous self-transition in a subset of the `60` seeds; `DCBA_ms`, `DCAB_ms`, and `DBAC_ms` carry the identical `T[0,3] = 0.0005069365601465362`, confirming a pre-evoked spontaneous EGM write), while `T[0,1] = 0.0`, `nostim_yh_max_ev = 0.0`, and `nostim_e_sum_ev = 0.0` (`ER6-G3` passes with zero evoked leakage; `NoStim err_mean = 0.1446`, `x_syn = 0.9430`).
  - `expch_lo_v1_matched = +0.0752 Hz` (`29/60`, `p_sf = 0.6704`, NS on area-averaged `V1`; no longer negative as in `Large R6 v5` `-0.417 Hz` and `Extra R6 v1` `-0.807 Hz`, but still NS).
  - Non-zero `NoSTD` channel-specific residuals (`expch_lo_v1_ch_nostd = +1.2500 Hz, p_sf = 9.00e-5`; `pure_ssa_v1_ch_nostd = +1.7130 Hz, p_sf = 2.00e-5`) indicate slow-STD accounts for roughly `56–66%` of the local/SSA contrasts, not `100%`.
  - Small residual `nov_go_pfc_noctx = +0.3154 Hz` (`23/60`, `p_sf = 0.00794`, vs `+7.0428 Hz` context ablation); `rep_go_pfc_noctx = +0.1765 Hz` (`p_sf = 0.1012`, NS).
  - Both ephaptic contrasts are NS (`ephaptic_aaab = +0.1331 Hz, p_sf = 0.6531`; `ephaptic_aaac = +0.3704 Hz, p_sf = 0.6380`).
  - Both lag-aligned (`ev_lag`, `EXTRA_R3_AREA_LAG_STEPS`) PFC GO companions remain positive and significant (`rep_go_pfc_lag4 = +0.8247 Hz, p_sf = 5.90e-4`; `nov_go_pfc_lag4 = +2.8588 Hz, p_sf = 1.00e-5`).
  - `AAAB_std` `err_mean = 0.1991`, `x_syn = 0.8372`, `T_row0_mean = [0.0408, 0.5574, 0.0015, 0.0018]`; `AAAA_rep_go` `err_mean = 0.2007`, `x_syn = 0.8383`, `T_row0_mean = [0.1096, 0.4171, 0.0016, 0.0020]`; `AAAC_nov_go` `err_mean = 0.2006`, `x_syn = 0.8361`, `T_row0_mean = [0.0396, 0.4147, 0.1656, 0.0029]`.

## 5. Visualizations (`V0–V3`, all inspected)

- **V0:** [`figures/extra_r6_v2_v0_schematic.png`](figures/extra_r6_v2_v0_schematic.png) — 10-area `S/M/D` schematic (Tol wine `#882255` for `TE`, `kp=320, mg=0.24, kd=70 pA`, `g_om=0`, `g_ctx=240 pA`, `g_fb=0`; footer prints `max_t=30.6 s`, actual FourGLO timeout `30.7 s`) and block-diagonal ephaptic kernel (`0 cross-area / 7820 pairs`).
- **V1:** [`figures/extra_r6_v2_v1_spont_raster.png`](figures/extra_r6_v2_v1_spont_raster.png) — 1.0 s spontaneous 10-area raster (`seed = 17451`, `max = 14.0 Hz`, `v_corr = 0.3295`, crisp above-axes legend).
- **V2:** [`figures/extra_r6_v2_v2_closed_loop.png`](figures/extra_r6_v2_v2_closed_loop.png) — Continuous closed-loop FourGLO `AAAC_nov_go` demo (`seed = 17451`, `aborts = 0`, `pad = 28`, gaze `r < 0.45` across `1..16.7 s`, crisp `y_hat[B]` plateaus and `sum(e_prev) ~ 1.8` spike at `16.1 s`).
- **V3:** [`figures/extra_r6_v2_v3_atlas.png`](figures/extra_r6_v2_v3_atlas.png) — Multi-seed 10-area FourGLO atlas (`passed = True`, `seeds = 17451..17510`, `n = 60`; Panel C y-label prints inherited `t=830`, while `egm.T_mat` is recorded at trial end, `n_active = 835`; `NoStim` bar displays `T_row0_mean[0] = 0.0264` spontaneous residual noted above).
