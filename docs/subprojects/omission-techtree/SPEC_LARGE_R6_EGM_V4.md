# Pre-Execution Specification: Tier 3 `Large` — Rung 6 (`fixation fourglo`, EGM `v4` — Reduced Motor-Loop Gain)

**Date:** 2026-12-31  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Large R6 v3` `PARTIAL_NEGATIVE` (`origin/dev@64b64157`, `4/6` PASS [`G3–G6`]; `G1` failed on `3/60` transient `NoSTD` aborts [`3/300` total `dt = 0.1 ms` trials, `max_r50 = 0.9929`], `G2` narrowly missed `sSTD abl = +1.736 Hz, p_sf = 0.0716`; `v1`, `v2`, and `v3` preserved immutably)  
**Engine:** `jaxfne==0.5.20` with persistent XLA compilation cache (`build_adexeph_network("large")`, `V1→V2→V4→TEO→LIP→FEF→PFC`, `N = 315`, `252 E + 63 PV`, `5474` ephaptic pairs, `0` cross-area ephaptic edges, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint development seeds **`LARGE_R6_V4_DEV_SEEDS_20 = [16411..16430]`** (`dt = 0.05 ms` on `[16411..16416]`; strictly disjoint from `Large R1–R2` `[16101..16120]`, locked confirmatory `[16127..16134]`, diagnostic `[16135..16138]`, `Large R3 v1` `[16141..16150]`, `Large R4 v1` `[16151..16160]`, `Large R3 v2–v3` `[16161..16200]`, `Large R5` `[16201..16220]`, `Large R6 v1` `[16241..16260]`, reserved `R7–R8` `[16261..16300]`, `Large R3 v4–v6` `[16301..16360]`, `Large R4 v2` `[16361..16370]`, `Large R6 v2` `[16371..16390]`, and `Large R6 v3` `[16391..16410]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_large_r6_fourglo_v4.json` (`v1`, `v2`, `v3` untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/large_r6_v4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1`, `v2`, `v3` untouched)  
**Firewalls:** `zero_omissions_verified = true` · `g_om_pA = 0.0` · `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Delta vs `Large R6 v3`: `r1.motor_gain: 0.40 → 0.32`

- **Frozen `EGMParams()` (all `30` fields untouched):** `x_static_nostd = 0.65`, `g_ctx_pA = 240.0`, `g_fb = 0.0`, `g_om_pA = 0.0`, and all `26` other `EGMParams` fields identical to `Lite R6 v4`, `Mid R6`, and `Large R6 v1–v3`.
- **Single parameter delta vs `v3`:** `r1.motor_gain: 0.40 → 0.32` (`r1.kd_sens_pA = 70.0`, `r1.kp_sens_pA = 180.0`, `r1.d_obs_clip = 8.0`, `r1.tau_readout_s = 0.04` unchanged). Lowering `motor_gain` reduces closed-loop amplification of `PFC(D)` spiking variance into gaze velocity while preserving the `v3` `V1(M)` lead-damping term (`kd_sens_pA = 70.0`).

## 2. Diagnostic Chain on Spent Seeds (`[16241..16260]`, `[16391, 16392]`)

1. **4-way structural screen (hard spent seeds `[16246, 16260, 16391, 16392]` × `7` core conds = `28` trials each, `EGMParams()` untouched):**
   - `V1(S)` afferent (`mg=0.40, kd=95.0, clip=8.0`): `0/28` aborts, `T_sel = 0.000`, `pre_p4_yhat = 0.000` (below frozen `EGMParams()` thresholds).
   - `V2(M)` afferent (`mg=0.40, kd=95.0, clip=8.0`): `0/28` aborts, `T_sel = -0.003`, `pre_p4_yhat = 0.000` (below frozen `EGMParams()` thresholds).
   - `kd95_clip25_v1m` (`mg=0.40, kd=95.0, clip=2.5, V1(M)`): `0/28` aborts, `max_r50 = 0.8095`, `LO = +3.299 Hz`, `sSTD abl = +3.819 Hz`, `T_sel = +0.284`, `pre_p4_yhat = 0.240`, `p3_eneg = 0.000`, `Rep GO = +0.260 Hz`, `Nov GO = +1.649 Hz`.
   - `kd82_v1m` (`mg=0.40, kd=82.0, clip=8.0, V1(M)`): `0/28` aborts, `max_r50 = 0.9355`, `LO = +1.389 Hz`, `sSTD abl = +2.431 Hz`, `T_sel = +0.278`, `pre_p4_yhat = 0.190`, `p3_eneg = 0.133`, `Rep GO = +0.781 Hz`, `Nov GO = +2.604 Hz`.

2. **Control-theory gain-rescaling falsification (same `4` hard seeds × `7` core conds = `28` trials each):**
   - Shifting loop gain from `kp_sens_pA` to higher `motor_gain` worsened stability: `135/70/0.50` gave `0/28` aborts but `max_r50 = 0.9501`, `pre_p4_yhat = 0.000`, `Rep GO = -0.521 Hz`, `Nov GO = -0.304 Hz`; `120/65/0.55` (both `clip=8.0` and `clip=3.0`) aborted `6/28` (`max_r50 = 0.9999`); `110/60/0.60` left `7/28` incomplete (`8` total aborts, `max_r50 = 0.9995`).

3. **Low-`motor_gain` screen (same `4` hard seeds × `7` core conds = `28` trials each, `kp=180.0, clip=8.0`):**

| Candidate | `mg` | `kd` | Aborts | `max_r50` | `LO` (Hz) | `LO_nostd` (Hz) | `sSTD abl` (Hz) | `T_sel` | `pre_p4` | `p3_eneg` | `Rep GO` (Hz) | `Nov GO` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mg035_kd65` | `0.35` | `65.0` | `0/28` | `0.6894` | `+3.646` | `+1.562` | `+2.083` | `+0.455` | `0.802` | `0.000` | `+4.514` | `+8.203` |
| `mg035_kd72` | `0.35` | `72.0` | `0/28` | `0.8810` | `+4.514` | `+1.910` | `+2.604` | `+0.389` | `0.032` | `0.250` | `-0.738` | `+0.304` |
| `mg035_kd78` | `0.35` | `78.0` | `0/28` | `0.7212` | `+3.993` | `+1.736` | `+2.257` | `+0.440` | `0.250` | `0.000` | `+1.172` | `+3.212` |
| **`mg032_kd70`** | **`0.32`** | **`70.0`** | **`0/28`** | **`0.7402`** | `+1.736` | **`0.000`** | `+1.736` | **`+0.508`** | `0.656` | **`0.000`** | `+4.427` | `+7.856` |

4. **Matched `n = 20` spent-seed verification (`[16241..16260]` × `7` core conds = `140` trials each):**

| Metric | `mg035_kd65` (`mg=0.35, kd=65`) | **`mg032_kd70` (`mg=0.32, kd=70`, selected)** |
|---|---:|---:|
| Completed / Aborts | `140/140` / `0` | **`140/140` / `0`** |
| `max_r50` / `max_rate_hz` | `0.8769` / `14.97 Hz` | **`0.8321`** / `15.09 Hz` |
| `expch_lo_v1_ch` | `+4.514 Hz` (`17/20`, `p_sf = 3.05e-5`) | `+3.750 Hz` (`18/20`, `min = 0.000`, `p_sf = 7.63e-6`) |
| `expch_lo_v1_ch_nostd` | `+2.500 Hz` (`12/20`, `p_sf = 4.88e-4`) | **`+1.597 Hz`** (`12/20`, `p_sf = 0.00391`) |
| `expch_lo_sstd_ablation` | `+2.014 Hz` (`sd = 4.286`, `15/20`, `p_sf = 0.0546`) | **`+2.153 Hz` (`sd = 2.340`, `14/20`, `min = -0.694`, `p_sf = 3.05e-4`)** |
| `t_selectivity_aaab` | `+0.4785` (`20/20`, `p_sf = 1.91e-6`) | `+0.4628` (`20/20`, `p_sf = 1.91e-6`) |
| `aaab_pre_p4_yhat` / `max_p3_eneg` | `0.6297` / `0.2000` | `0.4777` / `0.2000` |
| `rep_go_pfc` | `+3.819 Hz` (`18/20`, `p_sf = 7.63e-6`) | `+2.361 Hz` (`11/20`, `p_sf = 0.00159`) |
| `nov_go_pfc` | `+6.241 Hz` (`18/20`, `p_sf = 3.24e-5`) | `+5.104 Hz` (`14/20`, `p_sf = 7.32e-4`) |

`mg032_kd70` was selected over the automated Phase-1 winner `mg035_kd65` because it lowers `NoSTD` LO inflation (`+2.500 → +1.597 Hz`), cuts `sSTD` ablation SD nearly in half (`4.286 → 2.340 Hz`, `p_sf = 0.0546 → 3.05e-4`), improves `max_r50` margin (`0.8769 → 0.8321`), and clears every core contrast at `p_sf <= 0.00159` — trading modest `GO` amplitude (`rep_go_pfc` `+2.361 Hz, 11/20` vs `+3.819 Hz, 18/20`; `nov_go_pfc` `+5.104 Hz, 14/20` vs `+6.241 Hz, 18/20`), whereas `mg035_kd65` missed `LR6-G2` (`p_sf = 0.0546`).

## 3. Qualification Gates (`LR6-G1..LR6-G6`, 100% Unchanged)

Identical to [`SPEC_LARGE_R6_EGM.md`](SPEC_LARGE_R6_EGM.md) §2 (`300` `dt = 0.1 ms` main trials + `30` `dt = 0.05 ms` trials on `[16411..16416]` = `330` total trials). Zero threshold relaxation; if any gate fails, the receipt is preserved immutably as `PARTIAL_NEGATIVE`.
