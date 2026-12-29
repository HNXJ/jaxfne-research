# Tier 1 Lite Rung 6 — `fixation fourglo` Pre-Execution Specification

**Author:** HN  
**Status:** `SEALED_PRE_EXECUTION` (pre-exec critic `af439ef2-a33c-4b23-b16f-d416baedb210`: `VERDICT: ACCEPT`, `95/100`)  
**Tier / Rung:** Tier 1 `Lite` (`V1, V4, PFC`; `N = 135`, `3` layers `S/M/D` × `(12 E + 3 PV)`, `dt = 0.1 ms`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`) · Rung 6 (`fixation fourglo`)  
**Engine authority:** `jaxfne==0.5.19`  
**Qualification seeds:** `LITE_R6_DEV_SEEDS_20 = [14321..14340]` (fresh, disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, locked confirmatory `[14127..14134]`, pilots `[14135..14138]`, R3 `[14141..14150]`, R4 `v1/v2` `[14151..14170]`, and R5 `v1–v9` `[14171..14320]`)  
**Refined-timestep cohort:** `LITE_R6_DEV_SEEDS_20[:6] = [14321..14326]` (`dt = 0.05 ms`)  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle stimulus/identity/slot/condition flags · continuous `state` carry with zero membrane resets across task epochs.

## 1. Objective & Principal Delta Over Frozen `Lite R4`

Extend the exact frozen `AdexEphNetwork("lite")` (`V1 -> V4 -> PFC`, `4` orthogonal channels `A=+x, B=-x, C=+y, D=-y`, `3` E neurons/channel/layer) to the omission-free 4-stimulus `{A, B, C, D}` sequence paradigm (`SPEC_FIXATION_FOURGLO_V1.md`) to test **SSA vs. Local Oddball vs. Global Oddball (Repeat & Novel-Identity)** dissociation with:

1. **Zero omissions:** `g_om_pA = 0.0`; `'X'`/`'_'` omitted tokens are rejected with `RuntimeError`.
2. **Strictly causal, `PFC(M)`-local 4-channel WTA context tracker (`dual_pe = True`, `mode = "xy"`):**
   - Filtered rate `r_pfc_f[m]` (`tau_r_ctx_s = 0.12 s`) over the 3 `PFC(M, E)` neurons of channel `m ∈ {0,1,2,3}`.
   - Lateral winner-take-all with noise margin: `y_abs = clip(max(0, r_pfc_f - 8.0) / 8.0, 0, 1)`, `y_tgt = clip(max(0, y_abs - second_max(y_abs) - 0.20), 0, 1)`.
   - Repeating-context onset accumulator (`env_decay = 0.85`, `onset_gain = 1.2`, `onset_lag_steps = 8` (`160 ms`), `tau_rep_s = 1.20 s`, `th_rep = 1.25`, `th_width = 0.25`, `phi = clip((c_rep - th_rep) / th_width, 0, 1)`; singleton-veto invariant `th_rep > onset_gain`).
   - Online slow Hebbian transition matrix `T_mat[m, n] ∈ [0, 1]` (`eta_T = 2.5`, `tau_T_s = 25.0 s`) with off-diagonal self-suppression `T_eff[m, m] = T[m, m] * max(0, 1 - max_{n != m} T[m, n])`.
   - WTA prediction readout & confidence gate:
     `y_raw = clip(phi @ T_eff, 0, 1)`, `y_sec = second_max(y_raw)`, `y_hat = clip(3.0 * max(0, y_raw - y_sec), 0, 1)`, `p_pred = clip((max(y_hat) - 0.08) / 0.25, 0, 1)`.
   - Competitive dual-sign prediction error with floored lateral-contrast presence `s_ch`:
     `r_sec_other[n] = max_{k != n} r_pfc_f[k]`,
     `s_ch = clip((r_pfc_f - r_sec_other - 1.5) / 3.0, 0, 1) * clip((r_pfc_f - 5.5) / 2.5, 0, 1)`,
     `s_other = sum(s_ch) - s_ch` (since `s_ch` is lateral-contrast gated, `sum(s_ch) <= 1` in practice; `e_prev` is clipped to `[0, 1]`),
     `e_pos = p_pred * max(0, y_tgt - y_hat)`,
     `e_neg = p_pred * s_other * y_hat`,
     `e_prev = clip(e_pos + e_neg, 0, 1)`.
   - Axis-paired symmetric `PFC(S)` coincidence-gated injection (`mode = "xy"`, `g_ctx_pA = 480.0 pA`, `g_fb = 0.0` — feedforward-safe; avoids Stage 5 `V4(S)->PFC(M)` runaway burst loop):
     `ex_drv = min(1, e_prev[0] + e_prev[1]) -> PFC(S, E, ch ∈ {0,1})`,
     `ey_drv = min(1, e_prev[2] + e_prev[3]) -> PFC(S, E, ch ∈ {2,3})`.
3. **Frozen `sSTD` & foveal gaze relay:** Exact `LiteR3`/`LiteR4` `sSTD` (`u_dep = 1.20`, `tau_fast_s = 0.10 s`, `tau_rec_s = 4.5 s`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`) and `w_scale` on `E->E` edges; `stim_pA = 220.0 pA` on `V1(M, E)` target channel.

### `LiteR4Params -> LiteR6Params` Delta Table

| Parameter | `LiteR4Params` | `LiteR6Params` | Rationale |
|---|---:|---:|---|
| Orthogonal channels | `2` (`6` E/ch) | `4` (`3` E/ch) | Four-stimulus `{A, B, C, D}` paradigm |
| `tau_r_ctx_s` | `0.08 s` | `0.12 s` | Lower 3-neuron `PFC(M)` shot-noise floor |
| `r_ctx_base_hz` | `10.0 Hz` | `8.0 Hz` | Retain adapted `P3` `A` signal under `sSTD` |
| `margin` (WTA) | `0.0` | `0.20` | Suppress `NoStim` spontaneous false alarms |
| `onset_gain` | `1.4` | `1.2` | Paired with `th_rep = 1.25` singleton veto |
| `tau_rep_s` | `0.85 s` | `1.20 s` | Accumulate across `P1–P3` repetitions |
| `th_rep` | `1.15` | `1.25` | Strictly above `onset_gain` (`1.25 > 1.2`) |
| `eta_T` | `6.0` | `2.5` | Slow consolidation across 4 hab sequences |
| `tau_T_s` | `8.0 s` | `25.0 s` | Prevent mid-probe memory erasure |
| `dual_pe` / WTA `y_hat` | `False` / linear | `True` / `3*(y_raw - y_sec)` | Zero off-target `e_neg`; detect `AAAA` & `AAAC` |
| `p_pred` `(thr, width)` | none | `(0.08, 0.25)` | Clean confidence gating (`0` on `NoStim`) |
| `s_ch` `(c_thr/w, r_thr/w)` | none | `(1.5/3.0, 5.5/2.5)` | Competitive mismatch with rebound floor |
| `g_ctx_pA` (`mode="xy"`) | `640.0 pA` | `480.0 pA` | Zero-abort 4-channel operating point |
| `g_fb` | `0.25` | `0.0` | Feedforward-safe; avoids Stage 5 burst loop |
| `g_om_pA` | `0.0` | `0.0` | Strict zero-omission invariant |

All frozen parameters come directly from the closed-loop `F1_480` pilot on reserved seeds `[14135..14138]` (`0/60` aborts, `max_r_50 = 0.742`). Qualification seeds `[14321..14340]` have never been executed.

### Readout Pool & Metric Definitions
- **`evoked_window`:** active steps `[805..813)` (`[0, 160) ms` post probe `P4` onset at `t = 805`).
- **`V1_ch`:** mean firing rate (`Hz`) over `evoked_window` across `net.pool_mask("V1", exc=True, channel=p4_ch)` (`9` `V1(E)` neurons of the trial's `P4` stimulus channel). Note: `AAAB_std` stimulates `B` (`ch=1`) whereas `AAAA_rep_go` stimulates `A` (`ch=0`), so `AAAB_std - AAAA_rep_go` does not hold physical channel constant; `DCBA_ms - AAAA_rep_go` (`pure_ssa`) is physically matched on `P4 = A` (`ch=0`).
- **`V1` / `PFC`:** mean firing rate (`Hz`) over `evoked_window` across all `36` `E` neurons in `V1` / `PFC` (`net.pool_mask(area, exc=True)`). **`PFC(S)`:** mean over `12` `PFC(S, E)` neurons.
- **`ev`:** dict `{area: mean_Hz}` over `evoked_window` for `V1, V4, PFC`.
- **`err`:** mean radial gaze error `r` (normalized arena units) across all active steps.
- **`max_r_50`:** maximum radial gaze error `r` across active steps `t >= 50` (acquisition grace excluded; `< 1.0` = stays inside target disk).
- **`T_mat`:** read out at end of trial (`t = n_active_steps = 830`).
- **`NoStim` prediction/error summaries:** `mean_{t in evoked_window} max_m y_hat[t, m]` and `mean_{t in evoked_window} sum_m e_prev[t, m]`.

## 2. Paradigm & Conditions (`15` conditions × `20` seeds = `300` `dt=0.1 ms` trials)

Sequences use `4` habituation sequences + `1` probe sequence (`seq_start_step = 150`, `soa_steps = 25` (`0.50 s`), `stim_dur_steps = 5` (`0.10 s`), `seq_period_steps = 145` (`2.90 s`), `tail_steps = 25`, `evoked_window = [805..813)` = `[0, 160) ms` post probe `P4`).

| Condition | Habituation | Probe | `alpha` | `stim_pA` | `u_dep` | `g_ctx_pA` | Role |
|---|---|---|---:|---:|---:|---:|---|
| `AAAB_std` | `AAAB × 4` | `AAAB` | `0.02` | `220.0` | `1.20` | `480.0` | Expected-change standard |
| `AAAA_rep_go` | `AAAB × 4` | `AAAA` | `0.02` | `220.0` | `1.20` | `480.0` | Global repeat oddball |
| `AAAC_nov_go` | `AAAB × 4` | `AAAC` | `0.02` | `220.0` | `1.20` | `480.0` | Novel-identity global oddball |
| `DCBA_ms` | `ABCD,BADC,CDAB,BCDA` | `DCBA` | `0.02` | `220.0` | `1.20` | `480.0` | Many-standards control (probe `P4 = A`) |
| `DCAB_ms` | `ABCD,BADC,CDAB,BCDA` | `DCAB` | `0.02` | `220.0` | `1.20` | `480.0` | Many-standards control (probe `P4 = B`) |
| `DBAC_ms` | `ABCD,BADC,CDAB,BCDA` | `DBAC` | `0.02` | `220.0` | `1.20` | `480.0` | Many-standards control (probe `P4 = C`) |
| `NoSTD_AAAA_rep_go` | `AAAB × 4` | `AAAA` | `0.02` | `220.0` | `0.0` | `480.0` | `sSTD` ablation (repeat GO) |
| `NoSTD_DCBA_ms` | `ABCD,BADC,CDAB,BCDA` | `DCBA` | `0.02` | `220.0` | `0.0` | `480.0` | `sSTD` ablation (many-standards) |
| `NoSTD_AAAB_std` | `AAAB × 4` | `AAAB` | `0.02` | `220.0` | `0.0` | `480.0` | `sSTD` ablation (standard) |
| `NoCtx_AAAA_rep_go` | `AAAB × 4` | `AAAA` | `0.02` | `220.0` | `1.20` | `0.0` | Context ablation (repeat GO) |
| `NoCtx_AAAC_nov_go` | `AAAB × 4` | `AAAC` | `0.02` | `220.0` | `1.20` | `0.0` | Context ablation (novel GO) |
| `NoCtx_AAAB_std` | `AAAB × 4` | `AAAB` | `0.02` | `220.0` | `1.20` | `0.0` | Context ablation (standard) |
| `NoStim` | `AAAB × 4` | `AAAB` | `0.02` | `0.0` | `1.20` | `480.0` | Spontaneous null control |
| `Alpha0_AAAB_std` | `AAAB × 4` | `AAAB` | `0.0` | `220.0` | `1.20` | `480.0` | Ephaptic ablation (standard) |
| `Alpha0_AAAC_nov_go` | `AAAB × 4` | `AAAC` | `0.0` | `220.0` | `1.20` | `480.0` | Ephaptic ablation (novel GO) |

`dt = 0.05 ms` subset (`n = 6`, `[14321..14326]`): `AAAB_std`, `AAAA_rep_go`, `AAAC_nov_go`, `DCBA_ms`, `NoStim` (`30` trials). Total: **`330` trials**.

## 3. Noncompensatory Acceptance Gates (`R6-G1..R6-G6`)

Statistical test: **exact paired two-sided sign-flip test** (`_exact_sign_flip_p`, `n = 20`, `2^20 = 1,048,576` permutations). Every directional gate requires **both** positive mean difference **and** `p_sf < 0.05` (unadjusted per noncompensatory gate). In addition, **Holm-Bonferroni adjusted `p_holm` (`m = 4`)** is reported verbatim for the four primary contrasts mapped from `SPEC_FIXATION_FOURGLO_V1.md`.

### Mapping to `SPEC_FIXATION_FOURGLO_V1.md` Primary Contrasts

| `SPEC_FIXATION_FOURGLO_V1.md` contrast | Sign / R6 implementation | Status in R6 |
|---|---|---|
| `1. pure_ssa_V1_AAAA_minus_ABCD` | `-V1_ch(DCBA_ms - AAAA_rep_go)` (positive `DCBA_ms - AAAA_rep_go` = suppression of repeated `A`; physically matched `P4 = A`) | Reported diagnostic + `NoSTD_DCBA_ms` ablation + `p_holm` (`m=4`) |
| `2. expected_change_LO_V1_AAAB_minus_ABCD` | `V1(AAAB_std - DCAB_ms)` (physically matched `P4 = B`) | Reported diagnostic + `p_holm` (`m=4`); `R6-G2` gates `V1_ch(AAAB_std - AAAA_rep_go)` |
| `3. global_repeat_GO_PFC_AAAA_minus_AAAB` | `PFC(AAAA_rep_go - AAAB_std)` | Gated in `R6-G4` (`p_sf < 0.05` + `NoCtx` ablation) + `p_holm` (`m=4`) |
| `4. novel_identity_GO_PFC_AAAC_minus_AAAB` | `PFC(AAAC_nov_go - AAAB_std)` | Gated in `R6-G4` (`p_sf < 0.05` + `NoCtx` ablation) + `p_holm` (`m=4`) |

Every gate below must evaluate `True` individually; no waivers or retrospective relaxations.

- **`R6-G1` (Closure, Determinism & Zero-Omission Firewall):**
  - `zero_omissions_verified == True` and `empirical_omission_data_accessed == False`.
  - `300/300` `dt = 0.1 ms` trials complete with `0` aborts, `max_r_50 < 1.0`, `max_cell_rate_hz < 40.0`.
  - Exact repeat-run determinism on seed `14321` (`AAAB_std`): `max_abs_diff == 0.0` on `T_mat`, `yhat_trace`, `ev`, and `err`.
- **`R6-G2` (4-Stimulus Adaptation / Local Oddball & `sSTD` Necessity):**
  - `V1_ch(AAAB_std - AAAA_rep_go) > 0` (mean `> 0`, two-sided `p_sf < 0.05`).
  - `sSTD` ablation reduces `V1_ch(AAAB_std - AAAA_rep_go)` (`Full - NoSTD > 0`, two-sided `p_sf < 0.05`).
  - Secondary diagnostics (reported verbatim, not gated): `pure_ssa = V1_ch(DCBA_ms - AAAA_rep_go)` and its `sSTD` ablation `(Full - NoSTD)` using `NoSTD_DCBA_ms` & `NoSTD_AAAA_rep_go`, plus `V1(AAAB_std - DCAB_ms)`.
- **`R6-G3` (Context Selectivity & Spontaneous Null):**
  - `AAAB_std`: `T[A, B] - mean(T[A, {A,C,D}]) > 0` at `t = 830` (two-sided `p_sf < 0.05`).
  - `AAAB_std T[A, B] - NoStim T[A, B] > 0` at `t = 830` (two-sided `p_sf < 0.05`).
  - `NoStim` false prediction ceiling over `evoked_window = [805..813)`: `mean_{t} max_m y_hat[t, m] < 0.05` and `mean_{t} sum_m e_prev[t, m] < 0.05`.
- **`R6-G4` (Global Oddball Dissociation & Context Necessity):**
  - `Rep GO`: `PFC(AAAA_rep_go - AAAB_std) > 0` (two-sided `p_sf < 0.05`) AND `(Full - NoCtx)` for `PFC(AAAA_rep_go - AAAB_std) > 0` (two-sided `p_sf < 0.05`).
  - `Nov GO`: `PFC(AAAC_nov_go - AAAB_std) > 0` (two-sided `p_sf < 0.05`) AND `(Full - NoCtx)` for `PFC(AAAC_nov_go - AAAB_std) > 0` (two-sided `p_sf < 0.05`).
  - Secondary diagnostics (reported verbatim, not gated): `PFC(AAAC_nov_go - DBAC_ms)` and `PFC(S)` layer-specific contrasts.
- **`R6-G5` (Timestep Robustness, `dt = 0.05 ms`, `n = 6`, `[14321..14326]`):**
  - `30/30` trials complete with `0` aborts, `max_cell_rate_hz < 40.0`.
  - Mean `T[A, B] - mean(T[A, {A,C,D}]) > 0` at `t = 830` in `AAAB_std`.
  - `NoStim` `mean_{t in evoked_window} max_m y_hat[t, m] < 0.05`.
- **`R6-G6` (Ephaptic Audit & Visualization Contract):**
  - `Alpha0` ablation measured and reported verbatim for `AAAB_std` and `AAAC_nov_go` (no directional pass requirement; `Alpha0_AAAA_rep_go` omitted intentionally to keep the 15-condition budget aligned with `AAAB_std`/`AAAC_nov_go`).
  - All four visualizations generated and visually inspected:
    - `V0`: `docs/subprojects/omission-techtree/figures/lite_r6_v0_schematic.png`
    - `V1`: `docs/subprojects/omission-techtree/figures/lite_r6_v1_spont_raster.png`
    - `V2`: `docs/subprojects/omission-techtree/figures/lite_r6_v2_closed_loop.png`
    - `V3`: `docs/subprojects/omission-techtree/figures/lite_r6_v3_atlas.png`

## 4. Non-Goals & Preserved Negative Boundaries
- Does not claim biological validation or omittable-stimulus transfer (omissions are strictly excluded from R6).
- Does not require `g_fb > 0` (Stage 5 pilot proved `g_fb = 0.25` creates a runaway burst loop in 4-channel `V4(S)->PFC(M)`).
- Preserves any failing qualification lineage receipt verbatim (`passed = false`) without overwriting or relaxing gates.

## 5. Lineage `v2` Addendum (Preserved `v1` Failure & Fresh Disjoint Seeds `[14341..14360]`)

- **Preserved `v1` negative receipt:** `works/fixation-oglo/data/techtree_lite_r6_fourglo_v1.json` (`LITE_R6_DEV_SEEDS_20 = [14321..14340]`, `passed = false`, `3/6` gates True; `R6-G3`, `R6-G5`, `R6-G6` True; `R6-G1`, `R6-G2`, `R6-G4` False).
  - All `260/260` non-`NoSTD` trials completed with `0` aborts; all `14` aborts (`12` incomplete trials) occurred solely inside unmatched `NoSTD_AAAA_rep_go` / `NoSTD_AAAB_std` (`T_row0 = [0.986, 0.934]`).
  - `pure_ssa_v1_ch = +3.368 Hz (p_holm = 0.00757)`, `expch_lo_v1_ch = +1.979 Hz (p = 0.0222)`, `nov_go_pfc = +1.415 Hz (p_holm = 0.0141, ablation p = 0.0283)`.
  - `rep_go_pfc = +0.286 Hz (p = 0.398)` missed because `e_neg = p_pred * s_other * y_hat` was quadratic in `y_hat` (`p_pred * y_hat`).
- **Fresh disjoint `v2` seeds:** `LITE_R6_V2_DEV_SEEDS_20 = [14341..14360]` (`dt = 0.05 ms` cohort `[14341..14346]`), disjoint from `v1` (`[14321..14340]`), R1–R5 (`[14101..14320]`), pilots (`[14135..14138]`), and locked confirmatory (`[14127..14134]`).
- **Exact `v1 -> v2` deltas (all other parameters and ALL `R6-G1..R6-G6` thresholds unchanged):**
  1. **Conductance-matched `Static-STD` ablation (`x_static_nostd = 0.80`):** when `u_dep = 0.0` (`NoSTD_*` conditions), replace `x_syn = 1.0` with static `x_static = 0.80` (`i_ext[mask] += 0.80 * stim_pA`, `E->E w_scale = 0.5 + 0.5 * 0.80 = 0.90`). Preserves strictly zero history-dependent adaptation at the matched operating point.
  2. **Direction-normalized linear `e_neg`:** `y_hat_dir = y_hat / max(y_hat)` (zero if `max(y_hat) <= 1e-6`), `e_neg = p_pred * s_other * y_hat_dir`, putting negative PE on the same linear `p_pred` scale as `e_pos`.
  3. **`eta_T`: `2.5 -> 3.0`** (with `tau_T_s = 25.0 s` unchanged), validated on reserved pilot seeds `[14135..14138]` (`V2_eta30`: `ab = 0 {}`, `max_r_50 = 0.887`, `NoStim yh_max = 0.0144, e_sum = 0.0000`, `e_sum: AAAB = 0.1237, AAAA = 0.2890, AAAC = 0.3503`, `Rep GO = +1.91 Hz [S=+3.12, NoCtx=-1.17]`, `Nov GO = +4.30 Hz [S=+6.51, NoCtx=-0.13]`, `Pure SSA V1_ch = +2.26 Hz`).
- **Unchanged gates:** `R6-G1..R6-G6` and Holm-Bonferroni (`m = 4`) criteria remain 100% identical to `v1` (zero waivers, zero relaxations). `v2` receipt will be written to `works/fixation-oglo/data/techtree_lite_r6_fourglo_v2.json` without overwriting `v1`.

## 6. Lineage `v3` Addendum (Preserved `v1`–`v2` Failures & Fresh Disjoint Seeds `[14361..14380]`)

- **Preserved `v2` negative receipt:** `works/fixation-oglo/data/techtree_lite_r6_fourglo_v2.json` (`LITE_R6_V2_DEV_SEEDS_20 = [14341..14360]`, `passed = false`, `3/6` gates True; `R6-G3`, `R6-G5`, `R6-G6` True; `R6-G1`, `R6-G2`, `R6-G4` False).
  - `285/300` `dt = 0.1 ms` trials completed (`15` incomplete, `19` aborts, `max_r50_01 = 0.9993`); `dt = 0.05 ms` passed `30/30, 0` aborts (`max_rate = 14.41 Hz`).
  - `AAAB_std T_row0 = [0.151, 0.327, 0.149, 0.155]` (`7.8×` ephaptic amplification vs `Alpha0` `0.042`), while `NoSTD_AAAA_rep_go T_row0 = [0.736, 0.876]` showed `x_static_nostd = 0.80` remained too high relative to the repeated-`A` adapted channel.
- **Fresh disjoint `v3` seeds:** `LITE_R6_V3_DEV_SEEDS_20 = [14361..14380]` (`dt = 0.05 ms` cohort `[14361..14366]`), strictly inside Lite `[14100..14899]` and disjoint from `v1` (`[14321..14340]`), `v2` (`[14341..14360]`), R1–R5 (`[14101..14320]`), pilots (`[14135..14138]`), and locked confirmatory ranges (`[14127..14134]`).
- **Exact `v2 -> v3` deltas (all other parameters and ALL `R6-G1..R6-G6` thresholds unchanged; linear `y_hat_dir` retained):**
  1. **`g_ctx_pA`: `480.0 -> 360.0 pA`** (`mode = "xy"`, `g_fb = 0.0`).
  2. **`eta_T`: `3.0 -> 2.5`** (`tau_T_s = 25.0 s`).
  3. **`x_static_nostd`: `0.80 -> 0.65`** (`E->E w_scale = 0.5 + 0.5 * 0.65 = 0.825`).
  - Validated on reserved pilot seeds `[14135..14138]` (`V3_g360_e25`: `ab = 0 {}`, `max_r_50 = 0.780`, `NoStim yh_max = 0.0000, e_sum = 0.0000`, `NoSTD_AB T_row0 = [0.096, 0.103, 0.061, 0.048]`, `e_sum: AAAB = 0.0574, AAAA = 0.0944, AAAC = 0.1145`, `Pure SSA V1_ch = +5.38 Hz [NoSTD=-0.87]`, `ExpCh LO V1_ch = +4.17 Hz [NoSTD=-1.35]`, `Rep GO = +0.22 Hz [S=+0.65, NoCtx=-1.17]`, `Nov GO = +1.56 Hz [S=+1.95, NoCtx=-0.13]`).
- **Observability improvement (non-gating):** `receipt["closure"]` records `aborts_by_cond` and `incomplete_by_cond`, and `_pair_contrast` returns `p_sf_two_sided = NaN` if any paired difference is non-finite.
- **Unchanged gates:** `R6-G1..R6-G6` and Holm-Bonferroni (`m = 4`) criteria remain 100% identical to `v1` and `v2` (zero waivers, zero relaxations). `v3` writes to `works/fixation-oglo/data/techtree_lite_r6_fourglo_v3.json`.

## 7. Lineage `v4` Addendum (Endogenous Event-Gated Memory & Fresh Disjoint Seeds `[14401..14420]`)

- **Preserved `v3` negative receipt:** `works/fixation-oglo/data/techtree_lite_r6_fourglo_v3.json` (`LITE_R6_V3_DEV_SEEDS_20 = [14361..14380]`, `passed = false`, `4/6` gates True; `R6-G1`, `R6-G3`, `R6-G5`, `R6-G6` True; `R6-G2`, `R6-G4` False; `300/300`, `0` aborts).
- **Pre-freeze diagnostic provenance:**
  - Fundaid `HYBRID_DIAGNOSTIC` (`[14381..14392]`, `SYNTHESIS_LITE_R6_FUNDAID.md`) + 4-confounder open-loop factorization (`[14135..14138]`, `g_ctx_pA = 0.0`) established that evoked peaks are preserved identically `V1(S) → PFC(M)` (`14.06, 17.19, 12.50, 17.19 Hz`) while the all-to-all `w_nS = 12.0` relay amplifies spontaneous synchronous burst variance (`NS_sd: 6.91 → 14.37 Hz`, `NS_p95: 16.67 → 50.00 Hz`).
  - EGM development (`DESIGN_LITE_R6_EGM.md`, `jomission/omission_techtree/lite_r6_egm.py`) passed:
    - `120/120`, `0` aborts on `[14393..14400]` (`NS_yh = 0.0000`, `NS_e = 0.0000`, `preP4 = 0.535`, `T_sel = +0.451 p=0.00781 8/8`, `Rep GO = +2.496 [+3.668 abl p=0.02344]`, `Nov GO = +5.751 p=0.03125 [+5.425 abl p=0.03906]`, `Pure SSA = +2.517 p=0.0781`).
    - `64/64`, `0` aborts across all 4 closed-loop anti-memorization controls on `[14135..14138]` (`SOA_040`, `SOA_060`, `GAP_JITTER`, `ORDER_BBBA`).
- **Fresh disjoint `v4` qualification seeds:** `LITE_R6_V4_DEV_SEEDS_20 = [14401..14420]` (`dt = 0.05 ms` cohort `[14401..14406]`), strictly disjoint from `R1–R5` (`[14101..14320]`), locked confirmatory (`[14127..14134]`), pilots (`[14135..14138]`), `v1–v3` (`[14321..14380]`), Fundaid (`[14381..14392]`), and EGM dev check (`[14393..14400]`).
- **Exact frozen `v4` mechanism & parameters (`EGMParams`, `adexeph_tfne.py` unchanged):**
  - Context afferent: `ctx_source = "v1_m"` (zero-oracle `V1(M, E)` channel firing rates; `tau_r_ctx_s = 0.08 s`, `r_ctx_base_hz = 8.0`, `y_norm_hz = 8.0`, `wta_margin = 0.20`).
  - Unitary refractory onset event: `env_decay = 0.85`, `evt_thr = 0.32`, `ref_steps = 10` (`200 ms`), `onset_lag_steps = 12` (`240 ms`).
  - Event-gated repetition state: `tau_seq_s = 0.50 s`, `g_thr = 0.20`, `g_width = 0.08`, `tau_hold_s = 4.0 s`, `tau_gap_s = 0.08 s`, `k_sw = 2.0`, `c_rep_max = 4.0`, `th_rep = 2.20`, `th_width = 0.25`.
  - Transition memory & comparator (unchanged from `v3`): `eta_T = 2.5`, `tau_T_s = 25.0 s`, `yhat_wta_gain = 3.0`, `p_pred_thr = 0.08`, `p_pred_width = 0.25`, `s_ch_contrast_thr = 1.5`, `s_ch_contrast_width = 3.0`, `s_ch_rate_thr_hz = 5.5`, `s_ch_rate_width_hz = 2.5`.
  - Electrical operating point: `x_static_nostd = 0.65`, `g_ctx_pA = 240.0 pA` (`mode = "xy"` into `PFC(S)`), `g_fb = 0.0`, `g_om_pA = 0.0`.
- **Unchanged gates & outputs:** `R6-G1..R6-G6` and Holm-Bonferroni (`m = 4`) criteria are **100% identical** to `v1–v3` (zero waivers, zero relaxations). Receipt: `works/fixation-oglo/data/techtree_lite_r6_fourglo_v4.json`. Figures (preserving `v3` PNGs): `docs/subprojects/omission-techtree/figures/lite_r6_v4_v{0_schematic,1_spont_raster,2_closed_loop,3_atlas}.png`.
- **Pre-execution critic (`v4`):** `2196b107-db34-46a3-88e7-285ef9ac5556`: `VERDICT: ACCEPT`, `96/100` (zero P0/P1; P2 hygiene items resolved before seal).
- **Fail-closed authorization:** requires `--owner-authorized-v4` (`owner_authorized_v4=True`). No post-hoc retuning if any gate fails; `R7` remains `LOCKED` unless all `6/6` gates evaluate `True`.
- **Single-shot qualification result (`QUALIFIED`, `6/6 PASS`, zero waivers):**
  - Pre-execution freeze SHA: `09059061380f7d6ea0b06ae920d49a624acb79cd`
  - Receipt: `works/fixation-oglo/data/techtree_lite_r6_fourglo_v4.json` (`sha256: 3f009a30018cd3b9b302e613c986de48f708f3ee19df2cc65aa074c1907d876f`, `891.3 s`, `passed = true`)
  - Gates: `R6-G1 = True`, `R6-G2 = True`, `R6-G3 = True`, `R6-G4 = True`, `R6-G5 = True`, `R6-G6 = True`
  - Closure: `300/300` (`0` aborts, `max_r50 = 0.835`, `max_rate = 14.68 Hz`, `repeat_diff = 0.0`), `NS_yh = 0.0`, `NS_e = 0.0`, `pre_p4_yhat = 0.650`, `max_p3_eneg = 0.100`, `dt = 0.05 ms` `30/30` (`0` aborts, `max_rate = 14.39 Hz`, `T_sel = +0.471`, `NS_yh = 0.0`).
  - Contrasts (`n = 20`, exact paired two-sided sign-flip): `ExpCh LO V1_ch = +4.340 Hz (p=6.48e-5, 18/20; sSTD abl = +4.063 Hz, p=1.35e-4, 18/20)`, `Pure SSA V1_ch = +2.118 Hz (p=0.0292, p_holm=0.0585, 14/20)`, `ExpCh LO V1 matched = -0.382 Hz (p=0.305, p_holm=0.305)`, `T_sel = +0.483 (p=1.91e-6, 20/20)`, `T_vs_NoStim = +0.493 (p=1.91e-6, 20/20)`, `Rep GO PFC = +2.387 Hz (p=0.000732, p_holm=0.00220, 13/20; ctx abl = +2.205 Hz, p=0.0158, 14/20)`, `Nov GO PFC = +5.903 Hz (p=0.000114, p_holm=0.000458, 15/20; ctx abl = +4.861 Hz, p=0.000248, 16/20)`.
  - Visualizations: `docs/subprojects/omission-techtree/figures/lite_r6_v4_v{0_schematic,1_spont_raster,2_closed_loop,3_atlas}.png` (visually inspected).
  - Historical `v1–v3` negative receipts remain preserved verbatim. `R7` (`fixation dms`) is eligible to begin once post-execution audit is pushed.
