# Synthesis: Tier 1 `Lite` — Rung 4 (`fixation glo`)

**Date:** 2026-12-28  
**Author:** HN  
**Status:** `QUALIFIED` (`v2`: `10/10` gate keys `True` on fresh disjoint seeds `[14161..14170]`, zero gate relaxations; independent non-writer critic `88011583` returned **`VERDICT: ACCEPT`, 93/100** — `P0: none`, `P1` cross-path parity test & 2 `P2` stale comments resolved — Lite Rung 5 `fixation oglo` unlocked)  
**Parent baseline:** `origin/dev@cbdc030f` (Lite Rung 3 `QUALIFIED`, critic `ACCEPT` 95/100)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu` (`JAX_PLATFORMS=cpu`)  
**Accepted receipt (`v2`):** `works/fixation-oglo/data/techtree_lite_r4_glo_v2.json`  
**Preserved negative receipt (`v1`):** `works/fixation-oglo/data/techtree_lite_r4_glo_v1.json` (`8/9` sub-gates `True`, `R4-G4c = False`, preserved verbatim in §5)  
**Spec:** [`SPEC_LITE_R4_GLO.md`](SPEC_LITE_R4_GLO.md) (pre-execution critic `5e2882af`, `VERDICT: ACCEPT` 92/100; `v2` addendum §4)  
**Seeds:** `LITE_R4_V2_DEV_SEEDS_10 = [14161..14170]` (strictly disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, R3 `[14141..14150]`, R4 `v1` `[14151..14160]`, pilot `[14135, 14136]`, and locked confirmatory `[14127..14134]`)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/identity/slot/condition flags · continuous non-reset `state` carry · `w_scale` 100% frozen Lite R3

## 1. Gate Summary (`v2`: `6/6 PASS`, `10/10` gate keys `True`, `elapsed = 591.53 s`)

| Gate | Criterion | Observed (`v2`, `n = 10` seeds `[14161..14170]`) | Status |
|---|---|---|---|
| `R4-G1` | Frozen R3 parity, `psth_complete`, zero aborts & zero pre-`P4` leakage | `max|ΔV| = 0.0 mV`, `spike_diff = 0`, `r3_sstd_dv_mV = 0.0`, `r3_sstd_spike_diff = 0`, `eph_cross_area_edges = 0`, `all_psth_complete = True`, `total_aborts = 0`, `max_pre_p4_leak_hz = 0.0` | **PASS** |
| `R4-G2` | Physiological admissibility, bounds & `NoStim_Full` stationarity | `all_finite = True` (all arms), `max_cell_rate = 12.49 Hz`, `Full` rates `E ∈ [4.36, 5.63]`, `PV ∈ [7.42, 9.08] Hz`; `NoStim_Full` E drift `(-0.047, -0.006, -0.043) Hz`, `y_hat(P4) = [0.0003, 0.0009]` | **PASS** |
| `R4-G3` | Continuous `16.6 s` fixation preservation | `10/10` (`100%`) complete in every `Full` GLO arm (`err = 0.196–0.239`) & `NoStim_Full` (`10/10`, `err = 0.185`) | **PASS** |
| `R4-G4a` | Context prediction `y_hat` at onset step `805` | `AAAA = [0.673, 0.297]`, `AAAB = [0.213, 0.768]`; `Δy_hat_A = +0.460` (`10/10`, `p = 0.00195`), `Δy_hat_B = +0.470` (`10/10`, `p = 0.00195`) | **PASS** |
| `R4-G4b` | Local oddball (`LO`) in `V1` & `sSTD` necessity | `V1 LO_mean = +1.372 Hz` (`10/10`, `p = 0.00195`); `Full - NoSTD = +1.163 Hz` (`8/10`, `p = 0.02344`) | **PASS** |
| `R4-G4c` | Global oddball (`GO`) in `PFC` & contextual necessity | `PFC GO_mean = +2.752 Hz` (`10/10`, `p = 0.00195`), `GO_on_B = +3.108 Hz` (`9/10`, `p = 0.00391`); `Full - C0_NoCtx = +2.578 Hz` (`10/10`, `p = 0.00195`) | **PASS** |
| `R4-G4d` | Coincidence-gated surprise-current dissociation (`mean e_prev` over `[805..813)`) | `e_B(dev - std) = +0.211` (`10/10`, `p = 0.00195`), `e_A(dev - std) = +0.105` (`10/10`, `p = 0.00195`) | **PASS** |
| `R4-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | `dt = 0.05 ms` (`[14161..14163]`): `3/3` completed, `0` aborts, `max = 12.27 Hz`, `LO_V1 = +1.591 Hz`, `GO_PFC = +3.125 Hz`; repeat-run (`full/AAAA_dev`, `14161`) `max_rel_diff = 0.000000` | **PASS** |
| `R4-G6` | Visualization contract `V0–V3` | All 4 Okabe–Ito figures generated and visually inspected (§6) | **PASS** |

## 2. `2 × 2` GLO Conditions & Fixation (`Full`, `v2`, `n = 10`)

| Condition | Success | Mean Active Error (95% `t_9` CI) | `y_hat(805)` `[A, B]` | `e_prev` `[805..813)` `[A, B]` | Max Cell (Hz) |
|---|---:|---:|---:|---:|---:|
| `AAAA_std` (`LS/GS`) | `10/10` | `0.1964` (`[0.1650, 0.2277]`) | `[0.673, 0.297]` | `[0.021, 0.000]` | `12.49` |
| `AAAA_dev` (`LO/GO`) | `10/10` | `0.1964` (`[0.1655, 0.2274]`) | `[0.673, 0.297]` | `[0.000, 0.246]` | `12.39` |
| `AAAB_std` (`LO/GS`) | `10/10` | `0.2394` (`[0.2065, 0.2723]`) | `[0.213, 0.768]` | `[0.000, 0.035]` | `12.28` |
| `AAAB_dev` (`LS/GO`) | `10/10` | `0.2391` (`[0.2061, 0.2720]`) | `[0.213, 0.768]` | `[0.126, 0.000]` | `12.33` |
| `NoStim_Full` | `10/10` | `0.1845` | `[0.0003, 0.0009]` | — | — |

Trial-averaged `Full` area firing rates: `V1 E 4.36 / PV 9.08`, `V4 E 4.87 / PV 7.83`, `PFC E 5.63 / PV 7.42 Hz`.

## 3. Local vs Global Oddball Contrasts & Hierarchy × Oddball Interaction (`n = 10`)

| Area | `LO_mean` (Hz, 95% CI, `p_sf`) | `GO_mean` (Hz, 95% CI, `p_sf`) | `GO_on_A` (Hz, `p_sf`) | `GO_on_B` (Hz, `n_pos`, `p_sf`) |
|---|---:|---:|---:|---:|
| `V1` | `+1.372` (`[+0.800, +1.944]`, `p = 0.00195`) | `+0.451` (`[-0.092, +0.995]`, `p = 0.09961`) | `+0.382` (`p = 0.46094`) | `+0.521` (`8/10`, `p = 0.01953`) |
| `V4` | `+1.354` (`[+0.773, +1.935]`, `p = 0.00391`) | `+0.521` (`[-0.176, +1.218]`, `p = 0.17188`) | `+0.521` (`p = 0.43750`) | `+0.521` (`4/10`, `p = 0.12500`) |
| `PFC` | `+2.040` (`[+1.180, +2.900]`, `p = 0.00391`) | **`+2.752`** (`[+1.791, +3.712]`, **`p = 0.00195`**) | **`+2.396`** (`p = 0.00391`) | **`+3.108`** (`9/10`, **`p = 0.00391`**) |

- **Hierarchy × Oddball interaction** `(GO_mean(PFC) - GO_mean(V1)) - (LO_mean(PFC) - LO_mean(V1))`: **`+1.632 Hz`** (`95% CI [+0.732, +2.532]`, **`p = 0.00391`**).

## 4. Factorial Double Dissociation & Paired CRN Ephaptic Ablation (`n = 10`)

| Contrast | `Full` vs Ablation Mean (Hz) | Paired Diff (Hz) | 95% `t_9` CI | `n_pos` | `p_sf` |
|---|---:|---:|---:|---:|---:|
| `V1 LO_mean` (`Full - NoSTD`) | `+1.372` vs `+0.208` | **`+1.163`** | `[+0.210, +2.116]` | `8/10` | **`0.02344`** |
| `PFC GO_mean` (`Full - C0_NoCtx`) | `+2.752` vs `+0.174` | **`+2.578`** | `[+1.324, +3.832]` | `10/10` | **`0.00195`** |
| `V4 GO_mean` (`Full - NoFB`) | `+0.521` vs `+0.816` | `-0.295` | `[-1.504, +0.913]` | `5/10` | `0.58984` |
| `PFC GO_mean` (`Full - NoFB`) | `+2.752` vs `+3.238` | `-0.486` | `[-2.233, +1.261]` | `4/10` | `0.55273` |

- **Antagonistic `STD × Context` double dissociation:** Removing `sSTD` (`NoSTD`) collapses `V1 LO_mean` from `+1.372` to `+0.208 Hz` while *increasing* `PFC GO_mean` from `+2.752` to `+3.576 Hz`. Removing contextual memory (`C0_NoCtx`) collapses `PFC GO_mean` from `+2.752` to `+0.174 Hz` while leaving `V1 LO_mean` intact (`+1.432 Hz`).
- **Scope note on `NoFB`:** Top-down `V4(S)` feedback (`g_fb = 0.25`) produced no significant enhancement over `NoFB` in `V4` (`-0.295 Hz`, `p = 0.590`) or `PFC` (`-0.486 Hz`, `p = 0.553`), reflecting mild loop interference on `T` learning even at `g_fb = 0.25` — reported verbatim.
- **Scope note on `T[m, n]`:** Distinguishes `AAAA` vs `AAAB` (and `BAAA`, verified by `test_r4_hebbian_baaa_sequence_order_negative_control`) via sequence-order associative transition memory without requiring a slot clock. Arbitrary exact sequence lengths (`k = 3` vs `k = 4`) belong to Rung 6 (`fixation fourglo`).

### Paired CRN ephaptic ablation (`alpha = 0.02 - 0.0`, `n = 10`)

| Area | `GO_mean` diff (Hz) | `p_sf` | `LO_mean` diff (Hz) | `p_sf` |
|---|---:|---:|---:|---:|
| `V1` | `+0.035` | `0.97070` | `-0.590` | `0.07812` |
| `V4` | `+0.191` | `0.82812` | `-0.590` | `0.09375` |
| `PFC` | `-0.295` | `0.69922` | `-1.580` | `0.03320` |

`active_err` diff (`full/AAAA_dev`, `α = 0.02 - 0.0`): `+0.0232` (`95% CI [-0.0255, +0.0720]`, `p = 0.30273`). Lateral ephaptic coupling is null on `GO` amplitude and tracking error, with a modest drag on `PFC LO_mean` (`-1.580 Hz`, `p = 0.0332`).

## 5. Diagnostic Development Record (`P0–P7b` & Preserved Negative `v1`, Verbatim)

| Stage | Mechanism & Key Change | Observed Outcome | Root Cause / Next Move |
|---|---|---|---|
| `P0` | Raw `20 ms` `PFC(M)` spikes + linear `w_scale` gate (`[14135, 14136]`) | `ok=2/2, ab=0`, `yP4=[0.19,0.21]` vs `[0.19,0.20]` | Single spike in `6` neurons × `20 ms` = `8.33 Hz` shot noise crossed `r_ctx_base = 8.0`. Added `tau_r_ctx = 0.08 s` causal filter. |
| `P1` | `tau_r_ctx = 0.08 s` + `2`-stage trace | `NoStim yP4=[0.01,0.01]`, `phi4=[0.09,0.01,0.08,0.00]` | `20%` duty cycle (`100/500 ms`) kept `c1` too small (`0.09 < 0.15`). Scaled duty-cycle gains. |
| `P2` | Scaled `c1/c2` gains + linear `w_scale` (`g_ctx = 0.88`) | `W_ctx[c2_A]` reversed (`[0.29,0.03]` vs `[0.11,0.24]`), `GO_A PFC = -0.46` | `8.64 nS` vs `9.84 nS` on `12 nS` AMPA stayed saturated. |
| `P3` | Cubic `w_scale` gate (`power = 3.0`) | `ab = 1/2` in `AAAA_std`, `err = 0.32` | Attenuating shared `PFC(M→S)` broke X-axis gaze hold. Switched to keeping `w_scale` 100% frozen R3. |
| `P4/P4b` | Frozen `w_scale` + `W_ctx` regression + surprise current | `ok=2/2, ab=0`, `AAAA yP4=[0.44,0.08]` vs `AAAB [0.43,0.10]` | `c1_A` dominated `3:1` over `P4 = B`, washing out `c2_A`. |
| `P5–P5d` | Binary onset edge detector + `160 ms` lag | `NoStim = 0.00`, brittle `phi4` on `s=14136` | Binary threshold dropped pulses in `6`-neuron stochastic pool. |
| `P6/P6b` | Smooth continuous adapting onset (`gain * max(0, y_tgt - y_env)`) | `10/10` clean `phi4` (`8/8 [1,0]`, `2/2 NoStim [0,0]`); `cr3=1.43..2.01` overlapped `cr4=1.77..2.32` | Regression delta rule erased `W[A→B]` on `P3 = A`. Switched to Hebbian `T[m, n]` + lateral switch inhibition. |
| `P7/P7b` | `2 × 2` Hebbian `T[m, n]` (`y_norm = 8.0` vs `5.0`) | `P7`: `AAAA [0.79,0.18]`, `AAAB [0.15,0.78]`, `NoStim [0,0]`; `P7b` (`y_norm=5.0`) degraded `AAAA` to `[0.48,0.49]` | Kept `P7` `y_norm = 8.0` cleanly. |
| **`v1` (NEGATIVE)** | `g_ctx = 320.0`, `g_fb = 0.65`, seeds `[14151..14160]` (`techtree_lite_r4_glo_v1.json`) | **`8/9` sub-gates `True`; `R4-G4c = False`** (`PFC GO_m = +0.920, p = 0.00781`; `GO_B = +1.094, p = 0.0664`; `Full-C0 = +0.512, p = 0.246`) | Preserved verbatim. Strong `g_fb = 0.65` fed `V4→PFC` loop noise (`NoFB PFC GO_m = +1.328`). |
| **`v2` (ACCEPTED)** | `g_ctx = 640.0`, `g_fb = 0.25`, fresh seeds `[14161..14170]` (`techtree_lite_r4_glo_v2.json`) | **`10/10` gate keys `True`, `PFC GO_m = +2.752`, `GO_A = +2.396`, `GO_B = +3.108`, `Interac = +1.632 (p = 0.00391)`** | **`QUALIFIED` (critic `88011583` `ACCEPT 93/100`).** |

## 6. Visualization Contract (`V0–V3`, Visually Inspected)

- **V0:** [`figures/lite_r4_v0_schematic.png`](figures/lite_r4_v0_schematic.png) — Lite `AdexEph + sSTD + Hebbian T[m,n]` schematic (`g_ctx=640 pA`, `g_fb=0.25`, `0` oracle flags) with clean label clearance + Okabe–Ito ephaptic kernel (`0 cross-area / 2346 pairs`).
- **V1:** [`figures/lite_r4_v1_spont_raster.png`](figures/lite_r4_v1_spont_raster.png) — 1.0 s spontaneous raster (`alpha = 0.02`, `seed = 14161`, `max = 13.0 Hz`, `v_corr = 0.1986`).
- **V2:** [`figures/lite_r4_v2_closed_loop.png`](figures/lite_r4_v2_closed_loop.png) — Continuous `16.6 s` closed-loop GLO hold (`r < 1.0`, `0` aborts), showing `y_hat` and `T[m, n]` cleanly diverging between `AAAA_std` and `AAAB_std`.
- **V3:** [`figures/lite_r4_v3_atlas.png`](figures/lite_r4_v3_atlas.png) — 10-seed summary atlas: Panel A (`y_hat` reversal at step `805`), Panel B (`LO` vs `GO` & `GO_on_B` hierarchy across `V1/V4/PFC`), Panel C (factorial `NoSTD` vs `C0_NoCtx` double dissociation).
