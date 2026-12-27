# Synthesis: Tier 1 `Lite` — Rung 1 (`fixation task`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `QUALIFIED` (6/6 unrelaxed gates `True`; independent non-writer critic `77045e30` returned **`VERDICT: ACCEPT`, 93/100**, zero `P0`/`P1` blockers — Lite Rung 2 `fixation flash` unlocked)  
**Engine:** `jaxfne==0.5.19`, `jax==0.10.2`, backend `cpu` (`JAX_PLATFORMS=cpu`)  
**Receipt:** `works/fixation-oglo/data/techtree_lite_r1_fixation_v1.json`  
**Spec:** [`SPEC_LITE_R1_FIXATION.md`](SPEC_LITE_R1_FIXATION.md)  
**Seeds:** `LITE_R1_DEV_SEEDS_10 = [14101..14110]` (disjoint dev namespace `[14100..14899]`; confirmatory `[14127..14134]` locked and untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle velocity/state flags · continuous non-reset `state` carry across `ITI → ACQUISITION → ACTIVE (1.0 s)`

## 1. Gate Summary (`6/6 PASS`, `elapsed = 26.31 s`)

| Gate | Criterion | Observed | Status |
|---|---|---|---|
| `R1-G1` | Triple exact CPU bitwise parity (`jitted(0.0) == native(0.0) == simulate_adex`, `jitted(0.02) == native(0.02)`, chunked `2×100 == 200`) + ephaptic isolation | `max|ΔV| = 0.0 mV`, `spike_diff = 0`, `eph_cross_area_edges = 0` (`2346` within-column pairs) | **PASS** |
| `R1-G2` | Physiological admissibility (all 3 areas × `E/PV`, `n = 10`, `alpha = 0.02`) | `all_finite = True`, `max_cell_rate = 14.69 Hz (< 80 Hz)`; all area means in `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz` (see §2) | **PASS** |
| `R1-G3` | Autonomous closed-loop fixation (`n = 10`, `AdexEph_alpha002`) | `10/10` (`100% >= 90%`), `mean_active_error = 0.4733 (< 0.50)`, beats `ZeroAction` (`10/10`, `p = 0.001953125`) and `ShuffledCase2` (`10/10`, `p = 0.001953125`) | **PASS** |
| `R1-G4` | Paired CRN ephaptic ablation (`alpha = 0.02 - 0.0`, `n = 10`) | Recorded verbatim with 95% `t_9` CIs and exact `2^10 = 1,024` sign-flip `p` (see §3) | **PASS** |
| `R1-G5` | Timestep robustness (`dt = 0.05 ms`) & repeat-run determinism (`seed = 14101`) | `dt = 0.05 ms`: `completed = True`, `err = 0.4020`, `max_cell_rate = 13.28 Hz`, `all_finite = True`; repeat-run `max_rel_diff = 0.000000 (<= 0.01)` | **PASS** |
| `R1-G6` | Visualization contract `V0–V3` | All 4 PNG figures generated and visually inspected (see §5) | **PASS** |

## 2. Closed-Loop Arms & Physiological Rates (`n = 10` seeds `[14101..14110]`)

### Closed-loop FixationBoat arms

| Arm | Success | Mean Active Error | SD | 95% `t_9` CI | Min / Max | Mean Final Radius |
|---|---:|---:|---:|---:|---:|---:|
| `AdexEph_alpha002` (primary) | `10/10` (`100%`) | `0.4733` | `0.0906` | `[0.4085, 0.5381]` | `0.3674 / 0.6160` | `0.1365` |
| `AdexEph_alpha000` (ablation) | `10/10` (`100%`) | `0.3749` | `0.0431` | `[0.3441, 0.4057]` | `0.3271 / 0.4605` | `0.0703` |
| `Case2PD` (analytic ref) | `10/10` (`100%`) | `0.4173` | `0.0000` | `[0.4173, 0.4173]` | `0.4173 / 0.4173` | `0.0128` |
| `ZeroAction` (negative) | `0/10` (`0%`) | `3.5000` | `0.0000` | `[3.5000, 3.5000]` | `3.5000 / 3.5000` | `3.5000` |
| `ShuffledCase2` (adversarial) | `0/10` (`0%`) | `12.0156` | `1.3736` | `[11.0329, 12.9982]` | `10.1400 / 13.7169` | `11.8266` |

Note: while the 10-seed mean (`0.4733`) passes `R1-G3 (< 0.50)`, `4/10` individual seeds exceed `0.50` (`14101: 0.5122`, `14102: 0.6160`, `14108: 0.5701`, `14110: 0.5759`).

### Area-by-class firing rates (`AdexEph_alpha002`, `n = 10`, closed-loop trial)

| Area | Cell Class | Mean (Hz) | SD (Hz) | 95% `t_9` CI (Hz) | Min / Max (Hz) | Gate |
|---|---|---:|---:|---:|---:|---|
| `V1` | `E` | `5.46` | `0.17` | `[5.34, 5.58]` | `5.23 / 5.73` | `[1, 25]` PASS |
| `V1` | `PV` | `9.72` | `0.20` | `[9.57, 9.87]` | `9.40 / 10.12` | `[2, 50]` PASS |
| `V4` | `E` | `6.44` | `0.21` | `[6.29, 6.59]` | `6.16 / 6.75` | `[1, 25]` PASS |
| `V4` | `PV` | `7.80` | `0.31` | `[7.58, 8.02]` | `7.26 / 8.27` | `[2, 50]` PASS |
| `PFC` | `E` | `6.76` | `0.24` | `[6.59, 6.94]` | `6.45 / 7.08` | `[1, 25]` PASS |
| `PFC` | `PV` | `7.44` | `0.35` | `[7.19, 7.69]` | `7.03 / 8.08` | `[2, 50]` PASS |

Spontaneous `1.0 s` raster (`seed = 14101`, `alpha = 0.02`): `V1 E = 6.56 / PV = 10.11 Hz`, `V4 E = 9.00 / PV = 8.78 Hz`, `PFC E = 9.72 / PV = 7.78 Hz`, `max_cell_rate = 12.00 Hz`, `v_pairwise_corr = 0.1883`, `all_finite = True`.

## 3. Paired CRN Ephaptic Ablation (`R1-G4`, `alpha = 0.02 - 0.0`, `n = 10`)

| Observable | Mean Diff | SD | 95% `t_9` CI | Exact Sign-Flip `p` | Interpretation |
|---|---:|---:|---:|---:|---|
| `mean_e_rate_hz` | `+2.1712 Hz` | `0.2539` | `[+1.9895, +2.3528]` | `0.001953125` | Significant tonic excitation boost from lateral voltage coupling |
| `mean_active_error` | `+0.0984` | `0.1114` | `[+0.0187, +0.1782]` | `0.015625` | Significant modest control-error penalty at `alpha = 0.02` vs `alpha = 0.0` (`0.4733` vs `0.3749`) |
| `v_pairwise_corr` | `-0.0113` | `0.0296` | `[-0.0325, +0.0099]` | `0.2578125` | Null / inconclusive shift in sampled membrane-potential correlation |

Preserved honestly: within-column lateral ephaptic coupling (`alpha = 0.02 1/ms`) measurably boosts excitatory firing (`+2.17 Hz`, `p = 0.00195`) while introducing a modest control-error penalty (`+0.0984`, `p = 0.0156`) relative to the exact `alpha = 0.0` ablation (`0.3749`, which outperforms `Case2PD` at `0.4173`). Both arms achieve `10/10` (`100%`) autonomous fixation with strictly causal sensory inputs.

## 4. Diagnostic History (All Prior Failed Dev Runs Preserved)

| Run | Key Parameters | Outcome | Root Cause & Action |
|---|---|---|---|
| Diag 1 (`task-28703`) | `i_bg_e=135, i_bg_pv=120, w_ff=2.4–2.8 nS` | `succ=0/10`, `err=3.042`, `PV=20 Hz`, `V4/PFC E=0.71–0.74 Hz` | Clockwork PV clamped E; weak serial gain |
| Diag 2 (`task-28715`) | `i_bg_e=165, i_bg_pv=55, w_ff=2.4–2.8 nS` | `succ=0/10`, `err=3.185`, `E=3.6–4.9 Hz`, `PV=0.51–0.77 Hz` | 6 serial hops attenuated `3×15×2.5 nS×5 ms ≈ 0.56 nS` (`~34 pA`); scaled channel-preserving AMPA to `12.0 nS` + local `E→PV=0.75, PV→E=1.60 nS` + causal opponent retinal lead |
| v2 (`task-28742`) | `w_ff=12.0 nS, kp=120, kd=85, gain=0.35` | `5/6 PASS`, `succ=9/10`, `err=0.6001` (`alpha=0.0 err=0.5816`) | Physiological rates cleanly fixed (`max=14.32 Hz`); tested raising `motor_gain` |
| v3 (`task-28757`) | `w_ff=12.0 nS, kp=120, kd=85, gain=0.55` | `5/6 PASS`, `succ=10/10`, `err=0.6165` (`alpha=0.0 err=0.5358`) | Identified analytical lead-zero floor: `s = -kp/kd = -1.412 s^-1` imposes `(1 - exp(-1.412))/1.412 = 0.5356` (observed `alpha=0.0`: `0.5358`) |
| **v4 (`task-28779`)** | `w_ff=12.0 nS, kp=180, kd=55, gain=0.45` | **`6/6 PASS`, `succ=10/10`, `err=0.4733`** (`alpha=0.0 err=0.3749`) | Lead zero shifted to `-3.27 s^-1` (floor `0.294`); clean monotonic convergence with zero overshoot |

## 5. Visualization Contract (`V0–V3`, Visually Inspected)

- **V0:** [`figures/lite_r1_v0_schematic.png`](figures/lite_r1_v0_schematic.png) — 3-area `V1–V4–PFC` laminar microcircuit (`12E+3PV`/layer) and 3D ephaptic kernel isolation (`0 cross-area / 2346 pairs` at `5000 µm` inter-area spacing).
- **V1:** [`figures/lite_r1_v1_spont_raster.png`](figures/lite_r1_v1_spont_raster.png) — 1.0 s spontaneous `AdexEph` raster (`alpha = 0.02`, `seed = 14101`), showing an initial startup volley (`t ≈ 30–100 ms`) followed by sparse quasi-periodic, quasi-synchronous population volleys propagating `V1 → V4 → PFC` (~8–10 Hz rhythm, `v_pairwise_corr = 0.1883`).
- **V2:** [`figures/lite_r1_v2_closed_loop.png`](figures/lite_r1_v2_closed_loop.png) — Continuous closed-loop raster (1 ms bins), straight-line 2D trajectory from `(2.9, 2.0)` directly to `(0.16, 0.0)` inside `r = 1.0`, crossing at `~1680 ms` and holding smoothly to `t = 2700 ms` with zero overshoot or oscillation.
- **V3:** [`figures/lite_r1_v3_atlas.png`](figures/lite_r1_v3_atlas.png) — 10-seed closed-loop error bars with 95% `t_9` CIs against `R1-G3 (<0.50)` and physiological laminar firing rates (`E` and `PV` across `V1, V4, PFC`).
