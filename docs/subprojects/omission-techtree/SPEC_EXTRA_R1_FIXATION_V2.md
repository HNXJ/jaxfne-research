# Pre-Execution Specification: Tier 4 `Extra` — Rung 1 (`fixation task`, 10 Areas, `N = 450`) `v2` (`kp_sens_pA = 320.0`)

**Date:** 2027-01-01  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent seal:** `Extra R1 v1` `PARTIAL_NEGATIVE` (`76a1d59e`, `5/6` PASS; `ER1-G3` FAILED at `mean_active_error = 0.5121 >= 0.50`, preserved immutably)  
**Engine:** `jaxfne==0.5.20` (`jax==0.11.2`, persistent XLA compilation cache enabled BEFORE importing `adexeph_tfne`/`jax`, `build_adexeph_network("extra")`, `N = 450`, `360 E + 90 PV`, `10` areas `V1, V2, V4, MT, TEO, TE, LIP, 7A, FEF, PFC`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`, `eph_kernel_pairs = 7820`, `eph_cross_area_edges = 0`)  
**Seed firewall:** Fresh disjoint dev seeds **`EXTRA_R1_V2_DEV_SEEDS_10 = [17301..17310]`** (strictly disjoint from `v1` `[17101..17110]`, locked confirmatory `[17127..17134]`, and diagnostic `[17135..17138]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_extra_r1_fixation_v2.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/extra_r1_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` · `alpha_eph = 0.02` preserved.

## 1. Single-Delta Mechanism Selection (`kp_sens_pA: 180.0 -> 320.0 pA`)

In `mid_r1_fixation.py`, sensory drive is `u = kp_sens_pA * e + kd_sens_pA * de`. Because inward approach produces `de < 0`, higher `kd_sens_pA` brakes *earlier* and raised active error above `55` (`kd = 55 → 70 → 90`: `0.421 → 0.510 → 0.582`; lower values `kd = 40, 35` also rose to `0.468, 0.483`, so `kd` is U-shaped near `55`), while higher `bg_rate_hz` increased PV inhibition (`10–16 Hz`) and worsened error (`bg_120 = 0.568`, `bg_160 = 0.537`). Raising `kp_sens_pA` from `180.0` to **`320.0 pA`** (strictly below unchanged `max_sens_pA = 340.0 pA`) strengthens corrective sensory drive across the 9-hop hierarchy without altering `alpha_eph = 0.02`, `dt_ms = 0.1`, `kd_sens_pA = 55.0`, `motor_gain = 0.45`, or any network connectivity weight.

**Pre-exec diagnostic screens (`[17135..17138]`, `16` unique candidates (`1` baseline + `15` single-delta) / `16` evaluations total; all `4/4` completed, `all_finite = true`, `admissible = true`):**

| Screen | Candidate | Single Delta vs `LiteR1Params()` | `err_mean` | `err_max` | `final_r` | `max_rate` (Hz) | `E` range (Hz) | `PV` range (Hz) |
|---|---|---|---:|---:|---:|---:|---|---|
| `v2` (`95.99 s`) | `baseline` | none | `0.4212` | `0.4945` | `0.2482` | `13.93` | `5.72–8.01` | `7.39–10.01` |
| `v2` | `tau_006` | `tau_readout_s=0.06` | `0.4497` | `0.5397` | `0.1434` | `14.00` | `5.63–7.76` | `7.56–10.07` |
| `v2` | `kp_220` | `kp_sens_pA=220.0` | `0.4503` | `0.4800` | `0.1802` | `14.29` | `5.92–8.18` | `7.34–10.02` |
| `v2` | `mg_055` | `motor_gain=0.55` | `0.4798` | `0.5454` | `0.2804` | `14.18` | `5.67–7.98` | `7.63–10.01` |
| `v2` | `tau_008` | `tau_readout_s=0.08` | `0.5040` | `0.6429` | `0.2175` | `14.06` | `5.69–7.74` | `7.33–9.94` |
| `v2` | `kd_70` | `kd_sens_pA=70.0` | `0.5103` | `0.6699` | `0.2007` | `13.92` | `5.68–7.80` | `7.36–9.78` |
| `v2` | `mg_032` | `motor_gain=0.32` | `0.5378` | `0.6347` | `0.1989` | `14.20` | `5.77–7.71` | `7.29–9.97` |
| `v2` | `kd_90` | `kd_sens_pA=90.0` | `0.5822` | `0.6492` | `0.2770` | `13.95` | `5.69–7.70` | `7.43–9.67` |
| **`v2b` (`91.95 s`)** | **`kp_320` (selected)** | **`kp_sens_pA=320.0`** | **`0.3769`** | `0.4924` | `0.2763` | `15.13` | `6.29–8.35` | `7.31–10.09` |
| `v2b` | `kp_250` | `kp_sens_pA=250.0` | `0.4373` | `0.4975` | `0.2407` | `14.79` | `6.02–8.06` | `7.18–10.07` |
| `v2b` | `kp_280` | `kp_sens_pA=280.0` | `0.4416` | `0.5017` | `0.3194` | `14.54` | `6.22–8.32` | `7.20–10.13` |
| `v2b` | `kd_40` | `kd_sens_pA=40.0` | `0.4678` | `0.5131` | `0.1448` | `14.14` | `5.65–7.78` | `7.41–10.06` |
| `v2b` | `kd_35` | `kd_sens_pA=35.0` | `0.4828` | `0.5555` | `0.1674` | `14.19` | `5.64–7.71` | `7.47–10.01` |
| `v2b` | `ibe_145` | `i_bg_e_pA=145.0` | `0.4977` | `0.5439` | `0.2656` | `14.00` | `4.88–7.22` | `6.75–9.46` |
| `v2b` | `bg_160` | `bg_rate_hz=160.0` | `0.5374` | `0.5823` | `0.3048` | `20.47` | `6.21–8.48` | `12.78–16.12` |
| `v2b` | `bg_120` | `bg_rate_hz=120.0` | `0.5683` | `0.7503` | `0.2327` | `17.39` | `5.95–7.95` | `10.26–12.90` |

- **`kp_320` per-seed errors (`[17135..17138]`):** `[0.4924, 0.3422, 0.3168, 0.3561]`.
- **`kp_320` checks (`seed 17135`):** `alpha = 0.0` (`completed = true`, `all_finite = true`, `err = 0.2916`, `max_rate = 8.06 Hz`); `dt = 0.05` (`completed = true`, `all_finite = true`, `err = 0.5265`, `max_rate = 14.34 Hz`; noted honestly — `ER1-G5` checks completion, finiteness, and `< 80 Hz`, not single-seed `dt = 0.05` error).

## 2. Qualification Gates (`ER1-G1..ER1-G6`, Exact Unchanged Thresholds)

Identical to `SPEC_EXTRA_R1_FIXATION.md` §2 (`ER1-G1` parity + `0` cross-area; `ER1-G2` finiteness, `< 80 Hz`, all 10 areas `E ∈ [1, 25]`, `PV ∈ [2, 50]`; `ER1-G3` `succ >= 0.90`, `mean_active_err < 0.50`, `10/10` vs. `ZeroAction`/`ShuffledCase2`; `ER1-G4` paired `α=0.02 − 0.0` recorded; `ER1-G5` `dt=0.05` finite/completed/`< 80 Hz` + repeat `max_rel_diff <= 0.01`; `ER1-G6` exact keyset `{"V0","V1","V2","V3"}` PNGs `> 1000 B`). Zero threshold relaxation.

## 3. Visualization Upgrades & Mechanistic Scope Boundary

- **Visualizations (1-based panel labels):**
  - `V0` Panel 2: moves `E (360) / PV (90)` legend above the axes (`bbox_to_anchor=(1.0, 1.01)`, `pad=22`) eliminating overlap with the `PFC(D)` dot at `(45 mm, 800 µm)`.
  - `V3` Panel 1: adds a zoomed inset (`Zoom: gate < 0.50`) over the first 3 arms (`α=0.02`, `α=0.0`, `Case2PD`) with `95% CI` whiskers against the `0.50` dashed gate threshold.
  - `V1` (`pad=26`) and `V3` Panel 2 (`pad=24`) retain above-axes legends clear of `PFC`.
- **Mechanistic boundary:** Evaluates pure spiking closed-loop 2D fixation in a 10-area laminar `AdexEph TFNE` hierarchy (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`) with single-delta `kp_sens_pA = 320.0 pA`. Establishes within-model autonomous control admissibility — not task-level oddball/omission/memory capability, biophysical uniqueness, or biological validation.
