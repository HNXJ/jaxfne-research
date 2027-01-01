# Synthesis: Tier 4 `Extra` — Rung 1 (`fixation task`, 10 Areas, `N = 450`) `v2` (`kp_sens_pA = 320.0`) — `QUALIFIED`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates PASS, `10/10` completed, `0` aborts, `mean_active_error = 0.3922`, `95% t₉ CI [0.3251, 0.4592]`, `dt = 0.05` `completed = true`, `NO_NONFINITE`) — **unlocks `Extra R2` (`fixation flash`, `[17111..17120]`).**  
**Pre-exec freeze SHA:** `cb71e8f6` (`origin/dev`, pre-exec critic `ACCEPT_WITH_NOTES 95/100`, 0 P1 blockers, P2-1/P2-2 applied)  
**Parent seal:** `Extra R1 v1` `PARTIAL_NEGATIVE` (`76a1d59e`, `5/6` PASS; `ER1-G3` FAILED at `0.5121 >= 0.50`, preserved immutably)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r1_fixation_v2.json`](../../../works/fixation-oglo/data/techtree_extra_r1_fixation_v2.json) (`elapsed_s = 58.80 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R1_V2_DEV_SEEDS_10 = [17301..17310]` (strictly disjoint from `v1` `[17101..17110]`, locked confirmatory `[17127..17134]`, and diagnostic `[17135..17138]`)  
**Single delta vs. `LiteR1Params()`:** `kp_sens_pA: 180.0 -> 320.0 pA` (strictly below unchanged `max_sens_pA = 340.0 pA`; `alpha_eph = 0.02`, `kd_sens_pA = 55.0`, `motor_gain = 0.45`, `dt_ms = 0.1` unchanged).  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` ephaptic pairs).

## 1. Gate Summary (`ER1-G1..ER1-G6`, Exact Unchanged Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `ER1-G1_alpha0_bitwise_parity` | `PASS` | `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, all 4 checks `0.0`, `eph_cross_area_edges = 0` (`7820` pairs) |
| `ER1-G2_physiological_admissibility` | `PASS` | `all_finite = true`, `max_cell_rate_hz = 14.96 Hz` (`< 80.0`), all 10 areas (`α = 0.02`) `E ∈ [6.30, 8.59] Hz`, `PV ∈ [7.30, 10.08] Hz` |
| `ER1-G3_autonomous_fixation` | **`PASS`** | `succ = 10/10` (`1.00 >= 0.90`), **`mean_active_error = 0.3922 < 0.50`** (`95% t₉ CI [0.3251, 0.4592]`, `min = 0.2738`, `max = 0.5713`, `1/10` seed `>= 0.50`), `n_beat_zero = 10/10` (`p_sf = 0.001953`), `n_beat_shuf = 10/10` (`p_sf = 0.001953`) |
| `ER1-G4_ephaptic_diagnostic_recorded` | `PASS` | `alpha = 0.02` vs `alpha = 0.0` paired contrast recorded (see §2) |
| `ER1-G5_dt_robustness_and_determinism` | `PASS` | `dt = 0.05` (`seed 17301`): `completed = true`, `all_finite = true`, `err = 0.3317`, `max_cell_rate_hz = 14.14 Hz`; repeat `max_rel_diff = 0.0` (`<= 0.01`) |
| `ER1-G6_visualizations_generated` | `PASS` | All 4 PNGs (`extra_r1_v2_v0..v3*.png`) verified (`st_size > 1000 B`, exact keyset `{"V0","V1","V2","V3"}`) |

## 2. `v1` vs. `v2` Comparison & Paired Ephaptic Diagnostic (`n = 10` Seeds Each)

| Observable | `v1` (`kp = 180`, `[17101..17110]`, `PARTIAL_NEGATIVE`) | **`v2` (`kp = 320`, `[17301..17310]`, `QUALIFIED`)** |
|---|---:|---:|
| `Extra (α = 0.02)` `mean_active_error` | `0.5121` (`[0.4363, 0.5880]`, `6/10 >= 0.50`) | **`0.3922`** (`[0.3251, 0.4592]`, `1/10 >= 0.50`) |
| `Extra (α = 0.00)` `mean_active_error` | `0.4218` (`[0.3546, 0.4890]`, `2/10 >= 0.50`) | **`0.3876`** (`[0.3328, 0.4424]`, `0/10 >= 0.50`) |
| `Extra (α = 0.02)` `final_radius` | `0.2511` (`[0.1514, 0.3509]`) | `0.4891` (`[0.3644, 0.6137]`) |
| `Case2PD` ref `mean_active_error` | `0.4173` (`10/10`) | `0.4173` (`10/10`) |
| `ZeroAction` / `ShuffledCase2` | `3.5000` / `11.5497` (`0/10`) | `3.5000` / `12.0124` (`0/10`) |
| Paired `Δerr (α=0.02 − 0.00)` | `+0.0903` (`p_sf = 0.087891`) | **`+0.0045`** (`[-0.0676, +0.0767]`, `p_sf = 0.892578`) |
| Paired `ΔE (Hz)` / `Δv_corr` | `+1.7556` (`0.001953`) / `+0.0710` (`0.001953`) | `+1.7220` (`0.001953`) / `+0.0747` (`0.003906`) |
| `dt = 0.05` `err` / `max_rate` | `0.4846` / `14.86 Hz` | `0.3317` / `14.14 Hz` |

- **10-area laminar firing rates (`v2`, `α = 0.02`, `n = 10`):** `V1 (6.30 E / 10.08 PV)`, `V2 (7.10 / 7.96)`, `V4 (7.50 / 7.62)`, `MT (7.77 / 7.52)`, `TEO (8.06 / 7.37)`, `TE (8.24 / 7.41)`, `LIP (8.38 / 7.30)`, `7A (8.40 / 7.52)`, `FEF (8.51 / 7.63)`, `PFC (8.59 / 7.54)` Hz.
- **Honest trade-off & mechanistic interpretation:** Stronger proportional sensory drive (`kp_sens_pA: 180 → 320 pA`) eliminated the `α = 0.02` vs. `α = 0.0` active-error gap (`Δerr: +0.0903 → +0.0045`, `p_sf = 0.8926`) and brought the entire `95% CI` below `0.50` (`[0.3251, 0.4592]`, below analytic `Case2PD` `0.4173`), while `ΔE` (`+1.72 Hz`, `p_sf = 0.001953`) and `Δv_corr` (`+0.0747`, `p_sf = 0.003906`; `seed 17301` was `-5.09e-5`) remained essentially unchanged in magnitude. **Trade-off:** mean `final_radius` increased (`0.2511 → 0.4891`, still well inside `acq_radius = 1.0`, `max = 0.7852`) due to faster approach and mild ring oscillation before settling — recorded explicitly and checked again in `Extra R2`. Note also `v2` is a fresh development qualification on `[17301..17310]` following single-delta selection on `[17135..17138]`, not blind confirmatory validation (`[17127..17134]` remains locked).

## 3. Visual Inspection & Mechanistic Scope Boundary

- **Visual inspection (1-based panel labels):**
  - `V0`: Panel 2 `E (360) / PV (90)` legend sits cleanly above the axes (`pad = 22`) with zero overlap on the `PFC(D)` dot at `(45 mm, 800 µm)`.
  - `V1`: Above-axes legend (`pad = 26`) clear of `PFC` spikes (`max = 14.0 Hz`, `v_corr = 0.3371`).
  - `V2`: Smooth 10-area convergence (`seed 17301`, sole seed `>= 0.50` at `mean_active_error = 0.5713`, showing the mild ring rebound `r = 3.5 -> 0.34 -> 0.6024`).
  - `V3`: Panel 1 zoomed inset (`Zoom: gate < 0.50`) cleanly clears the `ZeroAction` bar, left spine, and `Gate ER1-G3 (<0.50)` legend, clearly showing `α = 0.02`, `α = 0.0`, and `Case2PD` below `0.50`; Panel 2 above-axes legend (`pad = 24`) clears `PFC` bars.
- **Mechanistic boundary:** Evaluates pure spiking closed-loop 2D fixation in a 10-area laminar `AdexEph TFNE` hierarchy (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`). Establishes within-model autonomous control admissibility — not task-level oddball/omission/memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/extra_r1_v2_v0_schematic.png`](figures/extra_r1_v2_v0_schematic.png)
- `V1`: [`figures/extra_r1_v2_v1_spont_raster.png`](figures/extra_r1_v2_v1_spont_raster.png)
- `V2`: [`figures/extra_r1_v2_v2_closed_loop.png`](figures/extra_r1_v2_v2_closed_loop.png)
- `V3`: [`figures/extra_r1_v2_v3_atlas.png`](figures/extra_r1_v2_v3_atlas.png)
