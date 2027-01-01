# Synthesis: Tier 4 `Extra` — Rung 2 (`fixation flash`, 10 Areas, `N = 450`, `60 ms`) — `QUALIFIED`

**Date:** 2027-01-01  
**Author:** HN  
**Status:** **`QUALIFIED`** (`6/6` gates / `9/9` gate keys PASS, `10/10` completed across all 5 arms, `0` aborts, `t₂₀ = [10.2..89.1] ms`, all 9/9 inter-area hops `p_bonf = 0.017578`, `NO_NONFINITE`) — **unlocks `Extra R3` (`fixation longterm habituation`, `[17141..17160]`).**  
**Pre-exec freeze SHA:** `feff2a63` (pushed to `dev`; pre-exec critic `ACCEPT_WITH_NOTES 97/100`, 0 P1 blockers, P2-1 fixed)  
**Parent seal:** `Extra R1 v2` `QUALIFIED` (`7f4cb6d5`, `6/6` PASS, `kp_sens_pA = 320.0`, `err = 0.3922`)  
**Receipt:** [`works/fixation-oglo/data/techtree_extra_r2_flash_v1.json`](../../../works/fixation-oglo/data/techtree_extra_r2_flash_v1.json) (`elapsed_s = 127.42 s`, `jaxfne==0.5.20`, `jax==0.11.2`, `xla_cache_enabled = true`, `NO_NONFINITE`)  
**Seeds:** `EXTRA_R2_DEV_SEEDS_10 = [17111..17120]` (locked confirmatory `[17127..17134]` untouched)  
**Zero-shot carryover:** `EXTRA_R2_PARAMS = LiteR2Params(r1=EXTRA_R1_V2_PARAMS, flash_duration_steps=3)` (`kp_sens_pA = 320.0`, `60 ms` flash, `evoked_window_ms = 120`, zero new parameters).  
**Firewalls:** `zero_omissions_verified = true` · `empirical_omission_data_accessed = false` · zero oracle flags · `eph_cross_area_edges == 0` (`7820` ephaptic pairs).

## 1. Gate Summary (`ER2-G1..ER2-G6`, `9/9` Keys, Exact Unchanged `LR2`/`MR2` Thresholds)

| Gate | Result | Evidence |
|---|---|---|
| `ER2-G1_frozen_parity_and_preflash_zero` | `PASS` | `max_abs_delta_V_mV = 0.0`, `spike_diff_count = 0`, `eph_cross_area_edges = 0`, `all_psth_complete = true`, `preflash_max_abs = 0.0` (High & Low) |
| `ER2-G2_physiological_admissibility_and_recovery` | `PASS` | `all_finite = true`, `max_cell_rate_hz_high_flash = 14.29 Hz` (`< 80`), all 10 areas `E ∈ [6.09, 8.34] Hz`, `PV ∈ [7.07, 9.77] Hz`, `|tail| ∈ [2.17, 3.86] Hz < 5.0` |
| `ER2-G3_fixation_preservation` | `PASS` | `high_flash` `succ = 10/10`, `mean_active_error = 0.3645 < 0.55` (`95% t₉ CI [0.3331, 0.3959]`); `Δ(HF − NF) = -0.0032` (`p_sf = 0.7070`) |
| `ER2-G4_propagation_latency_monotonicity` | `PASS` | `G4a = true`, `G4b = true`, `G4c = true` (all 10 areas & all 9 hops; see §2) |
| `ER2-G5_ephaptic_dt_and_determinism` | `PASS` | `dt = 0.05` (`seed 17111`): `completed = true`, `all_finite = true`, `err = 0.5111`, `max_rate = 13.57 Hz`, all 10 areas `ev ∈ [5.56, 10.42] Hz > 0`; repeat `max_rel_diff = 0.0` (`<= 0.01`) |
| `ER2-G6_visualizations_generated` | `PASS` | All 4 PNGs (`extra_r2_v0..v3*.png`) verified (`st_size > 1000 B`, exact keyset `{"V0","V1","V2","V3"}`) |

## 2. 10-Area Evoked Propagation, Latency & Contrast Monotonicity (`n = 10` Seeds)

| Area | `E / PV` (Hz, HF) | `ev_lf` (Hz) | `ev_hf` (Hz, `n_pos`) | `tail_hf` (Hz) | `t₂₀` (ms) | `ev_α=0` (Hz) | `Δev (α=0.02−0)` (`p_sf`) | `dt=0.05` `ev` (Hz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `V1` | `6.09 / 9.77` | `5.00` | `11.20` (`10/10`) | `-2.17` | `10.2` | `11.04` | `+0.16` (`0.8750`) | `10.19` |
| `V2` | `6.80 / 7.85` | `4.75` | `10.58` (`10/10`) | `-2.97` | `18.6` | `11.09` | `-0.51` (`0.6367`) | `10.42` |
| `V4` | `7.21 / 7.57` | `4.93` | `10.76` (`10/10`) | `-3.08` | `27.5` | `11.39` | `-0.63` (`0.6250`) | `10.42` |
| `MT` | `7.50 / 7.39` | `5.42` | `11.32` (`10/10`) | `-3.35` | `37.6` | `11.94` | `-0.63` (`0.5938`) | `10.42` |
| `TEO` | `7.78 / 7.29` | `5.76` | `11.88` (`10/10`) | `-3.44` | `47.0` | `12.27` | `-0.39` (`0.6406`) | `10.42` |
| `TE` | `7.97 / 7.07` | `5.42` | `11.71` (`10/10`) | `-3.29` | `56.8` | `11.85` | `-0.14` (`0.9180`) | `10.42` |
| `LIP` | `8.09 / 7.25` | `4.86` | `11.60` (`10/10`) | `-3.23` | `65.7` | `10.86` | `+0.74` (`0.5156`) | `10.42` |
| `7A` | `8.16 / 7.15` | `4.03` | `10.51` (`10/10`) | `-3.54` | `73.7` | `9.05` | `+1.46` (`0.1563`) | `8.33` |
| `FEF` | `8.25 / 7.36` | `3.47` | `6.94` (`10/10`) | `-3.62` | `81.4` | `6.46` | `+0.49` (`0.5195`) | `7.64` |
| `PFC` | `8.34 / 7.24` | `3.54` | `5.44` (`10/10`) | `-3.86` | `89.1` | `5.35` | `+0.09` (`0.9453`) | `5.56` |

- **All 9/9 adjacent inter-area hops (`t₂₀`, `n = 10` seeds):** `V2−V1 = 8.4`, `V4−V2 = 8.9`, `MT−V4 = 10.1`, `TEO−MT = 9.4`, `TE−TEO = 9.8`, `LIP−TE = 8.9`, `7A−LIP = 8.0`, `FEF−7A = 7.7`, `PFC−FEF = 7.7` ms — every single hop **`p_sf = 0.001953`**, **`p_bonf = 0.017578`** (Bonferroni `9×`).
- **Arm fixation summary (`10/10` completed & `psth_complete` in every arm):** `no_flash` (`err = 0.3677`, `r = 0.3205`), `low_flash` (`err = 0.3751`, `r = 0.3387`), `high_flash` (`err = 0.3645`, `r = 0.2168`), `high_flash_alpha000` (`err = 0.3868`, `r = 0.3921`), `no_flash_alpha000` (`err = 0.3643`, `r = 0.3257`).
- **Honest observations:** (1) `ev_hf` drops in `FEF` (`6.94 Hz`) and `PFC` (`5.44 Hz`) within `[0, 120) ms` simply because the ascending wave arrives at `81.4` / `89.1 ms` and finishes past `120 ms` (clearly visible in `V3` Panel 1), still clearing the `> 2.0 Hz` gate by `2.7×` on `10/10` seeds; (2) lateral ephaptic coupling (`α = 0.02` vs `0.0`) shows no significant evoked-amplitude difference in any of the 10 areas (`p_sf ∈ [0.1563, 0.9453]`), though in the `α = 0.0` ablation `7A_minus_LIP` dropped to `n_pos = 9/10` (`min = -6.0 ms`, `p_bonf = 0.1055`) vs. `10/10` (`p_bonf = 0.0176`) for all 9 hops with `α = 0.02`.

## 3. Visual Inspection & Mechanistic Scope Boundary

- **Visual inspection (1-based panel labels):**
  - `V0`: 10-area schematic highlights `V1(M)` flash target; Panel 2 `E (360) / PV (90)` above-axes legend (`pad = 22`) clears the `x = 45 mm` scatter points.
  - `V1`: Above-axes legend (`pad = 26`) clears `PFC` spikes (`max = 14.0 Hz`, `v_corr = 0.3558`).
  - `V2`: Above-axes `Flash (60 ms)` legend (`pad = 20`) clears `PFC` spikes; clean convergence (`seed 17111`).
  - `V3`: Panel 1 shows crisp sequential 10-area ascending PSTH peaks from `V1` to `PFC`; Panel 2 above-axes legend (`pad = 22`) clears all bars and `95% t₉ CI` whiskers; Panel 3 `t₂₀` labels (`10.2..89.1`) sit cleanly inside `1.16×` dynamic `ylim` headroom.
- **Mechanistic boundary:** Evaluates pure spiking feedforward flash propagation across 10 laminar `AdexEph TFNE` areas (`N = 450`, `dt = 0.1 ms`, `jaxfne==0.5.20`) during autonomous fixation — not habituation, oddball, omission, or working-memory capability, biophysical uniqueness, or biological validation.

## 4. Visualizations

- `V0`: [`figures/extra_r2_v0_schematic.png`](figures/extra_r2_v0_schematic.png)
- `V1`: [`figures/extra_r2_v1_spont_raster.png`](figures/extra_r2_v1_spont_raster.png)
- `V2`: [`figures/extra_r2_v2_closed_loop.png`](figures/extra_r2_v2_closed_loop.png)
- `V3`: [`figures/extra_r2_v3_atlas.png`](figures/extra_r2_v3_atlas.png)
