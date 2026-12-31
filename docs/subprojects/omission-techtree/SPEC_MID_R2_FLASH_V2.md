# Pre-Execution Specification: Tier 2 `Mid` — Rung 2 (`fixation flash`, `v2`)

**Date:** 2026-12-30  
**Author:** HN  
**Status:** `FROZEN_PRE_EXEC`  
**Parent baseline:** `Mid R2 v1` `PARTIAL_NEGATIVE` (`origin/dev@fea8b7b6`, `5/6` PASS, preserved immutably without threshold relaxation; failed `MR2-G2` solely on `PFC tail_e_hz.mean = -5.0370 Hz` vs `|mean| < 5.0 Hz`)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("mid")`, `N = 225`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Fresh disjoint dev seeds `MID_R2_V2_DEV_SEEDS_10 = [15121, 15122, 15123, 15124, 15125, 15126, 15137, 15138, 15139, 15140]` (disjoint from `Mid R1` `[15101..15110]`, `Mid R2 v1` `[15111..15120]`, pilot `[15135, 15136]`, and locked confirmatory `[15127..15134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_mid_r2_flash_v2.json` (`v1` receipt untouched)  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/mid_r2_v2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (`v1` figures untouched)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle flags · continuous non-reset `state` carry · `eph_cross_area_edges == 0`.

## 1. Single Principal Protocol Delta

- **Delta (`v1` → `v2`):** **`flash_duration_steps: 5 → 3` (`100 ms → 60 ms`)** (`MID_R2_V2_PARAMS = LiteR2Params(flash_duration_steps=3)`).
- **Everything else frozen identically:** `Mid R1` circuit, `LiteR1Params`, flash amplitudes (`low = 80.0 pA`, `high = 180.0 pA`), PSTH window (`[-100, +500) ms`), evoked window (`[0, 120) ms`), recovery tail window (`[+200, +500) ms`), and **all `MR2-G1..MR2-G6` gate thresholds unchanged**.
- **Rationale:** In `Mid R2 v1`, the `100 ms` `+180 pA` flash evoked a `+70 Hz` synchronous volley across `V1→PFC` that triggered an AdEx spike-frequency adaptation (`b=50 pA`, `tau_w=500 ms`) pause lasting into `[+200, +500) ms`, pushing `PFC tail_e_hz.mean` to `-5.0370 Hz`. Shortening the flash to `60 ms` reduces cumulative adaptation drive while keeping ascending feedforward propagation and contrast monotonicity intact.
- **Non-blocking 2-seed pilot (`[15135, 15136]`):** `2/2` completed (`err_hf = [0.4092, 0.4821]`), `psth_complete = True`, `preflash = 0.0`, `HighFlash evoked_e_hz = {V1: 10.42, V4: 10.76, TEO: 11.46, FEF: 12.50, PFC: 13.54} Hz`, `LowFlash = {V1: 4.51, V4: 6.48, TEO: 7.29, FEF: 8.33, PFC: 9.38} Hz`, `tail_e_hz = {V1: -1.81, V4: -2.36, TEO: -2.64, FEF: -2.92, PFC: -3.19} Hz` (`|PFC| < 3.5 Hz`), `t_20 = {V1: 11.0, V4: 19.0, TEO: 28.5, FEF: 38.0, PFC: 47.5} ms`.

## 2. Noncompensatory Qualification Gates (`MR2-G1..MR2-G6`, Unchanged from `v1`)

Identical to [`SPEC_MID_R2_FLASH.md`](SPEC_MID_R2_FLASH.md) §3 (`MR2-G1` parity/preflash `0.0`, `MR2-G2` admissibility & `|mean tail_e_hz| < 5.0 Hz` in all 5 areas, `MR2-G3` `>= 9/10` & `err < 0.55`, `MR2-G4a/b/c` all 5 areas & all 4 hops `p_sf < 0.05` with Bonferroni `p_bonf` reported, `MR2-G5` ephaptic ablation / `dt=0.05` / `max_rel_diff <= 0.01`, `MR2-G6` `V0–V3` figures).

## 3. Stop Rule

- Preserve both `v1` and `v2` receipts verbatim regardless of outcome.
- Zero advancement to `Mid R3` until `Mid R2 v2` passes `6/6` gates and receives independent non-writer `VERDICT: ACCEPT`.
