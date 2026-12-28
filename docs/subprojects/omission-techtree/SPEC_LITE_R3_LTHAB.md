# Pre-Execution Specification: Tier 1 `Lite` — Rung 3 (`fixation longterm habituation`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `DEV_MECHANISM_V4B_SSTD` (non-habituating foveal gaze drive + causal `sSTD` on luminance afferent & 50% `E→E` fraction, `x_min = 0.45`; `F1` shifted `+3.0 s` to `t_rel = 4.6 s` so `x(F1)` starts at full recovered level matching `x(F_rec)`; fail-closed `n_aborted == 0` guard in `R3-G1`; all scientific gates `R3-G1..R3-G4` unrelaxed)  
**Parent baseline:** Lite Rung 2 `fixation flash` (`origin/dev@a10c9538`, 6/6 gates PASS, critic `ACCEPT` 91/100)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("lite")`, `N = 135`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `LITE_R3_DEV_SEEDS_10 = [14141..14150]` (strictly disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, and locked confirmatory `[14127..14134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_lite_r3_lthab_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/lite_r3_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (repo-relative paths stored in receipt)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/velocity/trial flags · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE (16.0 s)` epochs.

## 1. Scientific Question & Single Principal Delta

Does adding a **single, strictly causal, spike-driven presynaptic `E→E` slow synaptic depression (`sSTD`) vesicle resource** (`x_i(t) ∈ [0.45, 1.0]`) to the **exact frozen Lite R1/R2 `AdexEph TFNE` circuit** produce statistically robust multi-flash habituation across a `6`-flash train (`F1..F6`, `SOA = 1.0 s`) and spontaneous recovery after `5.3 s` of silence (`F_rec`), while keeping baseline firing stationary (`NoFlash_Hab`) and preserving continuous non-reset `16.0 s` closed-loop fixation?

- **Frozen substrate (`LiteR1Params` & `adexeph_tfne.py`, untouched):** `i_bg_e_pA = 160.0`, `i_bg_pv_pA = 88.0`, `bg_rate_hz = 80.0`, `bg_weight_nS = 0.85`, `kp_sens_pA = 180.0`, `kd_sens_pA = 55.0`, `d_obs_clip = 8.0`, `max_sens_pA = 340.0`, `tau_readout_s = 0.04`, `motor_gain = 0.45`, `alpha_eph = 0.02 1/ms`; weights `E→E=0.35`, `E→PV=0.75`, `PV→E=1.60`, `PV→PV=0.60`, `M→S=12.0`, `S→D=12.0`, `S→M(PV)=0.18`, `V1(S)→V4(M)=12.0`, `V4(S)→PFC(M)=12.0`, `D→D=0.45 nS`.
- **Single principal delta (strictly causal presynaptic `E→E` `sSTD`):** Initialized to `r_fast = 0.0 Hz`, `x = 1.0` at `t = 0` (entry to `ITI`) and updated once per `dt_ctrl = 0.02 s` control chunk *after* `step_fn` (affecting only the subsequent chunk; zero `is_flash` or oracle flags):
  - Fast rate proxy: `r_fast <- exp(-dt_ctrl / tau_fast) * r_fast + (1 - exp(-dt_ctrl / tau_fast)) * (sp_chunk / dt_ctrl)`, `tau_fast = 0.10 s`.
  - Vesicle resource: `x <- clip(1.0 - (1.0 - x) * exp(-dt_ctrl / tau_rec) - u_dep * x * dt_ctrl * max(0.0, r_fast - r_set_hz), x_min, 1.0)`, with `tau_rec = 4.5 s`, `u_dep = 1.20 /(Hz·s)`, `r_set_hz = 14.0 Hz`, `x_min = 0.45`.
  - Foveal gaze-stabilization current `drives[ch]` remains non-habituating (identical to R1/R2); `x_syn` (updated strictly from `sp_counts`, zero `is_flash` input) depresses the luminance-flash afferent (`x_syn[v1_m_e_all] * flash_pA`) and cortical `E→E` synapses with a `50%` non-depressing baseline fraction (`w_eff = where(ee_mask, w * (0.5 + 0.5 * x[pre]), w)`). Background `base_i_ext` and `E→PV` edges remain unscaled.
  - **Exact reduction:** Setting `u_dep = 0.0` (`C0_FastOnly`) guarantees `x == 1.0` everywhere and reduces bitwise identically to `build_jitted_adexeph_stepper` and native `simulate_adex_hdp_registered`.

## 2. Continuous `16.0 s` Timeline & Six Paired CRN Arms

- **Timeline (`active_duration_s = 16.0 s`, `800` control steps of `20 ms`, `max_total_s = 23.0 s`, indexed by `env.active_counter` read *before* `env.step(act)`):**
  - **Quiet pre-`F1` hold:** `t_rel in [0.0, 4.6) s` (`230` control steps; lets startup/acquisition transients fully relax so `x(F1)` matches recovered `x(F_rec)`).
  - **Habituation train (`F1..F6`):** `100 ms` (`5` control steps) symmetric `+180.0 pA` flash on all 12 `V1(M, E)` neurons (outside `max_sens_pA = 340.0` clamp), starting at `active_step` `[230, 280, 330, 380, 430, 480]` (`t_rel = 4.6, 5.6, 6.6, 7.6, 8.6, 9.6 s`, `SOA = 1.0 s`).
  - **Silent recovery epoch:** `t_rel in [9.7, 15.0) s` (`5.3 s` silence; `exp(-5.3 / 4.5) = 0.308`, `~69%` theoretical recovery of `1 - x`).
  - **Recovery probe (`F_rec`):** `active_step = 750..754` (`t_rel = 15.0..15.1 s`), followed by `0.9 s` trailing hold to `16.0 s` (`active_step = 800`).

| Arm | `I_flash` (pA) | `u_dep` (`/(Hz·s)`) | `alpha` (`1/ms`) | Role |
|---|---:|---:|---:|---|
| `HabFull` | `180.0` | `1.20` | `0.02` | Primary full model |
| `NoFlash_Hab` | `0.0` | `1.20` | `0.02` | Matched baseline & stationarity control |
| `C0_FastOnly` | `180.0` | `0.0` | `0.02` | Mandatory slow-mechanism falsifier (frozen R2) |
| `NoFlash_C0` | `0.0` | `0.0` | `0.02` | Matched baseline for `C0_FastOnly` |
| `HabFull_alpha000` | `180.0` | `1.20` | `0.0` | Paired CRN ephaptic ablation (flash) |
| `NoFlash_alpha000` | `0.0` | `1.20` | `0.0` | Paired CRN ephaptic ablation (baseline) |

## 3. Estimands & Six Noncompensatory Gates (`R3-G1..R3-G6`, unrelaxed)

- `Δr(Fk)` = mean excess E rate in `[0, 120) ms` post-onset relative to matched `NoFlash`.
- `H_drop = Δr(F1) - 0.5 * (Δr(F5) + Δr(F6))`; `Rec = Δr(F_rec) - 0.5 * (Δr(F5) + Δr(F6))`; `recovery_fraction = Rec / H_drop`.
- `NoFlash_Hab` stationarity: `r_late - r_early`, where `early = [230..380)` (`4.6..7.6 s`) and `late = [600..750)` (`12.0..15.0 s`).

| Gate | Criterion | Pass Rule |
|---|---|---|
| `R3-G1` | Frozen parity, `w_scale = 1.0` parity & zero pre-`F1` leakage | `max|ΔV| == 0.0`, `spike_diff == 0`, `eph_cross_area_edges == 0`; pre-`F1` `max|Δr| == 0.0 Hz` across all 3 paired contrasts; `all_psth_complete == True`, `total_aborts == 0` |
| `R3-G2` | Physiological admissibility, `x ∈ [0.45, 1.0]` & stationarity | `all_finite == True` (all 6 arms), `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz`, `max_cell_rate < 80 Hz`, `x_i ∈ [0.45, 1.0]`, `NoFlash_Hab` E-cell `|mean(r_late - r_early)| < 1.5 Hz` |
| `R3-G3` | Continuous `16.0 s` fixation preservation | `>= 9/10` (`>= 90%`) complete full `16.0 s` hold, `mean_active_error < 0.50` |
| `R3-G4a` | Multi-flash habituation depth (`HabFull`) | `mean Δr(F1) > 5.0 Hz` & `mean H_drop > 2.0 Hz` in `V1, V4, PFC` (`>= 9/10` positive, exact sign-flip `p < 0.05`) |
| `R3-G4b` | Slow-mechanism falsifier separation (`HabFull - C0_FastOnly`) | `mean(H_drop(HabFull) - H_drop(C0_FastOnly)) > 1.5 Hz` in `V1, V4, PFC` (exact sign-flip `p < 0.05`) |
| `R3-G4c` | Spontaneous recovery after `5.3 s` silence | `mean Rec > 1.0 Hz` in `V1, V4, PFC` (exact sign-flip `p < 0.05`; `R3-G4 = G4a ∧ G4b ∧ G4c`) |
| `R3-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Ablation reported verbatim; paired 3-seed `dt = 0.05 ms` (`[14141, 14142, 14143]`): `all_finite`, `3/3` completed (`hab_full` & `no_flash_hab`), `max_cell_rate < 80 Hz`, positive mean `H_drop` & `Rec` in all 3 areas; repeat-run `max_rel_diff <= 0.01` |
| `R3-G6` | Visualization contract `V0–V3` (repo-relative paths) | All 4 Okabe–Ito PNGs generated and visually inspected |
