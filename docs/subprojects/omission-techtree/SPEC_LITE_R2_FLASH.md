# Pre-Execution Specification: Tier 1 `Lite` — Rung 2 (`fixation flash`)

**Date:** 2026-12-27  
**Author:** HN  
**Status:** `ACCEPTED_PRE_EXEC` (critic `0519f525` returned `VERDICT: ACCEPT`, 93/100; P1/P2 clarifications folded in before execution)  
**Parent baseline:** Lite Rung 1 `fixation task` (`origin/dev@a3ef1408`, 6/6 gates PASS, critic `ACCEPT` 93/100)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("lite")`, `N = 135`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `LITE_R2_DEV_SEEDS_10 = [14111..14120]` (disjoint from R1 `[14101..14110]`; inside Lite `[14100..14899]`; confirmatory `[14127..14134]` locked and forbidden).  
**Output receipt:** `works/fixation-oglo/data/techtree_lite_r2_flash_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/lite_r2_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png`  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/velocity flags · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE` epochs.

## 1. Scientific Question & Single Principal Delta

Does the **exact frozen Lite Rung 1 `AdexEph TFNE` circuit** (zero parameter or weight retuning from `a3ef1408`) transmit a temporally locked, contrast-monotonic feedforward visual transient ascending `V1 → V4 → PFC` when a brief, spatially symmetric luminance flash is injected into `V1(M, E)` during `ACTIVE` hold, while **preserving autonomous closed-loop fixation**?

- **Frozen substrate (`LiteR1Params`, untouched):** `i_bg_e_pA = 160.0`, `i_bg_pv_pA = 88.0`, `bg_rate_hz = 80.0`, `bg_weight_nS = 0.85`, `kp_sens_pA = 180.0`, `kd_sens_pA = 55.0`, `d_obs_clip = 8.0`, `max_sens_pA = 340.0`, `tau_readout_s = 0.04`, `motor_gain = 0.45`, `alpha_eph = 0.02 1/ms`.
- **Frozen synaptic weights (`adexeph_tfne.py`, untouched):** local `E→E = 0.35 nS`, `E→PV = 0.75 nS`, `PV→E = 1.60 nS`, `PV→PV = 0.60 nS`; interlaminar `M→S = 12.0 nS`, `S→D = 12.0 nS`, `S→M(PV) = 0.18 nS`; feedforward `V1(S)→V4(M) = 12.0 nS`, `V4(S)→PFC(M) = 12.0 nS`; feedback `D→D = 0.45 nS`.
- **Single principal delta (flash stimulus):** During `ACTIVE` hold (`active_duration_s = 1.0 s`, `50` control steps of `20 ms`, indexed by `env.active_counter` read *before* `env.step(act)`), add spatially symmetric current `+I_flash_pA` equally to all 12 `V1(M, E)` neurons (`net.pool_mask("V1", "M", exc=True)`) **outside** the per-channel `max_sens_pA = 340.0` clamp for **`100 ms`** (`active_step_idx in [15, 19]`, i.e., `t_rel in [300, 400) ms` of `ACTIVE`), preceded by `300 ms` pre-flash `ACTIVE` baseline and followed by `600 ms` post-flash hold. Note: because the flash is identical across all 4 cardinal channels `(0:+x, 1:-x, 2:+y, 3:-y)`, any net motor perturbation arises solely from finite-population spiking asymmetry and closed-loop dynamics.

## 2. Experimental Arms (Paired CRN, `n = 10` seeds `[14111..14120]`)

| Arm | `I_flash_pA` | `alpha_eph` (`1/ms`) | Role |
|---|---:|---:|---|
| `NoFlash` | `0.0` | `0.02` | Exact zero-stimulus baseline & out-of-sample R1 replication |
| `LowFlash` | `80.0` | `0.02` | Intermediate contrast monotonicity test |
| `HighFlash` | `180.0` | `0.02` | Primary flash condition |
| `HighFlash_alpha000` | `180.0` | `0.0` | Paired CRN ephaptic ablation (flash) |
| `NoFlash_alpha000` | `0.0` | `0.0` | Paired CRN ephaptic ablation (matched zero-stimulus baseline) |

Because `FixationBoat` terminates at `active_step = 50` (`1.0 s` post-acquisition) and the flash occurs at `active_step in [15..19]`, if a trial aborts or terminates early before completing the full `[t_flash - 100 ms, t_flash + 500 ms]` window, it is flagged `psth_complete = False` (no silent padding or truncation).

## 3. Causal PSTH & Latency Estimands

All spikes are binned at `1 ms` resolution over `[-100, +500) ms` relative to `t_flash_on` (`active_step = 15`, `psth_pre_steps = 5`, `psth_post_steps = 25` control steps of `20 ms`).

- **Excess firing rate:** For each seed, area (and intralaminar `M/S/D` and `PV` pools recorded for diagnostic breakdown), `Δr_area(t) = r_flash(t) - r_noflash(t)` (in `Hz`).
- **Strictly causal `5 ms` trailing boxcar PSTH:** `Δr_causal(t) = mean(Δr(t-4 : t+1))` (zeros outside available window edge only; guarantees zero backward smearing into `t < 0`).
- **Evoked amplitude `Δr_evoked`:** Mean excess E rate over `[0, 120) ms` post-flash.
- **Recovery tail `Δr_tail`:** Mean excess E rate over `[+200, +500) ms` post-flash (`+100` to `+400 ms` after flash offset).
- **Per-seed cumulative latency `t_20` (ms):** First `1 ms` bin `t ∈ [0, 120)` where cumulative excess E spikes `sum_{k=0}^{t} Δs(k)` reaches `>= 0.20 * total_excess` (where `total_excess = sum_{k=0}^{119} Δs(k)`). If `total_excess <= 0` or any seed yields `NaN`, `R2-G4b` fails closed.
- **Grand-average causal PSTH latencies:** `t_onset` (first `1 ms` bin in `[0, 120)` reaching `>= 20%` of peak grand-average `Δr_causal`; `NaN` if peak `<= 0`) and `t_peak` (`argmax` in `[0, 120)`). Reported alongside `t_20` as a companion sanity check against signed non-monotonic early jitter.

## 4. Six Noncompensatory Qualification Gates (`R2-G1..R2-G6`)

| Gate | Criterion | Pass Rule |
|---|---|---|
| `R2-G1` | Frozen substrate, bitwise parity & zero pre-flash leakage | `alpha = 0.0` triple exact CPU parity (`max|ΔV| == 0.0 mV`, `spike_diff == 0`, `eph_cross_area_edges == 0`); pre-flash (`[-100, 0) ms`) `HighFlash - NoFlash == 0.0 Hz` and `LowFlash - NoFlash == 0.0 Hz` on `10/10` seeds; `psth_complete == True` on `10/10` seeds in all primary arms |
| `R2-G2` | Physiological admissibility & recovery (`HighFlash`, `alpha = 0.02`, `n = 10`) | `all_finite == True` across all 5 arms; trial-averaged area rates `E ∈ [1.0, 25.0] Hz`, `PV ∈ [2.0, 50.0] Hz`, `max_cell_rate < 80.0 Hz`, post-flash recovery `|mean Δr_tail| < 5.0 Hz` in all 3 areas (`V1`, `V4`, `PFC`, with 95% `t_9` CIs reported verbatim) |
| `R2-G3` | Fixation preservation (`HighFlash`, `alpha = 0.02`, `n = 10`) | Valid fixation success `>= 90%` (`>= 9/10`), `mean_active_error < 0.55` (also report `NoFlash` replication & paired `Δerr = HighFlash - NoFlash` with 95% `t_9` CI and exact `2^10 = 1,024` sign-flip `p`) |
| `R2-G4` | Feedforward propagation, ascending latency & contrast monotonicity (`n = 10`) | (a) `mean Δr_evoked(HighFlash) > 2.0 Hz` in `V1`, `V4`, `PFC` with `10/10` seeds positive (`p = 0.001953125`); (b) finite `t_20` on `10/10` seeds, grand-average `mean t_20(V1) < mean t_20(V4) < mean t_20(PFC)` AND paired seed-level `t_20(V4) - t_20(V1) > 0` (two-sided exact sign-flip `p < 0.05`) and `t_20(PFC) - t_20(V4) > 0` (`p < 0.05`); (c) contrast monotonicity `0 < mean Δr_evoked(LowFlash) < mean Δr_evoked(HighFlash)` in all 3 areas |
| `R2-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Paired `(HighFlash - NoFlash)_{α=0.02} - (HighFlash - NoFlash)_{α=0.0}` reported with 95% `t_9` CIs and exact sign-flip `p` (honest observation preserved verbatim); matched `HighFlash`/`NoFlash` at `dt = 0.05 ms` (`seed = 14111`): `all_finite`, `completed`, `max_cell_rate < 80 Hz`, positive `Δr_evoked` in all 3 areas; repeat-run determinism (`seed = 14111`, `HighFlash`): `max_rel_diff <= 0.01` |
| `R2-G6` | Visualization contract `V0–V3` | All 4 PNG figures generated and visually inspected with consistent Okabe–Ito blue=`E` / vermilion=`PV` palette (`V0` schematic + kernel with legend, `V1` 1 s spontaneous raster, `V2` closed-loop trial raster + 2D trajectory + `Radius |p|` and `PFC(D)` readout `|action|`, `V3` 10-seed flash PSTH + contrast/latency atlas) |

## 5. Stop Rule & Scope

- **Zero R1 retuning:** If `HighFlash` breaks fixation (`R2-G3`), fails to propagate (`R2-G4a`), fails ascending latency (`R2-G4b`), or fails recovery (`R2-G2`), STOP and diagnose from `V2/V3` before proposing any change.
- **No advancement to Rung 3 (`fixation longterm habituation`)** until Rung 2 passes all 6 gates and receives independent non-writer `VERDICT: ACCEPT`.
