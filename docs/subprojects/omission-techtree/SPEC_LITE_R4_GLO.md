# Pre-Execution Specification: Tier 1 `Lite` — Rung 4 (`fixation glo`)

**Date:** 2026-12-28  
**Author:** HN  
**Status:** `FROZEN_ACCEPTED_BY_CRITIC` (pre-execution critic `5e2882af`: `VERDICT: ACCEPT`, 92/100; P1 & P2 applied before any qualification run on `[14151..14160]`)  
**Parent baseline:** Lite Rung 3 `fixation longterm habituation` (`origin/dev@cbdc030f`, 6/6 gates / 9/9 sub-gates PASS, critic `ACCEPT` 95/100)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("lite")`, `N = 135`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `LITE_R4_DEV_SEEDS_10 = [14151..14160]` (strictly disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, R3 `[14141..14150]`, pilot `[14135, 14136]`, and locked confirmatory `[14127..14134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_lite_r4_glo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/lite_r4_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (repo-relative paths stored in receipt)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle stimulus/identity/slot/condition flags in contextual dynamics · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE (16.6 s)` epochs.

## 1. Scientific Question & Single Principal Delta

Does adding a **strictly causal `PFC` associative transition memory (`T[m, n] ∈ [0, 1]`, `2 × 2`) with lateral switch-inhibition and symmetric coincidence-gated positive prediction-error current** on top of the **exact frozen Lite R3 `AdexEph TFNE + sSTD` substrate** produce separable **local (`LO`)** and **global (`GO`)** oddball responses in a continuous non-reset `2 × 2` local–global paradigm while preserving unbroken `16.6 s` autonomous closed-loop fixation?

- **Frozen R1–R3 substrate (untouched):** `adexeph_tfne.py`, `LiteR1Params`, `LiteR3Params` (`sSTD`: `tau_fast_s = 0.10`, `tau_rec_s = 4.5`, `u_dep = 1.20`, `r_set_hz = 14.0`, `x_min = 0.45`, non-habituating foveal gaze drive, `50%` `E→E` baseline fraction), and `build_jitted_adexeph_sstd_stepper`. `w_scale` is kept **100% identical** to Lite R3 so the foveal gaze relay is never attenuated.
- **Push-pull symmetric stimulus streams (zero net motor torque):**
  - Identity `A`: symmetric `+stim_pA` (`220.0 pA`, outside `max_sens_pA = 340.0` clamp, depressed by `x_syn` when `u_dep > 0`) on `V1(M, E)` channels `(0, 1)` (`+x, -x`, `6` neurons).
  - Identity `B`: symmetric `+stim_pA` (`220.0 pA`) on `V1(M, E)` channels `(2, 3)` (`+y, -y`, `6` neurons).
  - Across the hierarchy, identity `A` / `B` map to the same channel-preserving `(0, 1)` / `(2, 3)` excitatory pools (`6` E neurons each) in `PFC(M)`, `PFC(S)`, and `V4(S)`.
- **Single principal delta (strictly causal `PFC` transition memory, zero oracle flags, zero slot clocks):**
  1. Smoothed causal `PFC(M)` group rate (`6` E neurons per identity): `r_pfc_f <- exp(-dt_ctrl / tau_r_ctx_s) * r_pfc_f + (1 - exp(-dt_ctrl / tau_r_ctx_s)) * r_pfc_inst`, with `tau_r_ctx_s = 0.08 s`; excess `y_obs = max(0, r_pfc_f - 10.0 Hz)`; normalized `y_tgt = clip(y_obs / 8.0 Hz, 0.0, 1.0)`.
  2. Smooth continuous adapting onset detector + `160 ms` metabotropic lag + repetition plateau (calibrated in Pilot `P6`, `10/10` clean `phi4` stability):
     - `onset = 1.4 * max(0.0, y_tgt - y_env)`, `y_env <- max(0.85 * y_env, y_tgt)`
     - Delayed FIFO buffer `onset_lag_steps = 8` (`160 ms`) drives `c_rep <- exp(-dt_ctrl / 0.85) * c_rep + onset_delayed`
     - Plateau gate: `phi = clip((c_rep - 1.15) / 0.25, 0.0, 1.0)`.
  3. Causal `2 × 2` Hebbian transition matrix `T[m, n] ∈ [0, 1]` (initialized `0.0` at `t = 0`, `A ↔ B` symmetric, sequence-order sensitive):
     - Pre-chunk readout: `p_sw_0 = T[0, 1]`, `p_st_0 = T[0, 0] * (1 - p_sw_0)`, `p_sw_1 = T[1, 0]`, `p_st_1 = T[1, 1] * (1 - p_sw_1)`; `y_hat = clip([phi[0]*p_st_0 + phi[1]*p_sw_1, phi[1]*p_st_1 + phi[0]*p_sw_0], 0.0, 1.0)`.
     - Post-chunk Hebbian update (only when `g_ctx_pA != 0.0`): `T <- clip(exp(-dt_ctrl / 8.0) * T + 6.0 * dt_ctrl * outer(phi, y_tgt), 0.0, 1.0)`.
  4. Symmetric coincidence-gated positive prediction-error current (`e_prev = max(0.0, y_tgt - y_hat)` from `t-1` spikes):
     - When `g_ctx_pA = 320.0 pA != 0.0`: add `+g_ctx_pA * e_prev[m]` equally to `PFC(S, m)` (`6` neurons), and when `g_fb = 0.65 != 0.0`, add `+g_fb * g_ctx_pA * e_prev[m]` equally to `V4(S, m)` (`6` neurons).
     - **Exact bitwise reduction:** Setting `g_ctx_pA = 0.0` (`C0_NoCtx`) leaves `i_ext` and `w_scale` **bit-for-bit identical** (`0.0 mV`) to frozen Lite R3!
- **Explicit scope note:** `T[m → n]` distinguishes `AAAA` vs `AAAB` (and `BAAA`, since `phi[A] == 0` at `P1 = B`) via sequence-order transition association without requiring an exact slot counter. Distinguishing arbitrary exact sequence lengths (`k = 3` vs `k = 4`) is reserved for Rung 6 (`fixation fourglo`).

## 2. Continuous `16.6 s` `2 × 2` GLO Timeline & Paired CRN Arms

- **Timeline (`dt_ctrl = 0.02 s`, `active_duration_s = 16.6 s`, `830` active steps, `max_total_s = 23.6 s`):**
  - Quiet pre-sequence hold: `steps [0..149]` (`3.0 s`).
  - `4` habituation sequences + `1` final probe sequence (`5` total), each 4 items `(P1, P2, P3, P4)` with `stim_dur = 5` steps (`100 ms`), `SOA = 25` steps (`0.50 s`), `seq_period = 145` steps (`2.90 s`; `1.30 s` silent gap).
  - Probe `P4` onset at `active_step = 805` (`16.10 s`); trailing hold `25` steps (`0.50 s`) to `16.60 s`.
  - Evoked readout window: `[0, 160) ms` (`8` control steps `[805..813)`) post-probe `P4` onset.
- **Four physically matched `2 × 2` GLO conditions (paired CRN per seed):**
  - `AAAA_std` (`LS / GS`): hab `AAAA`, probe `AAAA` (`P4 = A`).
  - `AAAA_dev` (`LO / GO`): hab `AAAA`, probe `AAAB` (`P4 = B`).
  - `AAAB_std` (`LO / GS`): hab `AAAB`, probe `AAAB` (`P4 = B`).
  - `AAAB_dev` (`LS / GO`): hab `AAAB`, probe `AAAA` (`P4 = A`).
- **Arm battery (`LITE_R4_DEV_SEEDS_10 = [14151..14160]`, `alpha = 0.02` unless noted):**
  - `Full` (`u_dep = 1.20, g_ctx_pA = 320.0, g_fb = 0.65`) — all 4 GLO conditions + `NoStim_Full` (`stim_pA = 0.0`).
  - `C0_NoCtx` (`u_dep = 1.20, g_ctx_pA = 0.0, g_fb = 0.0`) — all 4 GLO conditions (exact R3 falsifier).
  - `NoSTD` (`u_dep = 0.0, g_ctx_pA = 320.0, g_fb = 0.65`) — all 4 GLO conditions (`sSTD` falsifier).
  - `NoFB` (`u_dep = 1.20, g_ctx_pA = 320.0, g_fb = 0.0`) — all 4 GLO conditions (top-down `V4` feedback ablation).
  - `Full_alpha000` (`alpha = 0.0, u_dep = 1.20, g_ctx_pA = 320.0, g_fb = 0.65`) — all 4 GLO conditions (paired CRN ephaptic ablation).

## 3. Estimands & Six Noncompensatory Gates (`R4-G1..R4-G6`)

- `GO_on_A = R(AAAB_dev) - R(AAAA_std)` · `GO_on_B = R(AAAA_dev) - R(AAAB_std)` · `GO_mean = 0.5 * (GO_on_A + GO_on_B)`
- `LO_in_GS = R(AAAB_std) - R(AAAA_std)` · `LO_in_GO = R(AAAA_dev) - R(AAAB_dev)` · `LO_mean = 0.5 * (LO_in_GS + LO_in_GO)`
- Hierarchy × Oddball interaction: `(GO_mean(PFC) - GO_mean(V1)) - (LO_mean(PFC) - LO_mean(V1))` (reported verbatim with 95% `t_9` CI & exact sign-flip `p`).
- `NoStim_Full` stationarity: `r_late - r_early` (`early = [150..350)`, `late = [600..800)`).

| Gate | Criterion | Pass Rule |
|---|---|---|
| `R4-G1` | Frozen R3 parity, `psth_complete`, zero aborts & zero future-stimulus leakage | `g_ctx_pA = 0.0` vs R3: `max|ΔV| == 0.0`, `spike_diff == 0`; `eph_cross_area_edges == 0`; `all_psth_complete == True`; `total_aborts == 0`; pre-`P4` `[-100, 0) ms` `max|Δr(AAAA_dev - AAAA_std)| == 0.0` & `max|Δr(AAAB_dev - AAAB_std)| == 0.0 Hz` across all paired arms |
| `R4-G2` | Physiological admissibility, bounds & `NoStim_Full` stationarity | `all_finite == True` (all arms), `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz`, `max_cell_rate < 80 Hz`, `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `NoStim_Full` E drift `|mean(r_late - r_early)| < 1.5 Hz`, `NoStim_Full` mean `y_hat` at exact onset step `805` `< 0.05` |
| `R4-G3` | Continuous `16.6 s` fixation preservation | `>= 9/10` complete in every `Full` GLO condition and `NoStim_Full`, `mean_active_error < 0.50` |
| `R4-G4a` | Internal context prediction dissociation (`y_hat` at onset step `805`, `n = 10`) | `mean(y_hat_A(AAAA) - y_hat_A(AAAB)) > 0.30` & `mean(y_hat_B(AAAB) - y_hat_B(AAAA)) > 0.30` (`>= 8/10` positive, exact sign-flip `p < 0.05` each; evaluated at exact `active_step == 805` prior to `P4` spikes) |
| `R4-G4b` | Local oddball (`LO`) in `V1` & `sSTD` necessity | `mean LO_mean(V1, Full) > 1.0 Hz` (`p < 0.05`) & `mean(LO_mean(V1, Full) - LO_mean(V1, NoSTD)) > 0.5 Hz` (`p < 0.05`) |
| `R4-G4c` | Global oddball (`GO`) in `PFC` & contextual necessity | `mean GO_mean(PFC, Full) > 1.0 Hz` (`p < 0.05`), `mean GO_on_B(PFC, Full) > 1.0 Hz` (`p < 0.05`), & `mean(GO_mean(PFC, Full) - GO_mean(PFC, C0_NoCtx)) > 0.8 Hz` (`p < 0.05`); `GO_on_A` is intentionally reported verbatim (un-gated) due to local `A` `sSTD` adaptation asymmetry |
| `R4-G4d` | Coincidence-gated surprise-current dissociation (`mean e_prev` over `[805..813)`) | `mean(e_B(AAAA_dev) - e_B(AAAB_std)) > 0.15` (`p < 0.05`) & `mean(e_A(AAAB_dev) - e_A(AAAA_std)) > 0.05` (`p < 0.05`); `R4-G4 = G4a ∧ G4b ∧ G4c ∧ G4d` (`GO_on_A`, `NoFB`, & interaction reported verbatim) |
| `R4-G5` | Paired CRN ephaptic ablation, `dt = 0.05 ms` & determinism | Ablation reported verbatim; 3-seed `dt = 0.05 ms` (first 3 dev seeds; `v1`: `[14151..14153]`, `v2`: `[14161..14163]`): `3/3` completed, `0` aborts, `all_finite`, `max_cell_rate < 80 Hz`, positive mean `LO_mean(V1)` & `GO_mean(PFC)`; repeat-run (`Full / AAAA_dev`, first dev seed) `max_rel_diff <= 0.01` |
| `R4-G6` | Visualization contract `V0–V3` (repo-relative paths) | All 4 Okabe–Ito PNGs generated and visually inspected |

---

## 4. Lineage `v2` Addendum (Preserving `v1` Negative Receipt Verbatim; Zero Gate Relaxations)

- **Preserved `v1` outcome (`works/fixation-oglo/data/techtree_lite_r4_glo_v1.json`, seeds `[14151..14160]`, `g_ctx_pA = 320.0`, `g_fb = 0.65`):** `passed = false` (`8/9` sub-gates `True`: `R4-G1, G2, G3, G4a, G4b, G4d, G5, G6` `True`; `R4-G4c` `False`: `PFC GO_mean = +0.920 Hz, p = 0.00781` vs `> 1.0 Hz`; `GO_on_B = +1.094 Hz, p = 0.06641` vs `< 0.05`; `Full - C0 = +0.512 Hz, p = 0.24609` vs `> 0.8 Hz`). Strong `g_fb = 0.65` fed `V4(S)` spikes forward into `PFC(M)` during `Seq 1..4`, raising `T[A→B]` noise (`0.262` in `AAAA`; `NoFB` reached `PFC GO_mean = +1.328 Hz` vs `Full` `+0.920 Hz`).
- **Lineage `v2` single principal delta:**
  - `g_ctx_pA`: `320.0 → 640.0 pA` (symmetric surprise current on `PFC(S, m)`).
  - `g_fb`: `0.65 → 0.25` (modest physiological `V4(S)` feedback current `160 pA`, reducing `V4→PFC` loop noise).
- **Fresh disjoint dev seeds:** `LITE_R4_V2_DEV_SEEDS_10 = [14161..14170]` (strictly disjoint from R1–R3, pilot `[14135, 14136]`, R4 `v1` `[14151..14160]`, and locked confirmatory `[14127..14134]`).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r4_glo_v2.json` (`schema = "techtree_lite_r4_glo_v2"`). All six noncompensatory gates `R4-G1..R4-G6` (including `R4-G4a..d`) remain **100% unchanged**.
