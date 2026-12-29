# Pre-Execution Specification: Tier 1 `Lite` — Rung 5 (`fixation oglo`)

**Date:** 2026-12-28  
**Author:** HN  
**Status:** `FROZEN_ACCEPTED_BY_CRITIC` (pre-execution critic `51389b5f`: `VERDICT: ACCEPT`, 93/100; P1 & P2 applied before any qualification run on `[14171..14180]`)  
**Parent baseline:** Lite Rung 4 `fixation glo` `v2` (`origin/dev@4d8767b0`, 6/6 gates / 10/10 gate keys PASS, critic `ACCEPT` 93/100; `v1` negative preserved)  
**Engine:** `jaxfne==0.5.19` (`build_adexeph_network("lite")`, `N = 135`, `dt_ms = 0.1`, `decay = "exp"`, `hdp_rule = "ephaptic_field"`)  
**Seed firewall:** Disjoint dev seeds `LITE_R5_DEV_SEEDS_10 = [14171..14180]` (strictly disjoint from R1 `[14101..14110]`, R2 `[14111..14120]`, R3 `[14141..14150]`, R4 `v1` `[14151..14160]`, R4 `v2` `[14161..14170]`, pilots `[14135..14138]`, and the four locked confirmatory ranges `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`).  
**Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json`  
**Figures (`V0–V3`):** `docs/subprojects/omission-techtree/figures/lite_r5_{v0_schematic,v1_spont_raster,v2_closed_loop,v3_atlas}.png` (repo-relative paths stored in receipt)  
**Firewalls:** `empirical_omission_data_accessed = false` · zero oracle omission/stimulus/identity/slot/condition flags in contextual or temporal dynamics · continuous non-reset `state` carry across all `ITI → ACQUISITION → ACTIVE (16.6 s)` epochs.

## 1. Scientific Question & Single Principal Delta

Does adding a **strictly causal, endogenous damped resonator bank (`K = 5` log-spaced periods `0.32–0.80 s`) with online Hebbian tempo weights** on top of the **exact frozen Lite R4 `v2` `AdexEph TFNE + sSTD + Hebbian T[m, n]` substrate** generate **identity-selective, tempo-dependent omission responses** in `PFC` while remaining silent in `V1` and preserving full `R4` backward compatibility (`g_om_pA = 0.0` bitwise parity and `AAAA_dev - AAAA_std` `GLO`) during continuous `16.6 s` autonomous closed-loop fixation?

- **Frozen R1–R4 `v2` substrate (untouched):** `adexeph_tfne.py`, `LiteR1Params`, `LiteR3Params` (`sSTD`: `tau_fast_s = 0.10`, `tau_rec_s = 4.5`, `u_dep = 1.20`, `r_set_hz = 14.0`, `x_min = 0.45`, `50%` `E→E` baseline), `LiteR4Params` (`g_ctx_pA = 640.0`, `g_fb = 0.25`, `tau_r_ctx_s = 0.08`, `r_ctx_base_hz = 10.0`, `y_norm_hz = 8.0`, `env_decay = 0.85`, `onset_gain = 1.4`, `onset_lag_steps = 8`, `tau_rep_s = 0.85`, `th_rep = 1.15`, `th_width = 0.25`, `eta_T = 6.0`, `tau_T_s = 8.0`), and `build_jitted_adexeph_sstd_stepper`. `w_scale` stays **100% identical** to frozen Lite R3/R4.
- **Single principal delta (strictly causal `PFC(M)`-local damped resonator bank, zero oracle flags, zero schedule access, zero slot clocks):**
  1. `K = 5` log-spaced complex damped resonators with periods `T_osc = (0.32, 0.40, 0.50, 0.64, 0.80) s` (`1.25–3.125 Hz`), `damping_cycles = 1.6`, `gamma_k = 1.0 / (damping_cycles * T_k)`, initialized `z_osc = 0 + 0j` at `t = 0`.
  2. Online Hebbian tempo weights `w_osc` (initialized uniform `1/K = 0.20`, constrained to sum `1.0`). Post-chunk update driven strictly by `PFC(M)` causal `onset_sum = onset[0] + onset[1]`:
     - When `onset_sum > 0`: `w_osc <- w_osc + eta_osc * dt_ctrl * onset_sum * max(0, Re(z_osc))`, renormalized to `sum(w_osc) = 1.0` (`eta_osc = 10.0`).
     - `z_osc <- exp((-gamma + 1j * 2*pi / T_osc) * dt_ctrl) * z_osc + kappa_osc * onset_sum` (`kappa_osc = 0.55`).
  3. Pre-chunk temporal expectation readout:
     - `r_temp = sum_k w_osc[k] * max(0, Re(z_osc[k]))`
     - `p_temp = clip((r_temp - th_temp) / th_temp_width, 0.0, 1.0)` (`th_temp = 0.12`, `th_temp_width = 0.25`).
  4. **Identity-specific negative prediction error (evaluated pre-chunk using current pre-chunk `p_temp`/`y_hat` and strictly causal `t - 1` `PFC(M)` activity `y_tgt_prev`):**
     - `y_any_prev = clip(y_tgt_prev[0] + y_tgt_prev[1], 0.0, 1.0)`
     - `e_om[m] = p_temp * (1.0 - y_any_prev) * max(0.0, y_hat[m] - y_tgt_prev[m])`
     - In `C0_NoCtx` (`g_ctx_pA = 0.0`), `T_mat` remains frozen at `0.0` (exact R4 behavior), so `y_hat == 0.0` and `e_om == 0.0` automatically without any special-case flag.
  5. When `g_om_pA = 400.0 pA != 0.0`: add symmetric `+g_om_pA * e_om[m]` equally to `PFC(S, m)` (`6` E neurons per identity; zero net motor torque). Log realized omission current `I_om_realized_pA = g_om_pA * e_om` (mean & peak over `[807..815)`) alongside `g_om_pA`, `stim_pA = 220.0`, and `g_ctx_pA = 640.0`.
  6. **Exact bitwise R4 parity:** Setting `g_om_pA = 0.0` leaves `i_ext`, `w_scale`, `T_mat`, `e_prev`, spikes, and `V_mV` **bit-for-bit identical** (`0.0 mV`) to frozen Lite R4 `v2`.
- **Explicit mechanistic boundary (scope note):** This minimal R5 model has **no** sequence-length/termination predictor (`w_pres`), so `AAA__std` (3-item repeated habituation) is **not** separated from `AAAA_omit` (4-item unexpected omission) by hard gating. `AAA__std` is executed and reported verbatim as a diagnostic boundary control motivating exact sequence-length representation in Rung 6 (`fixation fourglo`).

## 2. Continuous `16.6 s` `OGLO` Timeline, Readout Windows & 12 Paired CRN Conditions

- **Timeline (`dt_ctrl = 0.02 s`, `active_duration_s = 16.6 s`, `830` active steps, `max_total_s = 23.6 s`):**
  - Identical structure to frozen Lite R4 (`seq_start_step = 150`, `n_hab_seqs = 4`, `soa_steps = 25`, `stim_dur_steps = 5`, `seq_period_steps = 145`, `probe_p4_step = 805`).
  - Jitter offsets for `AAAA_jitter_omit` (non-periodic SOAs breaking `0.50 s` rhythm while landing nominal `P4` at `805`):
    - Seq 0: `(0, 33, 52, 86)` · Seq 1: `(0, 17, 51, 70)` · Seq 2: `(0, 35, 53, 84)` · Seq 3: `(0, 18, 49, 82)` · Seq 4 (probe): `(0, 18, 52, 75)`.
- **Readout windows:**
  - **Omission / control window:** `[40, 200) ms` post-probe `P4` onset (`steps [807..815)`, `8` control steps).
  - **R4 `GLO` compatibility window:** `[0, 160) ms` post-probe `P4` onset (`steps [805..813)`, `8` control steps).
  - **Pre-`P4` zero-leakage check window:** `[-100, 0) ms` (`steps [800..805)`).
  - **Stationarity check (`NoStim`):** `early = [150..350)`, `late = [600..800)`.
- **12 paired CRN conditions (`LITE_R5_DEV_SEEDS_10 = [14171..14180]`):**
  1. `AAAA_omit` (`hab=AAAA, probe=AAA_, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  2. `AAAB_omit` (`hab=AAAB, probe=AAA_, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  3. `AAA__std` (`hab=AAA_, probe=AAA_, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400` — **verbatim boundary control**)
  4. `AAAA_std` (`hab=AAAA, probe=AAAA, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  5. `AAAA_dev` (`hab=AAAA, probe=AAAB, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  6. `AAAA_jitter_omit` (`hab=AAAA, probe=AAA_, jitter=True, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  7. `AAAA_coomit` (`hab=AAA_, probe=____, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400` — **silent-probe control: co-omits `P1–P3` as well as `P4`**)
  8. `NoStim` (`hab=____, probe=____, stim_pA=0.0, alpha=0.02, g_ctx=640, g_fb=0.25, g_om=400`)
  9. `C0_AAAA_omit` (`hab=AAAA, probe=AAA_, alpha=0.02, g_ctx=0, g_fb=0, g_om=400`)
  10. `C0_AAAB_omit` (`hab=AAAB, probe=AAA_, alpha=0.02, g_ctx=0, g_fb=0, g_om=400`)
  11. `Alpha0_AAAA_omit` (`hab=AAAA, probe=AAA_, alpha=0.0, g_ctx=640, g_fb=0.25, g_om=400` — **verbatim ephaptic ablation**)
  12. `Alpha0_AAA__std` (`hab=AAA_, probe=AAA_, alpha=0.0, g_ctx=640, g_fb=0.25, g_om=400` — **verbatim ephaptic ablation**)

## 3. Estimands & Six Noncompensatory Gates (`R5-G1..R5-G6`)

- `id_bias(cond) = PFC(S, A) - PFC(S, B)` (mean Hz over `[807..815)`, `6` E neurons per identity).
- Exact two-sided paired sign-flip `p`-value (`n = 10`, `2^10 = 1024` permutations) on independent seeds.

| Gate | Criterion | Pass Rule |
|---|---|---|
| `R5-G1` | R4 parity, `psth_complete`, zero aborts & zero future-stimulus leakage | `g_om_pA = 0.0` vs R4 `v2`: `max|ΔV| == 0.0`, `spike_diff == 0`; `eph_cross_area_edges == 0`; `all_psth_complete == True`; `total_aborts == 0`; pre-`P4` `[-100, 0) ms` `max|Δr(AAAA_omit - AAAA_std)| == 0.0` & `max|Δr(AAAA_dev - AAAA_std)| == 0.0 Hz` |
| `R5-G2` | Physiological admissibility, bounds & `NoStim` stationarity | `all_finite == True` (all 12 conditions), `E ∈ [1, 25] Hz`, `PV ∈ [2, 50] Hz`, `max_cell_rate < 80 Hz`, `x_syn ∈ [0.45, 1.0]`, `y_hat ∈ [0.0, 1.0]`, `p_temp ∈ [0.0, 1.0]`, `NoStim` E drift `|mean(r_late - r_early)| < 1.5 Hz`, `NoStim` mean `p_temp` and mean `e_om` in `[807..815)` `< 0.05` |
| `R5-G3` | Continuous `16.6 s` fixation preservation | `>= 9/10` complete in every one of the 12 conditions, `mean_active_error < 0.50` across all 12 conditions |
| `R5-G4a` | Endogenous tempo entrainment specificity (`p_temp` in `[807..815)`) | `mean p_temp(AAAA_omit) > 0.30`, `mean p_temp(AAAB_omit) > 0.30`, `mean(p_temp(AAAA_omit) - p_temp(AAAA_jitter_omit)) > 0.20` (`p < 0.05`), `mean(p_temp(AAAA_omit) - p_temp(AAAA_coomit)) > 0.25` (`p < 0.05`), `mean p_temp(NoStim) < 0.05` |
| `R5-G4b` | Unexpected omission vs controls & `V1` sensory silence (`[807..815)`) | `mean(PFC(AAAA_omit) - PFC(NoStim)) > 1.0 Hz` (`p < 0.05`), `mean(PFC(AAAB_omit) - PFC(NoStim)) > 1.0 Hz` (`p < 0.05`), `mean(PFC(AAAA_omit) - PFC(AAAA_jitter_omit)) > 1.0 Hz` (`p < 0.05`), `mean(PFC(AAAA_omit) - PFC(AAAA_coomit)) > 1.0 Hz` (`p < 0.05`), `mean(V1(AAAA_dev) - V1(AAAA_omit)) > 1.0 Hz` (`p < 0.05`), `mean(V1(AAAA_std) - V1(AAAA_omit)) > 0.5 Hz` (`p < 0.05`) |
| `R5-G4c` | Identity-selective omission flip & `C0_NoCtx` necessity (`[807..815)`) | `mean(id_bias(AAAA_omit) - id_bias(AAAB_omit)) > 4.0 Hz` (`>= 8/10` positive, `p < 0.05`) with `mean id_bias(AAAA_omit) > 0.0` and `mean id_bias(AAAB_omit) < 0.0`; `C0_NoCtx` collapses omission: `mean(PFC(AAAA_omit) - PFC(C0_AAAA_omit)) > 1.0 Hz` (`p < 0.05`), `mean(PFC(AAAB_omit) - PFC(C0_AAAB_omit)) > 1.0 Hz` (`p < 0.05`), and `mean((id_bias(AAAA_omit) - id_bias(AAAB_omit)) - (id_bias(C0_AAAA_omit) - id_bias(C0_AAAB_omit))) > 3.0 Hz` (`p < 0.05`) |
| `R5-G4d` | R4 `GLO` backward compatibility (`[805..813)`) | `mean(V1(AAAA_dev) - V1(AAAA_std)) > 0.5 Hz` (`p < 0.05`) & `mean(PFC(AAAA_dev) - PFC(AAAA_std)) > 1.0 Hz` (`p < 0.05`); `R5-G4 = G4a ∧ G4b ∧ G4c ∧ G4d`. `AAA__std` (`AAAA_omit - AAA__std`), `Alpha0` ephaptic ablation, and realized `I_om_realized_pA` are reported verbatim (un-gated) |
| `R5-G5` | `dt = 0.05 ms` robustness & exact determinism | `3`-seed `dt = 0.05 ms` on `[14171..14173]` (`AAAA_omit`, `AAAB_omit`, `AAAA_jitter_omit`, `AAAA_coomit`, `NoStim`): `3/3` completed, `0` aborts, `all_finite`, `max_cell_rate < 80 Hz`, positive mean `PFC(AAAA_omit) - PFC(NoStim)` and positive mean `id_bias(AAAA_omit) - id_bias(AAAB_omit)`; repeat-run (`AAAA_omit`, `14171`) `max_rel_diff <= 0.01` |
| `R5-G6` | Visualization contract `V0–V3` & firewall | All 4 Okabe–Ito PNGs generated (repo-relative paths in receipt) and visually inspected; `empirical_omission_data_accessed == false`; zero locked confirmatory seed overlap |

---

## 4. Lineage `v2` Addendum (Preserving `v1` Negative Receipt Verbatim; Zero Gate Relaxations)

- **Preserved `v1` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json`, seeds `[14171..14180]`, `g_om_pA = 400.0`, `damping_cycles = 1.6`, `kappa_osc = 0.55`, `th_temp = 0.12`, `om_lag_steps = 0`):** `passed = false` (`9/10` gate keys `True`: `R5-G1, G2, G3, G4, G4a, G4b, G4c, G4d, G6` `True`; `R5-G5` `False`). All `120/120` `dt = 0.1 ms` trials completed with `0` aborts, exact `0.0` R4 cross-path parity, exact `0.0` repeat-run diff, exact `0.0` pre-`P4` leakage, and strong `R5-G4a–d` effects (`id_flip = +14.479 Hz`, `p = 0.00391`). `R5-G5` failed on a single `dt = 0.05 ms` gaze abort (`seed 14172 / AAAA_omit`, `ok = False, ab = 1, max_cell_rate = 12.3 Hz`), leaving `14/15` `dt = 0.05 ms` trials completed with `0` aborts.
- **Lineage `v2` single principal delta:**
  - `g_om_pA`: `400.0 → 300.0 pA` (cutting `PFC(S) → PFC(D)` motor-perturbation variance by `~44%` while retaining `v1`'s proven resonator `(damping_cycles = 1.6, kappa_osc = 0.55, th_temp = 0.12, om_lag_steps = 0)`).
- **Fresh disjoint dev seeds:** `LITE_R5_V2_DEV_SEEDS_10 = [14181..14190]` (strictly disjoint from R1–R4, R5 `v1` `[14171..14180]`, pilots `[14135..14138]`, and the four locked confirmatory ranges `[14127..14134]`, `[15127..15134]`, `[16127..16134]`, `[17127..17134]`).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json` (`schema = "techtree_lite_r5_oglo_v2"`, `parent_negative_receipt = "works/fixation-oglo/data/techtree_lite_r5_oglo_v1.json"`). All six noncompensatory gates `R5-G1..R5-G6` (including `R5-G4a..d` and `R5-G5`) remain **100% unchanged**.

---

## 5. Lineage `v3` Addendum (Preserving `v1` & `v2` Negative Receipts Verbatim; Zero Gate Relaxations)

- **Preserved `v2` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v2.json`, seeds `[14181..14190]`, `g_om_pA = 300.0`, `e_om_thr = 0.0`):** `passed = false` (`5/10` gate keys `True`: `R5-G2, G3, G4d, G5, G6` `True`; `R5-G1, G4, G4a, G4b, G4c` `False`). `R5-G5` passed (`15/15` `dt = 0.05 ms` trials, `0` aborts, `repeat_run_max_rel_diff = 0.0`), but reducing `g_om_pA` to `300.0 pA` weakened `PFC(AAAA_omit)` below significance (`-NoStim = +0.382 Hz`, `p = 0.637`) and `1/120` `dt = 0.1 ms` trial aborted (`AAAB_omit`, `9/10` completed). Notably, un-gated ephaptic coupling boosted `PFC` on `AAA__std` in both independent 10-seed cohorts (`v1`: `+3.420 Hz`, `7/10`, `p = 0.04492`; `v2`: `+4.080 Hz`, `10/10`, `p = 0.00195`).
- **Lineage `v3` single principal delta:** Keep `v1`'s proven resonator `(damping_cycles = 1.6, kappa_osc = 0.55, th_temp = 0.12, om_lag_steps = 0)` untouched and apply a supralinear dendritic coincidence threshold `e_om_thr = 0.15` on the omission current drive (`e_om_drive = clip((e_om - 0.15) / 0.85, 0, 1)`) with `g_om_pA = 480.0 pA`, suppressing subthreshold habituation-epoch motor noise while sharpening genuine omission contrast. Realized `i_om_realized_*_pA` logs `g_om_pA * e_om_drive`. `_paired_contrast` now returns `NaN` (never `0.0`) if any difference is non-finite.
- **Fresh disjoint dev seeds:** `LITE_R5_V3_DEV_SEEDS_10 = [14191..14200]` (`dt = 0.05 ms` on `[14191..14193]`, repeat-run on `14191`).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json` (`schema = "techtree_lite_r5_oglo_v3"`). All six noncompensatory gates `R5-G1..R5-G6` remain **100% unchanged**.

---

## 6. Lineage `v4` Addendum (Pre-Registered `n = 20` Power Upgrade; Preserving `v1–v3` Verbatim; Zero Gate Relaxations)

- **Preserved `v3` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v3.json`, seeds `[14191..14200]`, `e_om_thr = 0.15`, `g_om_pA = 480.0`):** `passed = false` (`7/10` gate keys `True`: `R5-G1, G2, G3, G4a, G4c, G5, G6` `True`; `R5-G4, G4b, G4d` `False`). `v3` achieved **`135/135` completed trials with `0` aborts** across both `dt = 0.1 ms` (`120/120`, `max final_radius = 0.507`) and `dt = 0.05 ms` (`15/15`, `max_cell_rate = 13.0 Hz`, `id_flip = +28.82 Hz`), exact `0.0` R4 parity, exact `0.0` pre-`P4` leakage, exact `0.0` repeat-run diff, and `id_flip = +16.771 Hz` (`10/10`, `p = 0.00195`). It missed `p < 0.05` on 3 of 14 simultaneous `160 ms` single-window contrasts (`PFC AAAA_omit - NoStim = +1.701 Hz, p = 0.1875`; `AAAB_omit - NoStim = +1.684 Hz, p = 0.1211`; `R4 compat PFC dev - std = +1.424 Hz, p = 0.1211`). Un-gated ephaptic `PFC(AAA__std - Alpha0)` replicated `3/3` (`v1`: `+3.420`, `p = 0.04492`; `v2`: `+4.080`, `p = 0.00195`; `v3`: `+3.455`, `p = 0.00586`; `26/30` seeds positive).
- **Lineage `v4` single change (sample-size power upgrade ONLY, zero parameter retuning, zero gate relaxations):**
  - Keep `v3`'s exact physics (`damping_cycles = 1.6, kappa_osc = 0.55, th_temp = 0.12, om_lag_steps = 0, e_om_thr = 0.15, g_om_pA = 480.0`) untouched.
  - Upgrade to fresh disjoint **`LITE_R5_V4_DEV_SEEDS_20 = [14201..14220]`** (`n = 20`; exact vectorized `2^20` two-sided paired sign-flip `p`; `R5-G3` `>= 18/20` complete = `90%`; `R5-G4c` `>= 16/20` positive = `80%`). `dt = 0.05 ms` check on `[14201..14203]`, repeat-run determinism check on `14201`.
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v4.json` (`schema = "techtree_lite_r5_oglo_v4"`, `parent_negative_receipts = [v1, v2, v3]`). All six noncompensatory gates `R5-G1..R5-G6` remain **100% unchanged**.
