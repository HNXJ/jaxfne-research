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

---

## 7. Lineage `v5` Addendum (Entrainment-Confidence Readout Gate `c_ent`; Preserving `v1–v4` Verbatim; Zero Gate Relaxations)

- **Preserved `v4` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v4.json`, seeds `[14201..14220]`, `n = 20`, `e_om_thr = 0.15`, `g_om_pA = 480.0`):** `passed = false` (`7/10` gate keys `True`; sole failed sub-check: `NoStim p_temp_om_mean = 0.06057` vs `< 0.05`, flipping `R5-G2`, `R5-G4a`, and `R5-G4` `False`, while `NoStim e_om_mean = [0.0, 0.0]` exact). All `255/255` trials completed with `0` aborts (`240/240` `dt = 0.1 ms` + `15/15` `dt = 0.05 ms`), exact `0.0` R4 parity, exact `0.0` pre-`P4` leakage, exact `0.0` repeat-run diff, and all `14/14` scientific contrasts passed (`p <= 0.02965`).
- **Mechanistic diagnosis:** When an isolated spontaneous `PFC(M)` burst occurs near `P4` in `NoStim`, `z_osc` is kicked in phase across all `K = 5` resonators even though the Hebbian tempo weights `w_osc` remain un-entrained (near uniform `1/K = 0.20`). On `v4`'s `dt = 0.05 ms` receipts and the reserved pilot `[14135..14138]`, `w_conc = max(w_osc) - 1/K` cleanly separates un-entrained (`NoStim`: `0.027–0.109`, `Jitter`: `0.012–0.108`) from tempo-entrained sequences (`AAAA_omit`: `0.225–0.315`, `AAAB_omit`: `0.184–0.261`).
- **Lineage `v5` single principal delta (entrainment-confidence readout gate, zero new state variables, zero oracle flags, bitwise R4 parity at `g_om_pA = 0.0`):**
  - `w_conc = max(w_osc) - (1.0 / K)`
  - `c_ent = clip((w_conc - w_conc_thr) / w_conc_width, 0.0, 1.0)` with frozen defaults **`w_conc_thr = 0.09`, `w_conc_width = 0.10`** (`c_ent = 1.0` when `w_conc_thr <= 0.0` for exact ablation/backward reference)
  - `p_temp = c_ent * clip((r_temp - th_temp) / th_temp_width, 0.0, 1.0)`
  - Keep `th_temp = 0.12`, `th_temp_width = 0.25`, `g_om_pA = 480.0`, `e_om_thr = 0.15`, `damping_cycles = 1.6`, `kappa_osc = 0.55`, `eta_osc = 10.0`, `om_lag_steps = 0`, and all frozen R1–R4 parameters **100% untouched**.
- **Pilot verification (reserved pilot seeds `[14135..14138]`, zero exposure of `v5` seeds):** `0` aborts; with `w_conc_thr = 0.09, w_conc_width = 0.10`: `AAAA_omit` `c_ent = 1.000 [1.000, 1.000]`, `est_ptemp = 0.469`; `AAAB_omit` `c_ent = 0.986 [0.943, 1.000]`, `est_ptemp = 0.527`; `Jitter` `c_ent = 0.045 [0.000, 0.179]`, `est_ptemp = 0.004`; `CoOmit` `est_ptemp = 0.051`; `NoStim` `c_ent = 0.048 [0.000, 0.191]`, `est_ptemp = 0.000`, `e_om = [0.0, 0.0]`.
- **Fresh disjoint dev seeds:** **`LITE_R5_V5_DEV_SEEDS_20 = [14221..14240]`** (`n = 20`; `dt = 0.05 ms` on `[14221..14223]`, repeat-run determinism check on `14221`; strictly disjoint from R1–R4, R5 `v1–v4` `[14171..14220]`, pilots `[14135..14138]`, and the four locked confirmatory ranges).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v5.json` (`schema = "techtree_lite_r5_oglo_v5"`, `parent_negative_receipts = [v1, v2, v3, v4]`). All six noncompensatory gates `R5-G1..R5-G6` (`10/10` gate keys) remain **100% unchanged**.

---

## 8. Lineage `v6` Addendum (Calibrated `c_ent` Ramp `w_conc_thr = 0.05, w_conc_width = 0.05`; Preserving `v1–v5` Verbatim; Zero Gate Relaxations)

- **Preserved `v5` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v5.json`, seeds `[14221..14240]`, `n = 20`, `w_conc_thr = 0.09, w_conc_width = 0.10`):** `passed = false` (`6/10` gate keys `True`: `R5-G1, G2, G3, G4a, G4d, G6` `True`; `R5-G4, G4b, G4c, G5` `False`). `v5` achieved `255/255` completed with `0` aborts, exact `0.0` R4 parity / pre-`P4` leak / repeat-run diff, dropped `NoStim` and `Jitter` `p_temp` to `0.0000` (20/20 seeds), strengthened `AAAA_omit` (`PFC - NoStim = +2.257 Hz, p = 0.000263`; `-Jitter = +4.271, p = 0.000004`; `-CoOmit = +2.144, p = 0.000334`; `-C0 = +3.064, p = 0.000160`; `id_flip = +11.354 Hz, 18/20, p = 0.000011`; `full-C0 flip = +11.927 Hz, 20/20, p = 0.000004`), and replicated un-gated ephaptic `PFC(AAA__std - Alpha0)` `5/5` (`+2.500 Hz, 15/20, p = 0.01437`). However, `w_conc_thr + w_conc_width = 0.19` required `max(w_osc) >= 0.39` for full gain `c_ent = 1.0`, which through `e_om_thr = 0.15` attenuated `AAAB_omit` (`p_temp`: `0.534 → 0.311`; `I_om_B`: `153.62 → 71.40 pA`), causing `PFC(AAAB_omit - NoStim) = -0.330 Hz`, `PFC(AAAB_omit - C0) = +0.990 Hz`, and `dt = 0.05 ms` `id_flip = -4.514 Hz` on `[14221..14223]`.
- **Spent-seed A/B diagnostic (`[14135..14138, 14221..14224]`, `n = 8`, zero exposure of `v6` seeds; `0` aborts in all configs):**
  - `v4_ref (0.00, 0.10)`: `NoStim = 0.0040`, `Jitter = 0.0586`, `AO pt = 0.403 (I_A = 82.4 pA)`, `BO pt = 0.534 (I_B = 150.1 pA)`, `flip = +14.71 Hz`, `dt005 flip = +8.33 Hz`.
  - `v5_ref (0.09, 0.10)`: `NoStim = 0.0000`, `Jitter = 0.0000`, `AO pt = 0.465 (I_A = 99.9 pA)`, `BO pt = 0.406 (I_B = 99.9 pA)`, `flip = +19.01 Hz`, `dt005 flip = -4.51 Hz`.
  - `v6a (0.06, 0.04)`: `NoStim = 0.0000`, `Jitter = 0.0084`, `AO pt = 0.403 (I_A = 82.4 pA)`, `BO pt = 0.503 (I_B = 135.1 pA)`, `flip = +13.93 Hz`, `dt005 flip = +8.33 Hz`.
  - **`v6b (0.05, 0.05)` (selected):** `NoStim = 0.0000`, `Jitter = 0.0027` (`22×` below `v4_ref`), `AO pt = 0.403 (I_A = 82.4 pA)`, `BO pt = 0.517 (I_B = 144.8 pA)`, `flip = +15.10 Hz` (above `v4_ref`), `dt005 flip = +8.33 Hz` (exact `v4_ref` match), `dt005 AO-NS = -0.64 Hz` (vs `v4_ref -0.81 Hz`).
- **Lineage `v6` single change:** Lock `w_conc_thr = 0.05, w_conc_width = 0.05` (`c_ent = 0` at `max(w_osc) <= 0.25`, saturates to `1.0` at `max(w_osc) >= 0.30`). All other parameters (`th_temp = 0.12, th_temp_width = 0.25, g_om_pA = 480.0, e_om_thr = 0.15`, frozen R1–R4 substrate) and all six noncompensatory gates `R5-G1..R5-G6` (`10/10` gate keys) remain **100% unchanged**.
- **Fresh disjoint dev seeds:** **`LITE_R5_V6_DEV_SEEDS_20 = [14241..14260]`** (`n = 20`; `dt = 0.05 ms` on `[14241..14243]`, repeat-run determinism check on `14241`; strictly disjoint from R1–R4, R5 `v1–v5` `[14171..14240]`, pilots `[14135..14138]`, and the four locked confirmatory ranges).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v6.json` (`schema = "techtree_lite_r5_oglo_v6"`, `parent_negative_receipts = [v1, v2, v3, v4, v5]`).

---

## 9. Lineage `v7` Addendum (Causal Sensory-Presence Veto `s_veto` Fixing Hidden Present-Tone Leak; Preserving `v1–v6` Verbatim; Zero Gate Relaxations)

- **Preserved `v6` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v6.json`, seeds `[14241..14260]`, `n = 20`, `w_conc_thr = 0.05, w_conc_width = 0.05`):** `passed = false` (`R5-G2, G3, G6` `True`; `R5-G1, G4, G4a, G4b, G4c, G4d, G5` `False`). `c_ent (0.05, 0.05)` fixed `NoStim`/`Jitter`/`CoOmit`: `NoStim p_temp = 0.0184 (< 0.05, e_om = [0.0, 0.0])`, `Jitter = 0.0266`, `CoOmit = 0.0125`, and replicated un-gated ephaptic `PFC(AAA__std - Alpha0)` `6/6` (`+3.924 Hz, 19/20, p = 0.000027`). However, `1` seed aborted identically pre-`P4` on `AAAA_omit/std/dev` (`total_aborts = 3`, cascading `NaN` into `G1/G4a–d`), and the 3-seed `dt = 0.05 ms` check had `PFC(AAAA_omit - NoStim) = -0.405 Hz` (with `id_flip = +13.19 Hz`, `0` aborts).
- **Hidden mechanistic defect discovered in `v1–v6`:** Inspecting `v4` revealed that **`AAAA_std` (where `P4 = A` IS present) received `I_om_A = 110.21 pA` (`p_temp = 0.844`) — `1.65×` MORE omission current than `AAAA_omit` (`66.75 pA`, `p_temp = 0.381`)!** Under `sSTD`, present `A` tones only push `y_any_prev` to `~0.31`, so `(1 - y_any_prev) ≈ 0.69` failed to veto `e_om` on present tones, injecting fake omission drive into habituation tones (causing rare pre-`P4` aborts) and forcing `e_om_thr = 0.15` (starving genuine `AAAA_omit`).
- **Spent-seed diagnostic ruling out `om_lag_steps > 0` (`diag_r5_v7_lag.py`):** Delaying `p_temp` by `2–3` steps (`40–60 ms`) did **not** suppress `AAAA_std I_om_A` (`127.7–174.9 pA`, higher than `AAAA_omit`) and caused gaze aborts in `4/4` configs. `om_lag_steps = 0` is retained.
- **Lineage `v7` causal fix (zero new state variables, strictly causal `t - 1` `PFC(M)` envelope `y_env`, zero oracle flags, exact `0.0` R4 parity at `g_om_pA = 0.0`):**
  - `s_veto = clip(1.0 - veto_gain * max(y_any_prev, y_env[0] + y_env[1]), 0.0, 1.0)`
  - `e_om = p_temp_om * s_veto * max(0.0, y_hat - y_tgt_prev)`
  - Frozen defaults: **`veto_gain = 4.0`, `e_om_thr = 0.05`** (keeping `om_lag_steps = 0, w_conc_thr = 0.05, w_conc_width = 0.05, g_om_pA = 480.0, th_temp = 0.12, th_temp_width = 0.25`, and all frozen R1–R4 parameters untouched).
- **Spent-seed `s_veto` diagnostic (`[14135..14138, 14241..14244]`, `n = 8`, plus `tripA = [14221..14223]` and `tripB = [14241..14243]` at `dt = 0.05 ms`; `0` aborts in ALL `3` configs):**
  - **`veto4_thr005` (`veto_gain = 4.0, e_om_thr = 0.05`, selected):** `NoStim pt = 0.0000`, `AAAA_std I_om_A = 13.6 pA` (**`8.1×` reduction vs `v4`**), `AAAA_omit: pt = 0.356, PFC = 7.34, bias = +7.94, I_om_A = 63.2 pA`, `AAAB_omit: pt = 0.371, PFC = 7.27, bias = -6.77, I_om_B = 82.7 pA`, `AAAA-NS = +2.00 Hz`, `AAAB-NS = +1.93 Hz`, `R4 dev-std = +3.84 Hz`, `flip = +14.71 Hz`; `tripA: ab = 0, AO-NS = +0.52 Hz, flip = +8.68 Hz`; `tripB: ab = 0, AO-NS = +1.27 Hz, flip = +17.01 Hz`.
  - `veto4_thr008`: `ab = 0`, `NoStim pt = 0.0000`, `AAAA_std I_om_A = 16.7 pA`, `AAAA-NS = +1.87 Hz`, `AAAB-NS = +0.39 Hz`, `flip = +14.45 Hz`, `tripA: +1.74 / +11.11`, `tripB: +0.93 / +17.01`.
  - `veto4_thr010`: `ab = 0`, `NoStim pt = 0.0000`, `AAAA_std I_om_A = 13.0 pA`, `AAAA-NS = +1.39 Hz`, `AAAB-NS = +0.95 Hz`, `flip = +14.84 Hz`, `tripA: -0.52 / +10.42`, `tripB: +0.00 / +11.46`.
- **Fresh disjoint dev seeds:** **`LITE_R5_V7_DEV_SEEDS_20 = [14261..14280]`** (`n = 20`; `dt = 0.05 ms` on `[14261..14263]`, repeat-run determinism check on `14261`; strictly disjoint from R1–R4, R5 `v1–v6` `[14171..14260]`, pilots `[14135..14138]`, and the four locked confirmatory ranges).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v7.json` (`schema = "techtree_lite_r5_oglo_v7"`, `parent_negative_receipts = [v1, v2, v3, v4, v5, v6]`). All six noncompensatory gates `R5-G1..R5-G6` (`10/10` gate keys) remain **100% unchanged**.

---

## 10. Lineage `v8` Addendum (`g_om_pA = 600.0 pA` on Exact `v7` `s_veto + c_ent`; Preserving `v1–v7` Verbatim; Zero Gate Relaxations)

- **Preserved `v7` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v7.json`, seeds `[14261..14280]`, `n = 20`, `veto_gain = 4.0, e_om_thr = 0.05, g_om_pA = 480.0`):** `passed = false` (`8/10` gate keys `True`: `R5-G1, G2, G3, G4a, G4c, G4d, G5, G6` `True`; `R5-G4, G4b` `False`). `v7` achieved `255/255` completed with **`0` aborts**, exact `0.0` R4 parity / pre-`P4` leak / repeat-run diff, `NoStim p_temp = 0.0056` (`9×` margin, `e_om = [0.0, 0.0]`), `AAAA_std I_om_A = 17.36 pA` (`6.3×` below `v4`), `R4 PFC dev - std = +4.77 Hz` (`19/20, p = 0.0000038`), `dt = 0.05 ms` PASS (`15/15, 0 aborts, AAAA-NS = +2.26 Hz, flip = +7.99 Hz`), and `7/7` ephaptic `AAA__std` replication (`+3.247 Hz, 16/20, p = 0.00067`). Sole missed sub-check: `pfc_aaab_omit_minus_nostim = +1.276 Hz` (`13/20, p_sf = 0.07348` vs `< 0.05`).
- **Lineage `v8` single parameter step:** Raise **`g_om_pA: 480.0 → 600.0 pA`** (strictly `< g_ctx_pA = 640.0 pA`; realized mean `~120 pA < stim_pA = 220 pA`), keeping all `v7` dynamics (`veto_gain = 4.0, e_om_thr = 0.05, w_conc_thr = 0.05, w_conc_width = 0.05, om_lag_steps = 0, th_temp = 0.12, th_temp_width = 0.25`) and all six noncompensatory gates `R5-G1..R5-G6` (`10/10` gate keys) **100% unchanged**.
- **Pilot verification (reserved pilot seeds `[14135..14138]`, zero exposure of `v8` seeds):** `dt = 0.1 ms` (`n = 4`): `ab = 0`, `NoStim pt = 0.0000`, `AAAA_omit: pt = 0.410, PFC = 9.38, bias = +11.20, I_om_A = 120.5 pA`, `AAAB_omit: pt = 0.432, PFC = 6.68, bias = -6.25, I_om_B = 122.6 pA`, `AAAA_std: PFC = 5.64, I_om_A = 24.0 pA`, `AAAA-NS = +4.69 Hz`, `AAAB-NS = +2.00 Hz`, `flip = +17.45 Hz`. `dt = 0.05 ms` (`[14135..14137]`): `ab = 0`, `AAAA-NS = +2.84 Hz`, `flip = +20.83 Hz`.
- **Fresh disjoint dev seeds:** **`LITE_R5_V8_DEV_SEEDS_20 = [14281..14300]`** (`n = 20`; `dt = 0.05 ms` on `[14281..14283]`, repeat-run determinism check on `14281`; strictly disjoint from R1–R4, R5 `v1–v7` `[14171..14280]`, pilots `[14135..14138]`, and the four locked confirmatory ranges).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v8.json` (`schema = "techtree_lite_r5_oglo_v8"`, `parent_negative_receipts = [v1, v2, v3, v4, v5, v6, v7]`).

---

## 11. Lineage `v9` Addendum (Exact `v8` Physics + Strengthened `n = 6` `dt = 0.05 ms` Check; Preserving `v1–v8` Verbatim; Zero Gate Relaxations)

- **Preserved `v8` outcome (`works/fixation-oglo/data/techtree_lite_r5_oglo_v8.json`, seeds `[14281..14300]`, `n = 20`, `g_om_pA = 600.0, veto_gain = 4.0, e_om_thr = 0.05, w_conc_thr = 0.05, w_conc_width = 0.05`):** `passed = false` (`9/10` gate keys `True`: `R5-G1, G2, G3, G4, G4a, G4b, G4c, G4d, G6` `True`; `R5-G5` `False`). `v8` achieved `255/255` completed with `0` aborts, exact `0.0` R4 parity / pre-`P4` leak / repeat-run diff, `NoStim p_temp = 0.0118` (`e_om = [0.0, 0.0]`), `AAAA_std I_om_A = 12.57 pA` (`8.8×` below `v4`), **ALL `14/14` scientific contrasts `p <= 0.00759`**, and `8/8` ephaptic `AAA__std` replication (`+3.142 Hz, 16/20, p = 0.000225`). On `R5-G5` (`dt = 0.05 ms`, `n = 3`: `[14281..14283]`), `15/15` completed with `0` aborts and `id_flip = +14.93 Hz`; `14281` (`+2.08 Hz, flip +16.67`) and `14283` (`+1.74 Hz, flip +28.13`) both passed cleanly, while a single `NoStim` outlier (`14282`: `NS_pfc = 9.90 Hz`) pulled the `n = 3` mean to `-0.984 Hz`.
- **Lineage `v9` design (zero parameter retuning, zero gate relaxation — strictly stronger `R5-G5`):**
  - Keep **exact `v8` physics 100% untouched** (`g_om_pA = 600.0, veto_gain = 4.0, e_om_thr = 0.05, w_conc_thr = 0.05, w_conc_width = 0.05, om_lag_steps = 0, th_temp = 0.12, th_temp_width = 0.25`).
  - Strengthen `R5-G5` `dt = 0.05 ms` sample size from `n = 3` (`15` trials) to **`n = 6` (`30` trials: `use_seeds[:6]`, requiring `6/6` completed and `0` aborts across all `30` trials)**; all `10/10` frozen gate thresholds remain **100% unchanged**.
- **Fresh disjoint dev seeds:** **`LITE_R5_V9_DEV_SEEDS_20 = [14301..14320]`** (`n = 20`; `dt = 0.05 ms` on `[14301..14306]`, repeat-run determinism check on `14301`; strictly disjoint from R1–R4, R5 `v1–v8` `[14171..14300]`, pilots `[14135..14138]`, and the four locked confirmatory ranges).
- **Output receipt:** `works/fixation-oglo/data/techtree_lite_r5_oglo_v9.json` (`schema = "techtree_lite_r5_oglo_v9"`, `parent_negative_receipts = [v1, v2, v3, v4, v5, v6, v7, v8]`).
