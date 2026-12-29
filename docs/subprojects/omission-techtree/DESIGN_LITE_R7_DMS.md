# Lite Rung 7 (`fixation dms`) — Design of Minimal EGM-WM Mechanism

**Author:** HN  
**Substrate:** Frozen `Lite R6 v4` (EGM) — `V1(M)` afferent (`tau_r_ctx_s = 0.08 s`, `r_ctx_base_hz = 8.0 Hz`, `y_norm_hz = 8.0 Hz`, `wta_margin = 0.20`, `env_decay = 0.85`) + unitary refractory onset detector (`evt_thr = 0.32`, `ref_steps = 10` = 200 ms, `onset_lag_steps = 12` = 240 ms).  
**Module:** [`jomission/omission_techtree/lite_r7_dms.py`](../../../jomission/omission_techtree/lite_r7_dms.py)  
**Tests:** [`tests/test_omission_techtree_lite_r7_dms.py`](../../../tests/test_omission_techtree_lite_r7_dms.py) (`6/6 PASS`)  
**Dev-check receipt:** [`works/fixation-oglo/data/techtree_lite_r7_dms_devcheck_8.json`](../../../works/fixation-oglo/data/techtree_lite_r7_dms_devcheck_8.json) (`DEV_CHECK_R7_DMS`, `[14421..14428]`)  
**Firewall:** `g_om_pA = 0.0` · `'X'`/`'_'` raise `RuntimeError` · `empirical_omission_data_accessed = false` · zero schedule, slot, distractor, or identity oracles.

---

## 1. Minimal Causal Equations (`EGM-WM`)

At each `dt_ctrl_s = 0.02 s` control chunk during `TrialState.ACTIVE` (never during `ITI` or `ACQUIRE`), given instantaneous `V1(M)` excitatory rates `r_v1m ∈ R^4`:

1. **Pre-write multiplicative match/nonmatch comparator:**
   - `m_norm = sum_k m_wm[k]`
   - `d_match = clip(dot(m_wm, y_tgt), 0, 1)`
   - `d_nonmatch = clip(dot(max(0, m_norm - m_wm), y_tgt), 0, 1)`
2. **Self-gating working-memory buffer (`m_wm ∈ [0, 1]^4`):**
   - `g_gate = clip(1.0 - m_norm / m_lock, 0, 1)` (`m_lock = 0.70`)
   - `m_wm <- clip(exp(-dt_ctrl_s / tau_wm_s) * m_wm + g_gate * u_del, 0, 1)` (`tau_wm_s = 6.0 s`)
3. **Spiking & closed-loop behavioral coupling:**
   - Delay maintenance: `i_ext[PFC(M)[ch]] += g_wm_pA * m_wm[ch]` (`g_wm_pA = 45.0 pA`)
   - Choice readout: `i_ext[PFC(S)[0]] += g_choice_pA * d_match` (`+x` → `Δp_x < 0` Match), `i_ext[PFC(S)[1]] += g_choice_pA * d_nonmatch` (`-x` → `Δp_x > 0` Nonmatch; `g_choice_pA = 160.0 pA`)

## 2. Analytical Timing & Distractor-Immunity Bounds

- **NoStim fixed point:** `r_f < 8 Hz ⇒ y_tgt = 0 ⇒ u_evt = 0 ⇒ m_wm = d_match = d_nonmatch = 0`.
- **Zero premature Sample comparison:** `u_del` lags `u_evt` by `12` steps (`240 ms`), so during the Sample evoked window `[0, 160) ms`, `m_wm = 0` and `d_match = d_nonmatch = 0`.
- **Delay retention & distractor lock-out:** After Sample latches at `t_S + 240 ms`, for `D ∈ [0.60, 1.80] s`:
  - `m_wm[S](D) = exp(-(D + 0.10 - 0.24) / 6.0) ∈ [0.758, 0.926] > m_lock = 0.70` (observed `devcheck_8` means `0.7618–0.9305` reflect ~1–2-step `tau_r_ctx_s = 0.08 s` rise latency).
  - When a mid-delay distractor `K` arrives at `+0.60 s` inside `D = 1.40 s`, `m_wm[S] ≈ 0.87 > 0.70 ⇒ g_gate = 0.0`, completely blocking `K` from writing into `m_wm`.

## 3. Pilot Diagnostic Fix (`ACQUIRE` Latch Discovery)

Initial 4-seed pilot (`[14135..14138]`) ran `dms_step` during `TrialState.ITI` and `TrialState.ACQUIRE`. Because the target starts at `r ≈ 1.0`, the initial gaze-acquisition transient drove `V1(M)` on the starting quadrant and latched `m_wm` before `ACTIVE` step `0` on all 4 seeds (`first_latch_t = 0`). Restricting `dms_step` to `TrialState.ACTIVE` (zero oracle — task-state fixation gating) eliminated 100% of false latches (`NoStim: max_m = 0.000, max_d = 0.000, u_tot = 0`) and lifted `delay_m_wm_sel` from `0.342` to `0.871`.

## 4. Development Check Summary (`[14421..14428]`, `n = 8` seeds, `184/184` trials)

- **Safety & determinism:** `184/184` completed, `0` aborts, `all_finite = true`, `max_r_50 = 0.803`, `max_cell_rate_hz = 23.67 Hz`, `repeat_diff = 0.0`.
- **Zero-latch & distractor immunity:** `NoStim max_m = 0.000, max_d = 0.000, u_tot = 0`; `D100 max_sample_d = 0.000`; `dist_max_m_wm_other = 0.000`.
- **Working-memory & comparator (`p_sf`, `n = 8`):**
  - `delay_m_wm_sel_d100`: `+0.8713` (`p = 0.007812`, `8/8`)
  - `delay_m_wm_sel_dist`: `+0.8148` (`p = 0.007812`, `8/8`)
  - `comp_match_d100`: `+0.6199` (`p = 0.007812`, `8/8`)
  - `comp_nonmatch_d100`: `+0.6920` (`p = 0.007812`, `8/8`)
  - `pfc_s_choice_nm_minus_m_d100`: `+0.8594 Hz` (`p = 0.03906`, `7/8`)
  - `delay_pfc_m_sel_d100` (secondary): `+0.2679 Hz` (`p = 0.4375`, `3/8` — noisy at `g_wm_pA = 45.0 pA`; preserved honestly without retuning).
- **Closed-loop behavior & discovered `x`-axis sensory-push confound:**
  - Counterbalanced `D = 1.00 s` (`{AA,BB,CC,DD}` vs `{AB,BA,CD,DC}`): `delta_px(NM-M) = +0.0325` (`p = 0.01562`, `7/8`, `acc = 0.71875`).
  - Orthogonal `y`-axis `D = 1.00 s` (`{CC,DD}` vs `{CD,DC}`, zero `x`-axis Test sensory push): `delta_px(NM-M) = +0.0508` (`p = 0.007812`, `8/8`, `acc = 0.9375`).
  - Single-pair `x`-axis controls (`NoWM_AB - NoWM_AA = +0.1801`, `NoComp_AB - NoComp_AA = +0.1788`, `Alpha0_AB - Alpha0_AA = +0.2135`) revealed that the direct `x`-axis sensory-motor push of Test `B` vs `A` contributes `+0.18` to `delta_px`. Therefore, single-pair `AA/AB` behavioral contrasts are confounded; **unconfounded behavioral and ablation gates MUST use orthogonal `y`-axis pairs (`CC/DD` vs `CD/DC`) or fully counterbalanced `x`-axis pairs (`AA/BB` vs `AB/BA`).**

## 5. Development Afferent Scope

`V1(M)` is retained as the development afferent (`tau_r_ctx_s = 0.08 s`). Relay burst suppression in the `w_nS = 12.0` all-to-all projection was not an R7 blocker (`0` false latches on `NoStim`, `0` aborts across `184/184` trials) and remains a separate downstream item.
