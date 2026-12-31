# Lite Rung 8 (`fixation gdms`) — Design of Minimal `EGM-GWM` Mechanism

**Author:** HN  
**Substrate:** Qualified `Lite R7 v3` (dwell-gated Schmitt trigger, `y_hi = 0.40`, `y_lo = 0.10`, `dwell_steps = 2`, `ref_steps = 10`, `onset_lag_steps = 12`, `tau_wm_s = 6.0 s`, `m_lock = 0.70`, `g_wm_pA = 45.0 pA`, `g_choice_pA = 160.0 pA`, `TrialState.ACTIVE`-only gating).  
**Module:** [`jomission/omission_techtree/lite_r8_gdms.py`](../../../jomission/omission_techtree/lite_r8_gdms.py) (`zero diff` on `adexeph_tfne.py` and `lite_r1..r7*`)  
**Tests:** [`tests/test_omission_techtree_lite_r8_gdms.py`](../../../tests/test_omission_techtree_lite_r8_gdms.py) (`6/6 PASS`)  
**Dev-check receipt:** [`works/fixation-oglo/data/techtree_lite_r8_gdms_devcheck_8.json`](../../../works/fixation-oglo/data/techtree_lite_r8_gdms_devcheck_8.json) (`DEV_CHECK_R8_GDMS`, `[14501..14508]`)  
**Firewall:** `g_om_pA = 0.0` · `'X'`/`'_'` raise `RuntimeError` · `empirical_omission_data_accessed = false` · zero schedule/slot/distractor/identity oracles.

---

## 1. Minimal Vector Generalization (`EGM-GWM`)

1. **3rd-max background subtraction (replaces R7's 2nd-max WTA):**
   - `y_abs = clip(max(0, r_ctx_f - 8.0) / 8.0, 0, 1)`
   - `third_max = partition(y_abs, -3)[-3]`
   - `y_vec = clip(max(0, y_abs - third_max - 0.20), 0, 1)`
   - Preserves all 1-channel and 2-channel mixtures (including 50/50 and 45° diagonal blends `A+C`, `B+D`) while eliminating common-mode background bursts.
2. **Dwell-gated Schmitt trigger on scalar energy `y_l2 = ||y_vec||_2`:**
   - Captures the L2-normalized dwell-averaged unit direction vector `v_evt = sum(y_vec) / ||sum(y_vec)||_2` over `dwell_steps = 2` (`40 ms`) above `y_hi = 0.40`.
   - Rejects 1-step spontaneous bursts (`NoStim = 0.000`).
3. **Antisymmetric cosine/sine comparator:**
   - `cos_sim = clip(dot(m_hat, y_hat), 0, 1)`, `sin_sim = sqrt(max(0, 1 - cos_sim^2))`
   - `a_pair = min(1, ||m_wm||_2) * min(1, ||y_vec||_2)`
   - `d_match = clip(a_pair * cos_sim, 0, 1)`, `d_nonmatch = clip(a_pair * sin_sim, 0, 1)`
4. **Equal-energy L2-normalized graded stimuli (`||w||_2 = 1.0`):**
   - Pure cardinal symbols (`C`, `D`) and diagonal/mixture blends (`AC`, `BD`, `(1-λ)C + λD`) deliver equal L2 current energy to `V1(M)`.

## 2. Development Check Summary (`[14501..14508]`, `n = 8` seeds, `240/240` trials, `420.6 s`)

- **Safety & silence:** `240/240` done, `0` aborts, `max_r_50 = 0.751`, `max_Hz = 22.4`, `repeat_diff = 0.0`, `NoStim max_m_l2 = 0.000`, `NoStim max_d = 0.000`, `D100 max_sample_d = 0.000`, `dist_max_m_other = 0.000`.
- **Graded psychometric curves (`λ ∈ {0.00, 0.25, 0.50, 0.75, 1.00}`):**
  - Neural `d_NM - d_M`: **`[-0.518, -0.280, +0.127, +0.634, +0.655]` (`Spearman ρ = 1.000`)**
  - Behavioral `delta_px`: **`[-0.0421, -0.0289, +0.0082, +0.0200, +0.0284]` (`Spearman ρ = 1.000`)**
- **Diagonal 45° blends:** `AC_AC cos = 0.970, m_l2 = 0.877, d_diff = -0.525`; `AC_C d_diff = -0.069`; `AC_BD d_diff = +0.830` (`AC_BD - AC_AC = +1.3542, p = 0.007812, 8/8`).
- **Orthogonal `y`-axis double dissociation (`n = 8`, `p_sf`):**
  - `Full`: `delta_px = +0.0705 (p=0.007812, 8/8, y_ortho_acc = 1.00)`, `y_dist_acc = 1.00`, `y_d180_acc = 0.875`, `y_alpha0_acc = 0.875`, `pfc_s_choice = +2.500 Hz (p=0.007812, 8/8)`.
  - `NoWM`: `-0.0001 (p=0.9688, acc=0.3125, abl=+0.0706, 8/8)`.
  - `NoComp`: `+0.0042 (p=0.0391, acc=0.75, abl=+0.0664, 8/8 — 94% collapse)`.
