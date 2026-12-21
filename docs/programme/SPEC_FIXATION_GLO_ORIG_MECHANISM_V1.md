# Pre-Execution Specification: Fixation-GLO Original Paper Replication — Block 3 Full-288 Verification & Ablations

- **Date:** 2026-12-21
- **Parent Spec:** `docs/programme/SPEC_FIXATION_GLO_ORIGINAL_REPLICATION_MATRIX.md` (`cbf72fcb`)
- **Hard Boundaries:**
  - Development seeds ONLY: `DEV_SEEDS_8 = [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]`. `seed 2026` is permanently retired.
  - Omission firewall strictly intact: zero `STIMULUS_OMITTED` / `'X'` tokens; `Fixation-OGLO` locked.
  - Strictly causal & label-free: `v4_direct_bypass = 0.0`, `use_is_stim_flag = False`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0` on all neural arms.
  - Paired-plasticity control protocol matching `PMC11741236` (`Fig. 1b`): both Main (`120` hab `xxxy` -> `100` main `80/20`) and Paired Control (`120` warmup `50/50` -> `80` ctrl `50/50`) start from matched `(st0, W0)` with identical online learning rules (`plastic_on = True`).

---

## 1. Root-Cause Trajectory (Blocks 1 → 2 → 2b → Conductance Diagnostic)

1. **Block 1 (`fixation_glo_orig_baseline_v1.json`, `DEV_SEEDS_8`):**
   - Fixed uncorrected pointwise `t`-test bug (`72.7%` null FPR -> `4.7%–5.0%` with FWER-controlled single-unit cluster permutation matching `PMC11741236`).
   - Removing `v4_direct_bypass` and `is_stim_f` (`M_Base_288_StrictCausal`) collapsed `V4` (`9.20 -> 3.44 Hz`), `P1` (`FAILED`: `1/3` areas sig., `15.6%` unit prev.), `P3` (`FAILED`: `V1 S - M = -2.93 Hz`), `P5` (`FAILED`: `PFC_GO = +0.08 Hz`), `P8` (`FAILED`), and `P9` (`FAILED`).
2. **Block 2 (`fixation_glo_orig_mechanistic_screen_v1.json`, `DEV_SEEDS_4`):**
   - Identified protocol bug: running `ctrl` (`50/50 xxxx/yyyy`) with frozen main-block `W2` caused `ctrl AAAA` to trigger the same `W2` mismatch as `main AAAA`, driving `PFC_GO` negative (`-0.29` to `-0.94 Hz`).
3. **Block 2b (`fixation_glo_orig_mechanistic_screen_v2.json`, `DEV_SEEDS_4`):**
   - Paired-plasticity control eliminated the negative `PFC_GO` inversion (`-0.94 -> 0.00 / +0.03 / +0.10 Hz`).
   - Exposed the SNR bottleneck: unselective background (`bg_jump = 0.24`, `<g_a(bg)> = 0.082`) drowned `V1_S -> V4_M` spikes (`|FSI| V4 = 0.16–0.18`).
4. **Conductance-Balance Diagnostic (`scripts/run_fixation_glo_orig_conductance_diag.py`, single seed `2018`, `75.2 s`):**
   - Lowering `bg_jump = 0.14` (keeping `tonic_mv = 11.0`) and balancing LGN vs intracortical FF (`ext_v1_m = 0.045`, `w_ms ∈ [0.24, 0.36]` at `p = 0.50` with spike-driven `x_ms` STD, `ss_gain = 2.8`, `ff14 = 3.2`, `ff4p = 2.8`, `err_pfc_gain = 1.40`, `p_err = 0.125`, `fb_pfc_v4 = 1.20`, `sparse_fb_frac = 0.30`, `fb_v4_v1 = 0.10`, `laminar_ei = True`) produced:
     - `V1`: `E = 6.04 Hz`, `|FSI| = 0.821`, `LO = +1.65 Hz` (`M=+2.74, S=+2.23, D=-0.02`), `GO = -0.01 Hz` (`PV=+0.02, SST=+0.05`)
     - `V4`: `E = 4.58 Hz`, `|FSI| = 0.764`, `LO = +2.87 Hz` (`M=+3.89, S=+4.69, D=+0.04`), `GO = +0.29 Hz` (`PV=+0.00, SST=+0.06`)
     - `PFC`: `E = 10.81 Hz`, `|FSI| = 0.697`, `LO = +6.85 Hz` (`M=+6.79, S=+11.47, D=+2.28`), `GO = +0.79 Hz` (`PV=+0.39, SST=+0.40`)

---

## 2. Frozen Block 3 Configuration (`M_Mech_288_Intact`)

All parameters frozen prior to running `DEV_SEEDS_8 = [2018..2025]`:
- `bg_jump = 0.14`, `tonic_mv = 11.0`, `ext_v1_m_gain = 0.045`
- `ms_p = 0.50`, `ms_lo = 0.24`, `ms_hi = 0.36`, `use_ms_std = True`, `ms_std_u = 0.18`
- `ss_gain = 2.8`, `ff14_scale = 3.2`, `ff4p_scale = 2.8`
- `p_err = 0.125`, `err_pfc_gain = 1.40`, `pfc_inh_scale = 1.15`, `nmda_v4_gain = 0.08`
- `fb_pfc_v4_scale = 1.20`, `sparse_fb_frac = 0.30`, `fb_v4_v1_scale = 0.10`, `laminar_ei = True`
- `v4_spont_base = 0.06`, `v4_gate_thresh = 0.08`
- `v4_direct_bypass = 0.0`, `use_is_stim_flag = False`, `zero_u_ab_oracle_in_pfc = True`, `k_v = 0.0`

---

## 3. Frozen Block 3 Necessity & Sufficiency Ablation Matrix (`DEV_SEEDS_8`)

1. `M_Mech_288_Intact` — full strictly-causal conductance-balanced mechanism.
2. `Ablate_PFC_to_V4_FB` (`fb_pfc_v4_scale = 0.0`) — tests necessity of top-down feedback for `V4` GO.
3. `Ablate_V4_to_V1_FB` (`fb_v4_v1_scale = 0.0`) — tests `V1` LO & `P5` invariance.
4. `Static_W_pred` (`plastic_on = False`) — tests necessity of unsupervised local transition plasticity for GO vs adaptation-driven LO invariance.
5. `No_STD` (`use_v1_std = False, use_ms_std = False`) — tests necessity of Tsodyks–Markram STD for LO (`P1–P4`).
6. `Dense_GO_UniformFB_Control` (`p_err = 0.30, fb_v4_v1_scale = 1.0, sparse_fb_frac = 1.0, laminar_ei = False`) — tests necessity of sparse recruitment, graded feedback, and laminar E→I (`P5/P6/P9`).
7. Autonomous fixation co-verification (`C4_LT_Pop20_IndepNoise`, `d = 200 ms`, `k_v = 0.0`, checking `valid_rate >= 0.90` and exact visual–mechanical decoupling `|Δr| = 0.0`).
