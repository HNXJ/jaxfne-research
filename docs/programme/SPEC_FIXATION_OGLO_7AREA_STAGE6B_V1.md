# Fixation-OGLO 7-Area Stage 6b — Pre-Execution Spec (v1)

**Status:** `SEALED_PRE_EXECUTION` (disjoint dev seeds `OGLO_7AREA_DEV_8 = [4050..4057]` ONLY; `OGLO5_CONF_SEEDS_8 = [4027..4034]`, `seed 1377`, `seed 2026`, and `/mnt/f/nwb-omission` locked).  
**Date:** 2026-12-23 · **Baseline:** `jaxfne-research@dev@d6a6d73d` · **Engine:** pinned `jaxfne==0.5.17`  
**Formal Basis:** `formal/fixation_glo_lean/FixationGloLean/OgloTheorems.lean` (`OGLO-5`, `OGLO-6`, Lean 4.28.0, `0` sorry).

## 1. Formal Diagnosis of the Two Stage 6 Preserved Negatives

In `results/fixation_oglo/fixation_oglo_7area_stage6_v1.json` (`d6a6d73d`), two mechanistic failures were preserved:

1. **Slow-tempo `1.50 s` cold-prior lock (`T_hat = 0.980 s`, `-34.67%` bias):**  
   By **Theorem `OGLO-5` (`ema_capture_boundary_iff`, `ema_stage6_1p50_trapped`)**, for $\gamma = 1.45$, $\eta = 0.35$, and cold prior $t_0 = 0.70\text{ s}$, the maximum single-beat capturable period is
   $$S_{\max} = \frac{\gamma(1-\eta)}{1-\gamma\eta} t_0 = \frac{1.45 \cdot 0.65}{1 - 0.5075} \cdot 0.70 = 1.3396\text{ s} < 1.50\text{ s}.$$
   The first accepted beat updates $t_1 = 0.65(0.70) + 0.35(1.50) = 0.980\text{ s}$, immediately setting `max_valid_ioi = 1.45 * 0.980 = 1.421 s < 1.50 s` and trapping the tracker permanently.  
   **Repair (`use_first_beat_init=True`):** Initialize $\hat{T}$ directly to the first valid beat interval ($t_1 = s$) before switching to EMA smoothing. By `first_beat_init_captures_all`, for any $1 < \gamma < 2$, $s < \gamma s < 2s$ simultaneously accepts true single-beat IOIs and rejects skipped-stimulus $2s$ omission gaps.

2. **Negative `gate_selectivity` (`-0.116 / -0.195 / -0.402`):**  
   By **Theorem `OGLO-6` (`causal_omit_kernel_separates_delay`)**, Stage 6's symmetric phase window (`min(phase_frac, 1 - phase_frac)`) peaks at $\phi = 0$ and leaks symmetrically into the second half of the preceding blank delay ($\phi \in [0.5, 1.0)$), where `ev0 = 0` (`silent_factor = 1.0`) maximizes false gating. Additionally, `tau_env = 350 ms` decays the relative envelope below `0.12` before a `1.50 s` omission ends.  
   **Repair (`use_causal_omit_kernel=True`):** Use a causal post-onset window $\phi \in [0.04, 0.48]$ centered at $\phi = 0.24$ ($\sigma_\phi = 0.11$) gated by `ph_s_n >= 0.85 * max(0.4, t_hat_n)` (zero pre-onset delay leakage and zero pre-first-beat firing) with $\tau_{\mathrm{env}} = 850\text{ ms}$.

## 2. Eight Frozen Factorial Arms (`OGLO_7AREA_DEV_8 = [4050..4057]`)

All arms use zero oracle (`use_is_stim_flag = false`, `empirical_omission_data_accessed = false`, `dt_ms = 5.0`, `30` trials/block):

| Arm | `adapt` | `first_beat` | `causal` | `SOA (ms)` | `scale_n` | Role |
| --- | :---: | :---: | :---: | ---: | ---: | --- |
| `A7_S6B_C0_Stage6Ref_SOA1500` | `True` | `False` | `False` | `1500` | `1.0` | Reproduces Stage 6 `0.980 s` trap |
| `A7_S6B_F1_FirstBeatOnly_SOA1500` | `True` | `True` | `False` | `1500` | `1.0` | Isolates `OGLO-5` repair |
| `A7_S6B_F2_CausalOnly_SOA1200` | `True` | `False` | `True` | `1200` | `1.0` | Isolates `OGLO-6` repair |
| `A7_S6B_A1_Fixed1Hz_SOA1200` | `False` | `False` | `True` | `1200` | `1.0` | Matched negative clock control (`1.00 s`) |
| `A7_S6B_A2_Joint_SOA1000` | `True` | `True` | `True` | `1000` | `1.0` | Joint repair, fast tempo |
| `A7_S6B_A3_Joint_SOA1200` | `True` | `True` | `True` | `1200` | `1.0` | Joint repair, primary head-to-head vs `A1` |
| `A7_S6B_A4_Joint_SOA1500` | `True` | `True` | `True` | `1500` | `1.0` | Joint repair, slow tempo boundary |
| `A7_S6B_A5_Joint_Aug2x_SOA1200` | `True` | `True` | `True` | `1200` | `2.0` | `1/sqrt(N)` augmentation invariance |

## 3. Primary `m = 4` Holm Family (`4/128 = 0.03125 < 0.05` exact floor at `n = 8`)

1. `a3_minus_a1_selectivity` (`gate_selectivity_mean`, `> 0`)
2. `a3_minus_a1_pfc_o_temp_delay` (`Hz`, `> 0`)
3. `a3_minus_a1_fef_o_temp_delay` (`Hz`, `> 0`)
4. `a4_minus_c0_abs_bias_reduction` (`|T_hat(C0) - 1.50| - |T_hat(A4) - 1.50|`, `> 0`)

## 4. Pre-Registered Acceptance Targets (Zero Post-Outcome Retuning)

- Joint arms `A2/A3/A4`: `|t_hat_rel_bias| < 0.02`, `gate_selectivity_mean > +0.10`, `pfc_o_temp_delay_hz_mean > 0`, `p4_pfc_e_hz_mean < 18.0 Hz`.
- `A5_Aug2x` invariance: `|sel(A5) - sel(A3)| < 0.02` and `|T_hat(A5) - T_hat(A3)| < 0.02 s`.
- All 4 primary Holm contrasts: `p_Holm < 0.05`.
