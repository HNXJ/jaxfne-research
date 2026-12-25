# Synthesis: OCMA Automata Round 5 — Subcritical Hierarchical WM (`DMS-3..4`), OGLO Stage 6f (`OGLO-10`), and Unified Parity v4

Baseline: `HNXJ/jaxfne-research@dev@284b28e4` (`jaxfne==0.5.19`) · Pre-execution spec: `docs/programme/SPEC_FIXATION_AUTOMATA_V5.md`.

## 1. Formal Proofs (Lean 4.28.0 + Mathlib, `48/48` Total Theorems)
- Added `formal/fixation_glo_lean/FixationGloLean/FixationV5Theorems.lean` (`DMS-3`, `DMS-4`, `OGLO-10`):
  - `subcritical_wm_prevents_attractor_lockin`
  - `d1_d2_inverted_u_distractor_gate`
  - `upstream_and_wm_omission_cancel_preserves_identity`
- `lake build` succeeded (`3109 jobs`); `AxiomCheck.lean` verified all `48` theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, zero `sorry`, zero custom axioms. Earlier `.lean` files untouched.

## 2. Backward-Compatible Engine Upgrade (`use_subcritical_wm_v5: bool = False`)
- Added `use_subcritical_wm_v5` (default `False`) to `jomission/fixation_hierarchy/hierarchy_7area.py` and `sim_engine.py`:
  - Baseline-referenced `ff_f = 0.90 * max(0.0, r_f[kk - 1] - 4.0)` (`kk >= 1`).
  - Hierarchical subcritical `rec_wm_v5 = use_nmda * (0.95 * hk * g_nm_k * s_nmda[kk]) * (0.35 + 0.65 * use_stf * u_stf[kk])`.
  - Upstream-aware omission cancellation `omit_id_v5` subtracting `-(1.0 - pred_p_hold_n) * (ff_f_gated + 7.5 * rec_wm + 3.0 * clip(s_nmda[kk], 0.0, 1.5))`.
- Firewalls intact: `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets, exact `np.array_equal` legacy parity when `False`.

## 3. Verbatim Results vs Round 4

### A. Fixation-OGLO 7-Area Stage 6f (`results/fixation_oglo/fixation_oglo_7area_stage6f_v1.json`, `122.29 s`) — FULL DIRECTIONAL PASS
| Arm | `T_hat (s)` | Rel. Bias | `sel` | `O_del (Hz)` | `O_ident (Hz)` | `PFC E (Hz)` |
|---|---:|---:|---:|---:|---:|---:|
| `A7_S6F_A2_SOA1000` | `0.995` | `-0.50%` | `+0.520` | `+1.68` | **`+2.60`** | `6.89` |
| `A7_S6F_A3_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.74` | **`+2.82`** | `6.74` |
| `A7_S6F_A4_SOA1500` | `1.495` | `-0.33%` | `+0.502` | `+1.74` | **`+3.80`** | `6.22` |
| `A7_S6F_A5_Aug2x_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.74` | **`+2.81`** | `6.73` |
| `A7_S6F_A6_DT2p5_SOA1200` | `1.198` | `-0.21%` | `+0.520` | `+1.73` | **`+2.75`** | `6.73` |

- **`all_m4_holm_lt_0p05 = true` AND `all_m4_positive_and_holm_lt_0p05 = true`:** `a3_selectivity_vs_0 = 0.03125` (`8/8 pos`), `a3_pfc_o_temp_delay_vs_0 = 0.03125` (`8/8 pos`), `a4_soa1500_o_ident_vs_0 = 0.03125` (`8/8 pos`, flipped `+13.70 Hz` from Stage 6e `-9.90 Hz` and `+6.17 Hz` from Stage 6d `-2.37 Hz`), `a3_pfc_o_ident_vs_0 = 0.0390625` (`7/8 pos`, flipped `+13.63 Hz` from Stage 6e `-10.81 Hz`).
- `aug2x_t_hat_diff_s = 0.0`, `dt_conv_t_hat_diff_s = 0.0025 s`.

### B. Unified Single-Network Cross-Task Parity v4 (`results/fixation_boat/fixation_unified_parity_v4.json`, `90.98 s`)
| Task | Metric | Parity v3 (R4) | Parity v4 (R5) | Delta |
|---|---|---:|---:|---:|
| `GLO_7area` | `V1 S−M` / `PFC_GO` (Hz) | `+0.936` / `+2.207` | **`+0.936` / `+2.207`** | `0.000` / `0.000` |
| `FourGLO` | `SSA` / `GO_rep` / `GO_nov` (Hz) | `-3.421` / `+1.815` / `+1.657` | **`-3.421` / `+1.815` / `+1.657`** | `0.000` |
| `DMS` | `clean_acc` / `clean_AUC` / `dist_acc` / `dist_AUC` | `0.949` / `0.996` / `0.277` / `0.519` | **`1.000` / `1.000`** / `0.000` / `0.734` | **`+0.051` / `+0.004`** / `-0.277` / `+0.216` |
| `OGLO_7area` | `T_hat` / `sel` / `O_del` / `O_id` | `1.195` / `+0.520` / `+1.74` / `-10.81` | **`1.195` / `+0.520` / `+1.74` / `+2.82`** | `0` / `0` / `0` / **`+13.63`** |

- All four paradigms achieve positive primary dissociation simultaneously inside ONE frozen 7-area parameter vector (`GLO +0.936/+2.207`, `FourGLO -3.421/+1.815/+1.657`, `DMS clean 1.000/1.000`, `OGLO +0.520/+1.74/+2.82`), with `DMS` distractor accuracy preserved as a negative diagnostic (`0.000`, `AUC = 0.734`).

### C. Fixation-DMS v5 (`results/fixation_dms/fixation_dms_v5.json`, `75.57 s`, `all_m4_positive_and_holm_lt_0p05 = false`)
| Arm | `delay_decode_acc` | `switch_trial_acc` | `roc_auc` | `shuffled_auc` | `PFC E (Hz)` |
|---|---:|---:|---:|---:|---:|
| `DMS5_A0_NoNMDA_Clean` | `0.254` | `0.252` | `0.520` | `0.420` | `5.64` |
| **`DMS5_A1_DynGate_Clean`** | **`1.000`** | **`1.000`** | **`1.000`** | `0.486` | `5.64` |
| `DMS5_A2_DynGate_Dist_DA0p0` | `0.000` | `0.000` | `0.734` | `0.509` | `5.80` |
| `DMS5_A3_DynGate_Dist_DA0p5` | `0.000` | `0.000` | `0.734` | `0.500` | `5.96` |
| `DMS5_A4_DynGate_Dist_DA1p5` | `0.000` | `0.000` | `0.734` | `0.513` | `6.41` |
| `DMS5_A5_Legacy_Dist_DA0p5` | `0.344` | `0.246` | `0.658` | `0.494` | `5.95` |
| `DMS5_A6_Aug2x_Dist_DA0p5` | `0.000` | `0.000` | `0.734` | `0.500` | `5.96` |

- `a1_clean_acc_vs_0p25`: `mean = +0.750`, `8/8 pos`, `p_Holm = 0.03125`.
- `a3_da0p5_dist_acc_vs_0p25 = 0.03125` (`mean = -0.250, 0/8 pos` — negative sign, properly blocked by `all_m4_positive_and_holm_lt_0p05 = false`), `a3_minus_a5_dyngate_gain = 0.03125` (`mean = -0.344, 0/8 pos`), `a3_da0p5_minus_a4_da1p5 = 1.0`, secondary `a3_da0p5_minus_a2_da0p0` `p_sf = 1.0`, `aug2x_acc_diff = 0.0`.

## 4. Exact Root Cause of `DMS5_A2..A4` Dead-Zone (Round 6 Target — Not Executed Here)
Baseline-referenced `ff_f` eliminated baseline compounding and dropped `r_f[6, S]` during `Sample S` from `~25 Hz` to `~9 Hz`, leaving `s_nmda[6, S] ≈ 0.10` after `500 ms` `Delay 1` — right at the `max(0.0, m_act - 0.10)` dead-zone floor of `gate_ff_dyn`. Consequently `gate_ff_dyn` evaluated to `1.0` identically across `DA = 0.0, 0.5, 1.5`, producing identical `acc = 0.000, AUC = 0.734`. Round 6 should lower the dead-zone floor (`0.10 → 0.02`) so the D1/D2 gate engages at the subcritical operating point without restoring attractor lock-in.

All locked confirmation seeds (`OGLO5_CONF_SEEDS_8` and others), empirical omission data, and publication/main-promotion holds remain untouched.
