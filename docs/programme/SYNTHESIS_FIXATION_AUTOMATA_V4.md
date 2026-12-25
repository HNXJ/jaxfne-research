# Synthesis: OCMA Automata Round 4 — Fixation-DMS Dynamic Gate (`DMS-2`), OGLO Stage 6e (`OGLO-8..9`), and Unified Parity v3

Baseline: `HNXJ/jaxfne-research@dev@e61aa8c7` (`jaxfne==0.5.19`) · Pre-execution spec: `docs/programme/SPEC_FIXATION_AUTOMATA_V4.md`.

## 1. Formal Proofs (Lean 4.28.0 + Mathlib, `45/45` Total Theorems)
- Added `formal/fixation_glo_lean/FixationGloLean/FixationV4Theorems.lean` (`DMS-2`, `OGLO-8`, `OGLO-9`):
  - `dynamic_silence_gate_separates_distractor_from_sample`
  - `soa_robust_high_rep_window`
  - `stf_aware_omission_cancels_wm_perseveration`
- `lake build` succeeded (`3108 jobs`); `AxiomCheck.lean` verified all `45` theorems depend only on `[propext, Classical.choice, Quot.sound]`, zero `sorry`, zero custom axioms. Earlier `.lean` files untouched.

## 2. Backward-Compatible Engine Upgrades (All Default `False`)
- `jomission/fixation_hierarchy/hierarchy_7area.py` and `sim_engine.py`: added `use_dms_dynamic_gate: bool = False` (slow dendritic inhibitory trace `b_gate`, `tau_b = 420 ms`, onset-latched `g_block` at `b_gate >= 0.15`) and `use_stf_aware_omit_v4: bool = False` (`tau_rep = 9.0 s`, `dt`-invariant omission-window decay, STF-aware `omit_id_v4`).
- Firewalls preserved: `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets, exact `np.array_equal` legacy parity when flags default `False`.

## 3. Verbatim Results vs Round 3

### A. Fixation-DMS v4 (`results/fixation_dms/fixation_dms_v4.json`, `58.38 s`, `all_m4_holm_lt_0p05 = false`)
| Arm | `delay_decode_acc` | `switch_trial_acc` | `roc_auc` | `shuffled_auc` | `PFC E (Hz)` |
|---|---:|---:|---:|---:|---:|
| `DMS4_A0_NoNMDA_Clean` | `0.262` | `0.252` | `0.522` | `0.427` | `5.64` |
| **`DMS4_A1_DynGate_Clean`** | **`0.949`** | **`0.933`** | **`0.996`** | `0.536` | `5.64` |
| `DMS4_A2_DynGate_Dist_DA0p0` | **`0.410`** | `0.295` | `0.768` | `0.499` | `5.80` |
| `DMS4_A3_DynGate_Dist_DA0p5` | `0.277` | `0.209` | `0.519` | `0.489` | `5.96` |
| `DMS4_A4_DynGate_Dist_DA1p5` | `0.305` | `0.236` | `0.811` | `0.501` | `6.41` |
| `DMS4_A5_Legacy_Dist_DA0p5` | `0.344` | `0.246` | `0.658` | `0.494` | `5.95` |
| `DMS4_A6_Aug2x_Dist_DA0p5` | `0.277` | `0.203` | `0.521` | `0.490` | `5.96` |

- **Verified advance vs DMS v3:** `DMS4_A1_DynGate_Clean` jumped from `0.289` (`sw_acc = 0.208, AUC = 0.539`) to **`0.949` (`sw_acc = 0.933, AUC = 0.996`, `p_Holm = 0.03125`)**, completely eliminating the `ITI + FX` blocking defect. `DMS4_A2_DynGate_Dist_DA0p0` improved to `0.410` (`AUC = 0.768`), with exact `Aug2x` parity (`aug2x_acc_diff = 0.00000`).
- **Preserved negative (`m = 4` Holm):** `a1_clean_acc_vs_0p25 = 0.03125` (`8/8 pos`), `a3_minus_a5_dyngate_gain = 0.46875` (`mean = -0.066, 2/8 pos`), `a3_da0p5_dist_acc_vs_0p25 = 0.75` (`mean = +0.027, 4/8 pos`), `a3_da0p5_minus_a4_da1p5 = 0.75` (`mean = -0.027, 2/8 pos`). Secondary left wing `a3_da0p5_minus_a2_da0p0 = -0.1328` (`1/8 pos, p_sf = 0.015625`).

### B. Fixation-OGLO 7-Area Stage 6e (`results/fixation_oglo/fixation_oglo_7area_stage6e_v1.json`, `126.05 s`)
| Arm | `T_hat (s)` | Rel. Bias | `sel` | `O_del (Hz)` | `O_ident (Hz)` | `PFC E (Hz)` |
|---|---:|---:|---:|---:|---:|---:|
| `A7_S6E_A2_SOA1000` | `0.995` | `-0.50%` | `+0.520` | `+1.68` | `-10.28` | `6.89` |
| `A7_S6E_A3_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.74` | `-10.81` | `6.74` |
| `A7_S6E_A4_SOA1500` | `1.495` | `-0.33%` | `+0.502` | `+1.74` | `-9.90` | `6.22` |
| `A7_S6E_A5_Aug2x_SOA1200` | `1.195` | `-0.42%` | `+0.520` | `+1.74` | `-10.84` | `6.73` |
| `A7_S6E_A6_DT2p5_SOA1200` | `1.198` | `-0.21%` | `+0.520` | `+1.73` | `-10.90` | `6.73` |

- `aug2x_t_hat_diff_s = 0.0`, `dt_conv_t_hat_diff_s = 0.0025 s`.
- **Critical statistical sign caveat:** Although `all_m4_holm_lt_0p05 = true` (`p_Holm = 0.03125` on all 4 contrasts), the two-sided exact sign-flip test fired on **negative** `O_ident` (`A3: -10.81 Hz, 1/8 pos`; `A4: -9.90 Hz, 0/8 pos`). This is a preserved **negative** identity-omission outcome relative to Stage 6d (`A2: +2.62 Hz`, `A3: +2.81 Hz`, `A4: -2.37 Hz`), NOT a positive identity-omission pass.

### C. Unified Single-Network Cross-Task Parity v3 (`results/fixation_boat/fixation_unified_parity_v3.json`, `87.90 s`)
| Task | Metric | Parity v2 (R3) | Parity v3 (R4) | Delta |
|---|---|---:|---:|---:|
| `GLO_7area` | `V1 S−M` / `PFC_GO` (Hz) | `+0.936` / `+2.207` | `+0.936` / `+2.207` | `0.000` / `0.000` |
| `FourGLO` | `SSA` / `GO_rep` / `GO_nov` (Hz) | `-3.421` / `+1.815` / `+1.657` | `-3.421` / `+1.815` / `+1.657` | `0.000` |
| `DMS` | `clean_acc` / `clean_AUC` / `dist_acc` | `0.289` / `0.539` / `0.305` | **`0.949`** / **`0.996`** / `0.277` | **`+0.660`** / **`+0.457`** / `-0.027` |
| `OGLO_7area` | `T_hat` / `sel` / `O_del` / `O_id` | `1.195` / `+0.520` / `+1.74` / `-8.12` | `1.195` / `+0.520` / `+1.74` / `-10.81` | `0` / `0` / `0` / `-2.69` |

## 4. Unified Root-Cause Diagnosis (Cascaded `FEF → PFC` STF/NMDA Attractor Lock-In)
Both preserved negatives share a single upstream mechanism: enabling `use_stf = True` uniformly across all 7 areas (`V1..FEF..PFC`) causes `ff_f = 0.55 * r_f[kk - 1]` plus `7.5 * rec_wm` to drive `TEO → LIP → FEF` into a supercritical self-sustained attractor.
1. In **`DMS4_A3_DA0p5`**, `g_da_d1_nmda_mult = 1.45` pushes the cascaded `FEF → PFC` loop over the attractor threshold so prior activity persists across `ITI + FX`, collapsing `sw_acc = 0.209` and `AUC = 0.519` (while `DA = 0.0` reaches `acc = 0.410, AUC = 0.768` and `DA = 1.5` reaches `AUC = 0.811`, ruling out `g_block` failure).
2. In **`OGLO Stage 6e` & `Parity v3`**, three consecutive `A` tokens (`p1–p3`) lock upstream `FEF` (`r_f[5, A]`) into sustained firing during the `p4` omission (`u_t = 0`), pumping `ff_f = 0.55 * r_f[5, A]` into `PFC` past local `omit_id_v4` (which subtracted only `7.5 * rec_wm[6]`, not upstream `ff_f[6]`).

## 5. Next Direction (Round 5 Lineage — Not Executed Here)
Localize `use_stf` + subcritical `rec_wm` to associative/PFC areas (`hk`-weighted), cancel non-predicted upstream `ff_f` during `gate_omit`, and bound `g_da_d1_nmda_mult` below the cascaded attractor threshold. All locked confirmation seeds, empirical omission data, and publication/main-promotion holds remain untouched.
