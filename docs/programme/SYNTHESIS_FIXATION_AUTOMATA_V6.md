# Synthesis: OCMA Automata Round 6 — Subcritical D1/D2 Distractor Gate (`DMS-5..6`) and Complete 4-Task Unified Parity v5

Baseline: `HNXJ/jaxfne-research@dev@717a9b81` (`jaxfne==0.5.19`) · Pre-execution spec: `docs/programme/SPEC_FIXATION_AUTOMATA_V6.md`.

## 1. Formal Proofs (Lean 4.28.0 + Mathlib, `50/50` Total Theorems)
- Added `formal/fixation_glo_lean/FixationGloLean/FixationV6Theorems.lean` (`DMS-5`, `DMS-6`):
  - `subcritical_gate_beats_distractor_threshold`
  - `lower_deadzone_strictly_strengthens_subcritical_gate`
- `lake build` succeeded (`3110 jobs`); `AxiomCheck.lean` verified all `50` theorems depend strictly on `[propext, Classical.choice, Quot.sound]`, zero `sorry`, zero custom axioms. Earlier `.lean` files untouched.

## 2. Backward-Compatible Engine Upgrade (`use_subcritical_gate_v6: bool = False`)
- Added `use_subcritical_gate_v6` (default `False`) to `jomission/fixation_hierarchy/hierarchy_7area.py` and `sim_engine.py`:
  - `is_dom_eff = s_nmda[kk] >= (m_act - 0.015)` when `use_subcritical_gate_v6=True`.
  - `gate_ff_v6 = clip((d2_gate ** 2) / (1.0 + hk * (25.0 + 1200.0 * d1_boost) * max(0.0, m_act - 0.01)), 0.01, 1.0)` when `use_subcritical_gate_v6 & use_dms_dyn & use_nmda & (g_block_n > 0.5) & (~is_dom_eff)`.
- Firewalls intact: `use_is_stim_flag = False`, `empirical_omission_data_accessed = False`, zero trial resets, exact `np.array_equal` legacy parity when `False`.

## 3. Verbatim Results vs Round 5

### A. Fixation-DMS v6 (`results/fixation_dms/fixation_dms_v6.json`, `101.96 s`) — FULL DIRECTIONAL PASS
| Arm | `delay_decode_acc` | `switch_trial_acc` | `roc_auc` | `shuffled_auc` | `PFC E (Hz)` |
|---|---:|---:|---:|---:|---:|
| `DMS6_A0_NoNMDA_Clean` | `0.254` | `0.252` | `0.520` | `0.420` | `5.64` |
| **`DMS6_A1_DynGate_Clean`** | **`1.000`** | **`1.000`** | **`1.000`** | `0.486` | `5.64` |
| `DMS6_A2_DynGate_Dist_DA0p0` | `0.000` | `0.000` | `0.732` | `0.496` | `5.80` |
| **`DMS6_A3_DynGate_Dist_DA0p5`** | **`1.000`** | **`1.000`** | **`1.000`** | `0.497` | `5.96` |
| `DMS6_A4_DynGate_Dist_DA1p5` | `0.000` | `0.000` | `0.733` | `0.499` | `6.41` |
| `DMS6_A5_Legacy_Dist_DA0p5` | `0.344` | `0.246` | `0.658` | `0.494` | `5.95` |
| **`DMS6_A6_Aug2x_Dist_DA0p5`** | **`1.000`** | **`1.000`** | **`1.000`** | `0.496` | `5.96` |

- **`all_m4_holm_lt_0p05 = true` AND `all_m4_positive_and_holm_lt_0p05 = true`:** `a1_clean_acc_vs_0p25 = 0.03125` (`+0.750, 8/8 pos`), `a3_da0p5_dist_acc_vs_0p25 = 0.03125` (`+0.750, 8/8 pos`), `a3_minus_a5_dyngate_gain = 0.03125` (`+0.65625, 8/8 pos`), `a3_da0p5_minus_a4_da1p5 = 0.03125` (`+1.000, 8/8 pos`).
- Secondary `a3_da0p5_minus_a2_da0p0 = +1.000` (`8/8 pos, p_sf = 0.0078125`), `aug2x_acc_diff = 0.0`.
- **Epistemic caveat:** The sharp `0.000 → 1.000 → 0.000` inverted-U reflects a deterministic threshold crossing in the reduced-rate 7-area model (zero distractor survival without optimal D1 sharpening; complete survival at `DA = 0.5`), NOT a claim of graded biological accuracy without spiking/empirical validation.

### B. Unified Single-Network Cross-Task Parity v5 (`results/fixation_boat/fixation_unified_parity_v5.json`, `124.43 s`)
| Task | Metric | Parity v4 (R5) | Parity v5 (R6) | Delta |
|---|---|---:|---:|---:|
| `GLO_7area` | `V1 S−M` / `PFC_GO` (Hz) | `+0.936` / `+2.207` | **`+0.936` / `+2.207`** | `0.000` / `0.000` |
| `FourGLO` | `SSA` / `GO_rep` / `GO_nov` (Hz) | `-3.421` / `+1.815` / `+1.657` | **`-3.421` / `+1.815` / `+1.657`** | `0.000` |
| `DMS` | `clean_acc` / `clean_AUC` / `dist_acc` / `dist_AUC` | `1.000` / `1.000` / `0.000` / `0.734` | **`1.000` / `1.000` / `1.000` / `1.000`** | `0` / `0` / **`+1.000`** / **`+0.266`** |
| `OGLO_7area` | `T_hat` / `sel` / `O_del` / `O_id` | `1.195` / `+0.520` / `+1.74` / `+2.82` | **`1.195` / `+0.520` / `+1.74` / `+2.82`** | `0` / `0` / `0` / `0.000` |

## 4. Complete Fixation Suite Milestone (Rounds 1–6)
ONE frozen 7-area parameter vector (`v1_ms=1.35, v1_ss=1.60`, `STD+NMDA+STF+ContextPE+TransitionPred+DualPathPE+DMSDynGate+STFAwareOmitV4+SubcriticalWMV5+SubcriticalGateV6`) now achieves simultaneous positive dissociation across **all four Fixation paradigms** (`GLO`, `FourGLO`, `DMS` clean + distractor `DA = 0.5`, and blind `OGLO` temporal + identity omission) with zero oracle flags, zero trial resets, and `50/50` Lean 4.28.0 theorems verified.

All locked confirmation seeds (`OGLO5_CONF_SEEDS_8`, `DMS_LOCKED_SEEDS_8`, `FOURGLO_LOCKED_SEEDS_8`, etc.), empirical omission data (`/mnt/f/nwb-omission`), and publication/main-promotion holds remain untouched.
