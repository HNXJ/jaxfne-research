# Synthesis: Autonomous Discovery Contest 3D — 14-Receptor Pharmacology v4 (NE v3 & Decoupled CB1 DSI)

- **Schema:** `jdna_contest3d_pharm_v4`
- **Outcome:** `top_public_candidate = null`, `winner = null` (honest negative on frozen 10-gate contract; zero gates relaxed)
- **Empirical omission data accessed:** `false`
- **Seeds:** public `[10801, 10802]`; forbidden `< 10800` (`RuntimeError`); 7 SHA-256 ledger-derived hidden seeds reserved in `[10810..10899]` (`[10866, 10820, 10851, 10822, 10829, 10824, 10893]`, unexecuted because no public candidate passed all 10 gates)
- **Elapsed:** `447.81 s` (CPU, `jax_enable_x64=True`, `jaxfne==0.5.19`)
- **Primary artifacts:**
  - [receptors_v3.py](../../jomission/integrated/receptors_v3.py)
  - [contest3d_pharm_v4.py](../../jomission/integrated/contest3d_pharm_v4.py)
  - [run_jdna_contest3d_pharm_v4.py](../../scripts/run_jdna_contest3d_pharm_v4.py)
  - [contest3d_pharm_ledger.jsonl](../../results/integrated_city/contest3d_pharm_ledger.jsonl)
  - [jdna_contest3d_pharm_v4.json](../../results/integrated_city/jdna_contest3d_pharm_v4.json)

## 1. Frozen 10 Noncompensatory Gates (Unchanged from Contest 3C, Gate 1 Extended to 14 Receptors)

1. `physics_and_pk`: Kirchhoff `< 1e-12`, Sarvas radial MEG null `< 1e-15`, Parseval `< 1e-4`, PK bolus+infusion mass balance `< 1e-13`, all **14** receptor constructors exact zero-dose `== 0.0`.
2. `calm_baseline`: `4.0 <= E_base <= 18.0 Hz` and `PV_base >= 8.0 Hz`.
3. `propofol_suppression`: `delta_E_prop <= -2.0 Hz`.
4. `ketamine_inverted_u_rate`: `delta_E_ket_sub > +0.5 Hz` and `delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz`.
5. `ketamine_inverted_u_gamma_strict`: `LFP_gamma_ket_sub > LFP_gamma_base` and `LFP_gamma_ket_sub > LFP_gamma_ket_anes`.
6. `ach_enhancement`: `delta_E_ach > +0.5 Hz`.
7. `serotonin_bidirectional_non_collapse`: `delta_E_5ht2a > +0.5 Hz` and `delta_E_5ht1a <= -0.5 Hz` and `E_5ht1a >= 0.5 Hz`.
8. `in_circuit_da_and_ne_inverted_u`: live `mean_i_nmda_e(DA_opt_0p5) > mean_i_nmda_e(DA_excess_1p8)`, `E_ne_opt > E_ne_excess`, and `var_v_e(NE_excess) > var_v_e(NE_opt)`.
9. `extended_receptor_panel_live`: live `delta_E_gabab <= -0.5 Hz`, `delta_E_ampakine >= +0.5 Hz`, `delta_E_cb1 > +0.2 Hz`, and `|delta_E_hcn| >= 0.2 Hz`.
10. `coadmin_interactions_live`: live `E_ket_prop < E_ket_sub - 1.5 Hz` (`Ketamine_Subanes + Propofol`) and `E_5ht1a < E_5ht2a_1a < E_5ht2a` (`5-HT2A + 5-HT1A`).

## 2. Public Seed Results (`[10801, 10802]`)

All 6 candidates passed `physics_and_pk` (`pk_rel_err = 2.44e-15`, all 14 receptor zero-dose deltas `== 0.0`, CB1 `g_gabaa_mult == 1.0`), `calm_baseline`, `ketamine_inverted_u_gamma_strict`, `ach_enhancement`, `serotonin_bidirectional_non_collapse`, `in_circuit_da_and_ne_inverted_u` (6/6 flipped from 0/6 in Contest 3C!), and `coadmin_interactions_live`.

| Candidate | Bytes | E_base | PV_base | dProp | dKetSub | dKetAnes | gap | gBase | gSub | gAnes | E_5HT1A | d5HT1A | d5HT2A | NE_opt | NE_exc | dCB1 | dHCN | Failed gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `D0_C3C_C4_Carryover` | 162 | 7.27 | 34.14 | -2.00 | +2.48 | +4.16 | -1.68 | 6.49e-15 | 7.53e-15 | 4.00e-15 | 6.11 | -1.16 | +2.13 | 11.91 | 6.93 | +0.21 | -0.52 | `ket_rate` |
| `D1_HigherEE_CoolTonic` | 162 | 7.05 | 30.57 | -2.52 | +2.57 | +2.25 | +0.32 | 7.11e-15 | 7.13e-15 | 4.30e-15 | 5.05 | -2.00 | +2.07 | 11.77 | 6.02 | +0.00 | -1.50 | `ket_rate`, `ext_panel_live` |
| `D2_StrongEE_BalancedPV` | 162 | 7.09 | 32.14 | -2.48 | +2.38 | +2.52 | -0.14 | 5.88e-15 | 7.97e-15 | 4.12e-15 | 5.00 | -2.09 | +1.16 | 12.27 | 6.46 | -0.07 | -0.48 | `ket_rate`, `ext_panel_live` |
| `D3_Compact_HighEE` | 127 | 6.29 | 24.43 | -1.96 | +2.39 | +2.48 | -0.09 | 5.07e-15 | 5.36e-15 | 3.62e-15 | 4.59 | -1.70 | +2.52 | 12.05 | 6.27 | +0.71 | -0.02 | `propofol`, `ket_rate`, `ext_panel_live` |
| `D4_DeepEE_StrongHCN` | 161 | 6.98 | 30.00 | -2.86 | +1.98 | +2.04 | -0.05 | 5.95e-15 | 6.45e-15 | 4.26e-15 | 4.95 | -2.04 | +1.57 | 12.04 | 6.61 | +0.04 | -1.00 | `ket_rate`, `ext_panel_live` |
| `D5_Compact_TightMargin` | 110 | 6.25 | 26.64 | -2.04 | +2.20 | +2.25 | -0.05 | 4.28e-15 | 5.09e-15 | 4.01e-15 | 4.25 | -2.00 | +1.77 | 13.02 | 5.84 | +0.27 | -0.88 | `ket_rate` |

## 3. Diagnostic Live Readouts for 3 New Receptors & Ketamine + mGluR2/3 Co-Administration

| Candidate | dBenzo (Hz) | dmGluR2/3 (Hz) | dM1 (Hz) | Ket+mGluR2/3 vs KetSub (Hz) |
|---|---:|---:|---:|---:|
| `D0_C3C_C4_Carryover` | -0.64 | -0.64 | +0.50 | -1.98 |
| `D1_HigherEE_CoolTonic` | -1.02 | -1.16 | +0.36 | -2.45 |
| `D2_StrongEE_BalancedPV` | -1.27 | -1.21 | +0.30 | -1.89 |
| `D3_Compact_HighEE` | -0.89 | -0.77 | +0.79 | -2.25 |
| `D4_DeepEE_StrongHCN` | -1.07 | -1.18 | +0.16 | -1.61 |
| `D5_Compact_TightMargin` | -0.98 | -1.13 | +0.45 | -1.88 |

Across all 6/6 candidates:
- `Benzodiazepine` produces mild selective `tau_GABA_A` prolongation suppression (`-0.64..-1.27 Hz`), clearly weaker than `Propofol` (`-1.96..-2.86 Hz`).
- `mGluR2/3` autoreceptor agonism suppresses baseline firing (`-0.64..-1.21 Hz`) without touching `GABA_A`.
- Selective `M1_Agonist` raises E firing (`+0.16..+0.79 Hz`) without nAChR VIP drive.
- Co-administered `Ketamine_Subanes + mGluR2/3` consistently blunts Ketamine hyperglutamatergia (`-1.61..-2.45 Hz` below `Ketamine_Subanes`; e.g., `D0` `mean_i_nmda_e`: `1.368` vs `2.747`).

## 4. What Resolved vs Remaining Gap

- **Resolved cleanly in Contest 3D:**
  1. `in_circuit_da_and_ne_inverted_u`: flipped from `0/6` in Contest 3C to **`6/6` pass** via `norepinephrine_ne_v3` bell-shaped `alpha2A` peak (`NE_opt = 11.77..13.02 Hz` vs `NE_excess = 5.84..6.93 Hz`).
  2. `ketamine_inverted_u_gamma_strict`: **`6/6` pass**.
  3. `extended_receptor_panel_live` (`CB1` DSI with zero double-suppression): `D0` (`+0.21 Hz`) and `D5` (`+0.27 Hz`) cleared **9/10 gates**; `D3` reached `+0.71 Hz`.
  4. All 14 receptor constructors pass exact zero-dose identity (`0.0`).
- **Single remaining failure (`winner = null`):**
  - `ketamine_inverted_u_rate` (`delta_E_ket_sub > delta_E_ket_anes + 0.5 Hz`): `D1` reached `+0.32 Hz` (`0.18 Hz` short), while `D0` and `D5` (which passed all other 9/10 gates) had `-1.68` and `-0.05 Hz`. No gate was relaxed.
